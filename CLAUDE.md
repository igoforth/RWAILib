# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

RWAILib runs a local language model (Qwen3.5 or Gemma 4 GGUFs via llamafile) and wires it into RimWorld 1.5. It is a superproject of three git submodules, each a separate GitHub repo:

| Dir | Repo | Role |
|-----|------|------|
| `AICore/` | igoforth/RWAI_Core | C# Harmony mod: bootstraps, launches and supervises the Python server, owns the JSON-RPC connection, settings UI |
| `AIItems/` | igoforth/RWAI_Items | C# Harmony mod: patches `CompArt.GenerateImageDescription` to swap in AI text. Depends on AICore |
| `AIServer/` | igoforth/RWAI_Server | Python 3.11 JSON-RPC server + llamafile driver, shipped as a self-contained `AIServer.pyz` |

Commit changes inside the submodule first, then bump the pointer in this superproject. `.gitmodules` uses relative URLs (`../RWAI_Core.git`), so cloning needs `--recurse-submodules`.

A local, untracked `MIGRATION-1.7.md` holds the plan for moving to RimWorld 1.7 (net10.0, Harmony 3, JSON-RPC instead of gRPC, LiteDB instead of the gzip cache). The rest of this file describes the current 1.5 codebase; when that file is present, consult it before changing anything it marks for removal.

`bootstrap.py` at the repo root is the legacy first-run installer that 1.5 builds of the mod download from the latest GitHub release at runtime. The 1.7 mod installs its runtime in C# (`RuntimeInstaller` and friends in `AICore/Source`); keep the script publishing until 1.5 is retired.

## Build

Requires the .NET 10 SDK (pinned in `.tool-versions`, managed with asdf) and a RimWorld 1.7 install or a copy of its root assemblies. The projects look for `Assembly-CSharp.dll` in `$(RimWorldAssemblyDir)`, defaulting to `~/.local/src/RimWorld-1.7-decompiled/lib`; override with the `RIMWORLD_ASSEMBLY_DIR` environment variable or an MSBuild property.

```sh
dotnet build -c Release                       # whole solution: both mods and both test projects
dotnet build AICore/Source/AICore.csproj -c Release
dotnet build -c Debug                         # defines DEBUG: verbose LogTool output, server runs with --loglevel DEBUG
dotnet cake                                   # same two mod builds via build.cake; needs `dotnet tool restore` first
```

`.config/` and `tools/` are gitignored, so a fresh clone must recreate the Cake tool manifest (`dotnet new tool-manifest && dotnet tool install cake.tool`) before `dotnet cake` works.

### Tests

```sh
dotnet test                                   # AICore.Tests and AIItems.Tests (xunit)
dotnet test AICore/Tests/AICore.Tests.csproj --filter "FullyQualifiedName~JobClientTests"
cd AIServer && uv run pytest                  # Python suite; uv run pytest tests/test_config.py -k small for one file or test
```

The C# tests run outside the game. `GameAssemblyResolver` in each test project hooks `AssemblyLoadContext.Default.Resolving` to load game assemblies from `RimWorldAssemblyDir` on demand. Keep tests to code paths that do not initialize game state: `Verse.Log.Message` and reading `LanguageDatabase.activeLanguage` are safe, `GenFilePaths`, `Prefs`, `UnityData` and anything needing a map are not. xunit enumerates the test assembly's exported types before that resolver is installed, so a test class must not declare a field whose type is a `UnityStubs` struct (`Rect`, `Vector2`); use a property or a local instead. The mod projects expose internals to their test projects via `InternalsVisibleTo`.

The Python package imports without side effects: `AIServer.config.current` is set by `main()` and tests install a `Config` through the `configured` fixture in `tests/conftest.py`.

### What a build produces

Each mod's `Source/ILRepack.targets` runs after build: ILRepack merges the explicitly listed NuGet dependencies (internalized) into `<Mod>/1.7/Assemblies/<Mod>.dll`, then `About.xml` gets `modVersion` from `Directory.Build.props`. Game assemblies, Harmony and AICore are never merged. `CopyLocalLockFileAssemblies` is on so NuGet DLLs reach `bin/` for the merge. Packaging the mod folder for the Workshop is a separate step (not yet scripted for 1.7).

### Compiler strictness

`TreatWarningsAsErrors`, `AnalysisMode=AllEnabledByDefault`, `EnforceCodeStyleInBuild` and `Meziantou.Analyzer` are all on in every project, so any analyzer or style warning fails the build. The root `.editorconfig` holds the policy: `var` for locals, file-scoped namespaces, a block of C# 12 to 14 syntax preferences at warning level (collection expressions, primary constructors, pattern matching, switch expressions, `Lock`, implicitly typed lambdas, and so on), and tuned severities with a comment explaining each. Deliberate relaxations: MA0048 (one type per file) is off because small cohesive types share a file; MA0069 and CA2211 (visible static state) are suggestions until the runtime supervisor lands; MA0051 allows 120 lines and 80 statements per method for IMGUI drawing and process supervision; test code is exempt from CA2007, MA0004, MA0006 and MA0009. Use `#pragma warning disable` with the rule ID for a one-off exception, as the existing code does, and prefer adding a commented rule to `.editorconfig` when the exception is a policy. The build only shows warnings and errors; to see what an IDE shows at info severity run `dotnet format <project> --verify-no-changes --severity info`. The policy keeps that list empty for our own files; the only remaining hints come from the publicizer's generated attribute file in the NuGet cache. Both mods keep `Krafs.Publicizer` on `Assembly-CSharp` (AIItems touches `protected` and `private` game members; AICore does not today but keeps it so a future patch can).

`EnableDefaultCompileItems` is false. New `.cs` files must be added to the `<Compile Include=...>` list in `Source/<Mod>.csproj` or they will not compile. `AllowUnsafeBlocks` stays on in AICore because the `LibraryImport` source generator emits unsafe stubs.

### AIServer (Python)

Python is pinned to `==3.11.*` (`.python-version`) and managed with uv: `uv sync` creates the venv, `uv run <cmd>` runs tools inside it, `uv lock` refreshes `uv.lock`. The build backend is `uv_build`. `uv run python tools/build_pyz.py` (from `AIServer/`) produces `AIServer.pyz`: it stages the package and the runtime deps pinned in `uv.lock`, compiles and packs translations, byte-compiles and drops the `.py` sources, installs `loader.py` as `__main__.py`, unpacks the per-platform CPython builds listed in `AIServer/vendor/manifest.toml` (URL and sha256 each; `vendor/` is a gitignored download cache the script fills and verifies), and writes a deterministic zip. `main()` resolves `bin/llamafile` and `models/` relative to the cwd (the `RWAI/` runtime directory); grammars and the translation blob are read through `importlib.resources` and a lazy zip read, so the package imports cleanly outside the pyz.

### Job contract and transport

The mod talks to the server over newline-delimited JSON-RPC 2.0, one object per line, hand-rolled on both sides (no StreamJsonRpc, no Newtonsoft). AICore picks the endpoint in `ServerManager.ChooseEndpoint`: a short Unix socket under the temp dir on Linux and macOS, localhost TCP on a free port on Windows, passed to the server as `--rpc unix:/path` or `--rpc tcp:host:port`. Methods: `hello` (protocol version check, returns server version, readiness and model), `ping` (heartbeat, returns readiness), `art_description` (one method per job kind), `shutdown`; cancellation is the `$/cancelRequest` notification. Wire names are snake_case and `SupportedLanguage` travels as its number, which matches the server's enum order.

C# side: `Jobs.cs` holds the job contract and `IJobTransport`; `JsonRpc.cs` is the connection (ids, cancellation, source-generated `RpcJsonContext`) and `JsonRpcTransport.cs` the `IJobTransport` implementation with hello, heartbeat, `Faulted`/`ReadyChanged` callbacks and `ShutdownServerAsync`. `ServerManager` installs the transport on `AICoreMod.Client` after launching the process; the status chip shows Busy until the server reports llamafile ready, then Online, and the stop path asks the server to exit over RPC before falling back to signals. Python side: `rpc.py` (server, framing, cancellation), `methods.py` (the method table over `client.AIClient`, gated on `client.ready`) and `jobs.py` (the job dataclasses and the `SupportedLanguage` enum in the C# order). `tests/support/rpc_stub_server.py` serves the real method table with a fake model so `PythonInteropTests` (opt in with `RWAI_INTEROP_TESTS=1`) can drive the C# transport against it.

### Translations

26 languages besides English are machine-translated through OpenRouter (`OPENROUTER_API_KEY`, Gemini Flash with a JSON-schema response and minimal reasoning) by `translate.py` scripts that are PEP 723 standalone scripts: `uv run` installs their dependencies, no project environment needed. They only translate what is missing, so adding one string costs one request per language; `--no-translate` syncs files without calling the model, `--all` redoes everything, `--language` limits the run.
- C# mods: `cd AICore && uv run Tools/translate.py` (same for `AIItems/`; the two scripts are identical copies) regenerates `Languages/*/Keyed/*.xml` from `Languages/English`, with `--key` to limit a run to given keys. A string whose translation is legitimately identical to English counts as translated.
- AIServer: `uv run pybabel extract -F babel.cfg -o locales/messages.pot .`, `uv run pybabel update -i locales/messages.pot -d locales --no-fuzzy-matching` (and `pybabel init -l <code>` for a new language), then `uv run tools/translate.py` (untranslated and fuzzy entries), `tools/compile_translations.py` (`.mo` into `src/AIServer/locales/`) and `tools/convert_translations.py` (packs them into the page-aligned blob read by `templates.py`, run by the pyz build).

## Runtime architecture

### Where things live on disk

AICore creates `RWAI/` next to RimWorld's config folder (`Directory.GetParent(GenFilePaths.ConfigFolderPath)/RWAI`, e.g. `~/.config/unity3d/Ludeon Studios/RimWorld by Ludeon Studios/RWAI/` on Linux) holding `bin/{python,llamafile}`, `models/` (the chosen tier's GGUF under its catalog file name, e.g. `Qwen3.5-2B-Q4_K_M.gguf`), `AIServer.pyz` and `.version`. `RuntimeLayout` owns those paths and `RuntimeLayout.IsComplete(model)` decides whether the install is usable: every runtime file present and the tier's model file at a plausible size, or any `.gguf` for CUSTOM. AIItems caches generated text in `RWAI Items/items.dat` (`CachedGZipStorage`, keyed by a stable FNV-1a hash of `ThingID`).

### AICore lifecycle

Two static managers expose `UpdateRunningState(bool)`: `BootstrapTool` (download/update) and `ServerManager` (Python process). `ServerManager` also owns the job client's connection: it installs a `JsonRpcTransport` on `AICoreMod.Client` after launching the process and removes it when the process exits, so nothing else starts or stops the client. `ServerManager.Start` is idempotent while a server is running or starting. `AICoreMod`'s constructor calls `BootstrapTool.Init()` before `GetSettings` (hardware detection must precede settings, whose constructor reads VRAM), applies Harmony patches, then in `LongEventHandler.ExecuteWhenFinished`, when `Settings.IsConfigured`, either starts an update check (which starts server and client when done) or starts server and client directly. The `Welcome` dialog is pushed from the main-menu postfix on the first frame (`Welcome.ShowIfNeeded`, once per session) when the runtime install is incomplete: the window stack does not exist yet when the post-load callbacks run, because the UI root is created by the later "InitializingInterface" long event. `AICoreSettings` is data only (`Enabled`, `AutoUpdateCheck`, `ActiveModelSize`, `ExposeData`) plus `ApplyFirstRun`, which saves the welcome's answer and starts the bootstrap when the player pressed Continue. The managers are otherwise driven by `SettingsPage`'s buttons: Install and Stop while the install is incomplete, Update/Start/Stop/Restart once it is complete; Start starts the server directly (or the bootstrap when files are missing) and never runs the update check, which is what Update is for. `Settings.IsConfigured` is `Enabled && BootstrapTool.IsConfigured`. `BootstrapTool.Start` runs at most one bootstrap at a time and the update check is bounded to 15 seconds.

Update path: `BootstrapTool` compares `.version` against the latest GitHub release tag, then `RuntimeInstaller` downloads the cosmopolitan `python` that hosts the server, the latest llamafile and `AIServer.pyz` releases, writes `.version`, and downloads the model chosen by `RuntimeCatalog.SelectModel`. The catalog has four tiers, each a `ModelSpec` of repo, file name, size and expected bytes: mini `Qwen3.5-2B` Q4_K_M, small `Qwen3.5-4B` Q4_K_M, medium `Qwen3.5-9B` Q4_K_M and large `gemma-4-26B-A4B` QAT Q4_0 (a mixture of experts with 3.8B active parameters). Every file is published under the same repo and name on HuggingFace and ModelScope; `SelectModel` sets the spec's `Hub` to ModelScope for Chinese UI languages and `ModelSpec.Url` follows it. `ModelTiers.Available` offers small above 4000, medium above 8000 and large above 20000 MB of VRAM, mini and CUSTOM always. Model downloads resume from a `.part` file; progress feeds `BootstrapTool.PercentComplete` and the Busy status.

`ServerManager` launches `bin/python AIServer.pyz --loglevel ... --modelsize ... --model <catalog file> --rpc ... --parent-pid <game pid>` (`--model` is omitted for CUSTOM) through `setsid -w sh`, `sh` or `powershell.exe` with cwd `RWAI/`. Server stderr is forwarded to the RimWorld log; llamafile's own stderr goes to `RWAI/llamafile.log` (truncated per launch, verbosity 4 so the device list and layer offload are recorded). Each launch gets its own socket path and chains after the previous server's supervision task, so a restart never has two servers up at once. Stopping asks the server to exit over RPC (`StopAsync`), then SIGINT, then kills the process tree; `Application.wantsToQuit` calls `StopAndWait` so the game's quit gives the stop a few seconds. The server also watches the game's pid (`watchdog.py`) and shuts itself down when the game is gone, which covers crashes and anything the quit path missed.

Periodic work runs from a Harmony postfix on `UIRoot.UIRootUpdate` (`UIRoot_UIRootUpdate_Patch` in `Patches.cs`): it drains the `GameThread.Perform` queue, then runs the `UpdateTaskTime` entries from `ScheduledTasks.cs` for server status every 2s, `JobClient.MonitorJobsAsync` every 5s, and language refresh every 5s. Logging goes through `ModLog` instances (`LogTool.Core` for AICore, `AIItemsMod.Log` for AIItems) straight to `Verse.Log`, which is thread-safe on 1.7; `Debug` is `[Conditional("DEBUG")]`, so call it without preprocessor guards. `Tools.SafeAsync` is the fire-and-forget wrapper for async work. The status badge is drawn by `StatusChip` (`StatusChip.DrawMainMenu` from the main-menu postfix, `StatusChip.DrawPlayScreen(ref float)` from the play-screen transpiler); it reads only `UpdateServerStatus.Current`, an immutable `ServerStatusSnapshot` swapped every 2s, and its rect math is the pure `StatusChipLayout`.

### UI

Everything drawn lives under `Source/UI/`. `Notice` is a `Verse.Window` on the Dialog layer (pauses, absorbs input around it, no close box) with an optional header texture, scrollable body, an extra-content slot and right-aligned `NoticeButton`s; `NoticeLayout` is its pure rect math. `Welcome : Notice` is the first-run dialog: `WelcomeBanner` loads and downsamples `About/WelcomeBanner.jpg` once in `PreOpen`, `FirstRunChoices` holds the checkbox and tier choice without any UI type and yields a `FirstRunResult` for `AICoreSettings.ApplyFirstRun`. `SettingsPage` is a page object, not a window, because the game draws mod settings inside its own `Dialog_Options` and `Dialog_ModSettings`; it owns the UI state (`ModelSizePicker`, `ExpansionModList` with its preview cache) and `AICoreMod.DoSettingsWindowContents` delegates to it.

### AIServer internals

`loader.py` becomes the pyz's `__main__` and re-execs the vendored platform-specific CPython bundled inside the zip. `AIServer.main` then runs supervised asyncio tasks: `run_llama_forever` (llamafile 0.10+, which is upstream `llama-server`, on `:50052`; launch flags live in `config.build_config`, and the chat template comes from the GGUF), `client.run` (waits for llamafile's health check, warms it up, then sets `client.ready` and holds the HTTP client open), the JSON-RPC server on the `--rpc` endpoint (its `art_description` method calls `client.AIClient.do_art_description_job`, which prompts llamafile's OpenAI-compatible API with GBNF grammars from `schemas/` and Babel-localized prompts from `templates.py`), and the parent watchdog. `supervisor` restarts a task on failure and exits the process if it crash-loops. On Linux, `dlopen_helper.py` installs a prebuilt cosmopolitan `dlopen-helper` (plus the exact source cosmopolitan expects) under `RWAI/tmp/.cosmo/` and launches llamafile with `TMPDIR=RWAI/tmp`: cosmopolitan otherwise compiles that helper with the system `cc` on first use, and without one (the Steam snap, most players) llamafile reports "dlopen() isn't supported" and silently runs on the CPU. The binary in `src/AIServer/cosmo/` is built with `zig cc -target x86_64-linux-gnu.2.17` and then gets the executable-stack flag set on its `PT_GNU_STACK` header (cosmopolitan links it with `-z execstack`); rebuild it only when a new llamafile ships a cosmopolitan whose helper source differs (llamafile then rewrites `dlopen-helper.c` and falls back to `cc`).

Model selection: `--model` names the GGUF under `models/` to load and `--modelsize` (lowercased) is the prompt tier (`story_<tier>_t` in `templates.py`; large shares the medium prompt). Without `--model`, as for CUSTOM, the server loads the largest file under `models/` whose name contains the size, or the largest of all for CUSTOM, and takes the tier from the file name if it carries one. llamafile runs with an 8k context, `-fit on` so a short VRAM budget offloads fewer layers instead of failing, and thinking disabled at launch (`--reasoning off --reasoning-budget 0 --reasoning-format none`) and per request (`reasoning_effort: none`), because a GBNF grammar is not applied while a thought block is open. `client.py` samples with Qwen's non-thinking settings (temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5, repeat_penalty 1.0) and stops at `<|im_end|>` or a line break.

### AIItems job flow

`CompArt_GenerateImageDescription_Patch` only acts when `UpdateServerStatus.serverStatusEnum == Online`. It hashes the thing, checks `UpdateItemDescriptions` status in `ArtDescriptions.cs` (Done → overwrite title and `__result`, which `ITab_Art.FillTab` caches itself; NotDone → serialize the thing with `Scribe.saver.DebugOutputFor`, generate the vanilla title/description, submit via `AICoreMod.Client.AddJob` with `Finish` as callback and mark Working only if the client accepted it; Working → skip).

### Shared code between the two mods

AIItems references AICore at compile time only (`ExcludeAssets=runtime`), so it does not merge AICore into its DLL and uses AICore's public types directly: `ModLog`, the job contract, `UpdateServerStatus`, `ServerManager.ServerStatus`. Nothing is copied between the mods any more.
