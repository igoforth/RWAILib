# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

RWAILib runs a local Phi-3 model (via llamafile) and wires it into RimWorld 1.5. It is a superproject of three git submodules, each a separate GitHub repo:

| Dir | Repo | Role |
|-----|------|------|
| `AICore/` | igoforth/RWAI_Core | C# Harmony mod: bootstraps, launches and supervises the Python server, owns the gRPC channel, settings UI |
| `AIItems/` | igoforth/RWAI_Items | C# Harmony mod: patches `CompArt.GenerateImageDescription` to swap in AI text. Depends on AICore |
| `AIServer/` | igoforth/RWAI_Server | Python 3.11 gRPC server + llamafile driver, shipped as a self-contained `AIServer.pyz` |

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

The C# tests run outside the game. `GameAssemblyResolver` in each test project hooks `AssemblyLoadContext.Default.Resolving` to load game assemblies from `RimWorldAssemblyDir` on demand. Keep tests to code paths that do not initialize game state: `Verse.Log.Message` and reading `LanguageDatabase.activeLanguage` are safe, `GenFilePaths`, `Prefs`, `UnityData` and anything needing a map are not. The mod projects expose internals to their test projects via `InternalsVisibleTo`.

The Python package imports without side effects: `AIServer.config.current` is set by `main()` and tests install a `Config` through the `configured` fixture in `tests/conftest.py`.

### What a build produces

Each mod's `Source/ILRepack.targets` runs after build: ILRepack merges the explicitly listed NuGet dependencies (internalized) into `<Mod>/1.7/Assemblies/<Mod>.dll`, then `About.xml` gets `modVersion` from `Directory.Build.props`. Game assemblies, Harmony and AICore are never merged. `CopyLocalLockFileAssemblies` is on so NuGet DLLs reach `bin/` for the merge. Packaging the mod folder for the Workshop is a separate step (not yet scripted for 1.7).

### Compiler strictness

`TreatWarningsAsErrors`, `AnalysisMode=AllEnabledByDefault`, `EnforceCodeStyleInBuild` and `Meziantou.Analyzer` are all on in every project, so any analyzer or style warning fails the build. The root `.editorconfig` holds the policy: `var` for locals, file-scoped namespaces, a block of C# 12 to 14 syntax preferences at warning level (collection expressions, primary constructors, pattern matching, switch expressions, `Lock`, implicitly typed lambdas, and so on), and tuned severities with a comment explaining each. Deliberate relaxations: MA0048 (one type per file) is off because small cohesive types share a file; MA0069 and CA2211 (visible static state) are suggestions until the runtime supervisor lands; MA0051 allows 120 lines and 80 statements per method for IMGUI drawing and process supervision; test code is exempt from CA2007, MA0004, MA0006 and MA0009. Use `#pragma warning disable` with the rule ID for a one-off exception, as the existing code does, and prefer adding a commented rule to `.editorconfig` when the exception is a policy. The build only shows warnings and errors; to see what an IDE shows at info severity run `dotnet format <project> --verify-no-changes --severity info`. The policy keeps that list empty for our own files; the only remaining hints come from the publicizer's generated attribute file in the NuGet cache. Both mods keep `Krafs.Publicizer` on `Assembly-CSharp` (AIItems touches `protected` and `private` game members; AICore does not today but keeps it so a future patch can).

`EnableDefaultCompileItems` is false. New `.cs` files must be added to the `<Compile Include=...>` list in `Source/<Mod>.csproj` or they will not compile. `AllowUnsafeBlocks` stays on in AICore because the `LibraryImport` source generator emits unsafe stubs.

### AIServer (Python)

Python is pinned to `==3.11.*` (`.python-version`) and managed with uv: `uv sync` creates the venv, `uv run <cmd>` runs tools inside it, `uv lock` refreshes `uv.lock`. The build backend is `uv_build`. `AIServer/README.md` has the full packaging recipe: `uv pip install --target build .` to stage the package and its runtime deps, byte-compile, swap in `loader.py` as `__main__.py`, compile translations, vendor per-platform CPython and grpcio from `AIServer/vendor/`, re-zip. `main()` resolves `bin/llamafile` and `models/` relative to the cwd (the `RWAI/` runtime directory); grammars and the translation blob are read through `importlib.resources` and a lazy zip read, so the package imports cleanly outside the pyz.

### Job contract

The C# side of the mod-to-server contract lives in `AICore/Source/Jobs.cs` as plain records plus an `IJobTransport` interface; `JobClient` queues jobs until a transport is installed. The Python server still speaks the old gRPC protocol defined in `AIServer/protos/job.proto` (stubs checked in under `AIServer/src/AIServer/job/`, regenerated with grpcio-tools). The two sides do not interoperate until the JSON-RPC transport from the migration plan replaces gRPC on both.

### Translations

27 languages are machine-translated from English with an OpenAI key in `OPENAI_API_KEY`:
- C# mods: run `python Tools/translate.py` from inside `AICore/` or `AIItems/` (it resolves `Languages/` relative to cwd) to regenerate `Languages/*/Keyed/*.xml` from `Languages/English`.
- AIServer: pybabel extract/update, `tools/openai_translate.py`, `tools/compile_translations.py`, `tools/convert_translations.py` (packs `.mo` files into a page-aligned blob read by `templates.py`).

## Runtime architecture

### Where things live on disk

AICore creates `RWAI/` next to RimWorld's config folder (`Directory.GetParent(GenFilePaths.ConfigFolderPath)/RWAI`, e.g. `~/.config/unity3d/Ludeon Studios/RimWorld by Ludeon Studios/RWAI/` on Linux) holding `bin/{python,llamafile}`, `models/`, `AIServer.pyz` and `.version`. `RuntimeLayout` owns those paths and `RuntimeLayout.IsComplete(model)` decides whether the install is usable: every runtime file present and the tier's model file at a plausible size, or any `.gguf` for CUSTOM. AIItems caches generated text in `RWAI Items/items.dat` (`CachedGZipStorage`, keyed by a stable FNV-1a hash of `ThingID`).

### AICore lifecycle

Three static managers each expose `UpdateRunningState(bool)`: `BootstrapTool` (download/update), `ServerManager` (Python process), `JobClient` (job queue in front of an `IJobTransport`, which has no implementation yet). `AICoreMod`'s constructor calls `BootstrapTool.Init()` before `GetSettings` (hardware detection must precede settings, whose constructor reads VRAM), applies Harmony patches, then in `LongEventHandler.ExecuteWhenFinished` either starts an update check (which starts server and client when done) or starts server and client directly. `AICoreSettings.Enabled`'s setter is the user-facing switch that drives the same managers; it reacts only to a change, and disabling never starts an update check. `Settings.IsConfigured` is `Enabled && BootstrapTool.IsConfigured`. `BootstrapTool.Start` runs at most one bootstrap at a time and the update check is bounded to 15 seconds.

Update path: `BootstrapTool` compares `.version` against the latest GitHub release tag, then `RuntimeInstaller` downloads the cosmopolitan `python` that hosts the server, the latest llamafile and `AIServer.pyz` releases, writes `.version`, and downloads the model chosen by `RuntimeCatalog.SelectModel` (HuggingFace, or ModelScope for Chinese UI languages). Model downloads resume from a `.part` file; progress feeds `BootstrapTool.PercentComplete` and the Busy status.

`ServerManager` launches `bin/python AIServer.pyz --loglevel ... --modelsize ...` through `sh` or `powershell.exe` with cwd `RWAI/`. Server stderr is forwarded to the RimWorld log. Shutdown sends SIGINT via `ProcessInterruptHelper`, waits 1s, then force-kills.

Periodic work runs from a Harmony postfix on `UIRoot.UIRootUpdate` (`GenerallTimeUpdates_Patch` in `Patches.cs`): it drains the `GameThread.Perform` queue, then runs the `UpdateTaskTime` entries from `ScheduledTasks.cs` for server status every 2s, `JobClient.MonitorJobsAsync` every 5s, and language refresh every 5s. Logging goes through `ModLog` instances (`LogTool.Core` for AICore, `AIItemsMod.Log` for AIItems) straight to `Verse.Log`, which is thread-safe on 1.7; `Debug` is `[Conditional("DEBUG")]`, so call it without preprocessor guards. `Tools.SafeAsync` is the fire-and-forget wrapper for async work. The status badge is drawn by `StatusChip` from both the main-menu postfix and the play-screen transpiler.

### AIServer internals

`loader.py` becomes the pyz's `__main__` and re-execs the vendored platform-specific CPython bundled inside the zip. `AIServer.main` then runs three supervised asyncio tasks joined by two queues: `run_llama_forever` (llamafile 0.10+, which is upstream `llama-server`, on `:50052`; launch flags live in `config.build_config`, and the chat template comes from the GGUF), `server.run` (gRPC `JobManager` on `:50051`, puts requests on the input queue and waits for the matching job id on the output queue), and `client.run` (pulls jobs, calls llamafile's OpenAI-compatible API with GBNF grammars from `schemas/` and Babel-localized prompts from `templates.py`, pushes responses). `supervisor` restarts a task on failure and exits the process if it crash-loops.

Model selection: `--modelsize` picks the largest (or for SMALL, smallest) file under `models/` whose name contains the size, so catalog file names must keep their tier name.

### AIItems job flow

`CompArt_GenerateImageDescription_Patch` only acts when `UpdateServerStatus.serverStatusEnum == Online`. It hashes the thing, checks `UpdateItemDescriptions` status in `ArtDescriptions.cs` (Done → overwrite title and `__result`, which `ITab_Art.FillTab` caches itself; NotDone → serialize the thing with `Scribe.saver.DebugOutputFor`, generate the vanilla title/description, submit via `AICoreMod.Client.AddJob` with `Finish` as callback and mark Working only if the client accepted it; Working → skip).

### Shared code between the two mods

AIItems references AICore at compile time only (`ExcludeAssets=runtime`), so it does not merge AICore into its DLL and uses AICore's public types directly: `ModLog`, the job contract, `UpdateServerStatus`, `ServerManager.ServerStatus`. Nothing is copied between the mods any more.
