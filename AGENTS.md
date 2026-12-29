# AGENTS.md

Guidance for coding agents working in this repository.

## What this is

RWAILib runs a language model (a local Qwen3.5 or Gemma 4 GGUF via llamafile, or a hosted provider: ChatGPT, Claude Code, a custom OpenAI-compatible server) and wires it into **RimWorld 1.7**, in process: the mod builds every prompt, talks to the model and parses every reply itself. It is a superproject of git submodules, each its own GitHub repo:

| Dir | Repo | Role |
|-----|------|------|
| `AICore/Source/` | igoforth/RWAI_Core | C# Harmony mod `AICore.dll`: Mod and GameComponent, patches, settings UI, perception hooks, profiles |
| `AICore/Core/` | (same repo) | `RWAI.Core.dll`, a class library with **no game reference**: ledger, job contract, builders, providers, runtime install and process supervision, pure perception/profile/conversation rules, prompt strings, dev feed |
| `AICore/Bridge/` | (same repo) | `RWAI.Bridge`, RimBridgeServer companion tools (outside the solution, see below) |
| `AIItems/` | igoforth/RWAI_Items | Mod: describes an artwork when the player opens its Art tab; shows the text at display time, never in the game's fields. Depends on AICore |
| `AIConversations/` | igoforth/RWAI_Conversations | Mod: model-written conversations over the chat loop's interactions, with bounded effects. Depends on AICore |

- Commit inside the submodule first, then bump the pointer here. `.gitmodules` uses relative URLs, so clone with `--recurse-submodules`.
- **Project boundary:** `RWAI.Core` references no game assembly (no Assembly-CSharp, UnityStubs, Harmony, Steamworks). Anything that needs none of them goes in `AICore/Core/`; anything touching the game stays in `AICore/Source/`. Where Core needs a game fact it takes a seam: `ModLog.Output` (`ILogOutput`; the mod installs `GameLogOutput`), `UpdateLanguage.Install` (`GameLanguage.Current`), `Prompts.Lookup` (`KeyedText.Text`), `DevLog.Tick`/`DevLog.MainThreadId` (set by the `UIRoot.UIRootUpdate` postfix), `IProcessRunner` (processes, faked in tests).
- Untracked local `docs/` holds the design docs (`MIGRATION-1.7.md`, `STORAGE.md`, `PROFILES.md`, `CONVERSATION.md`, `PROVIDERS.md`, `PROMPTS.md`, `IN-PROCESS.md`, `DEVLOG.md`, ...). When present, consult `MIGRATION-1.7.md` before changing anything it marks for removal. Keep `docs/` untracked.
- `bootstrap.py` at the root is the 1.5 first-run installer, downloaded by 1.5 builds from the latest GitHub release. The 1.7 mod installs its runtime in C# (`RuntimeInstaller`). Keep publishing the script until 1.5 is retired. The 1.5 line's Python server lives on in the retired igoforth/RWAI_Server repo; 1.7 has no server.

## Build

.NET 10 SDK (pinned in `.tool-versions`, asdf). Game assemblies come from `$(RimWorldAssemblyDir)`, resolved in `AICore/Directory.Build.targets` and `AIItems/Directory.Build.targets`: the MSBuild property, else `RIMWORLD_ASSEMBLY_DIR`, else `~/.local/src/RimWorld-1.7-decompiled/lib`; if that holds no `Assembly-CSharp.dll`, the `Krafs.Rimworld.Ref` package's `ref/net10.0` is used (how CI builds). Reference assemblies compile but cannot run, so CI runs only `RWAI.Core.Tests`.

```sh
dotnet build -c Release                                # solution: RWAI.Core, three mods, their tests; stages every mod folder
dotnet build AICore/Core/RWAI.Core.csproj -c Release   # the library alone, no game assemblies needed
dotnet build -c Debug                                  # defines DEBUG and DEVLOG
dotnet build RWAILib.sln -c Release -t:Package         # Workshop zips into dist/<Mod>-<modVersion>.zip (Release only)
```

Deploy Debug builds to the test machine (see memory). Packaging is the `Package` target in the root `Directory.Build.targets`: it zips each mod's `ModShip` items (declared in its `.csproj`; a missing listed path fails), rooted at the mod folder, never `Dev/`.

### Tests

```sh
dotnet test                                                # all four C# test projects (xunit)
dotnet test AICore/Core.Tests/RWAI.Core.Tests.csproj --filter "FullyQualifiedName~JobClientTests"
```

- `RWAI.Core.Tests` (`AICore/Core.Tests/`) references no game assembly and covers the library: ledger, builders, providers, conversations (`ConversationTests.cs`), prompts. Providers are tested against a fake `HttpMessageHandler` and a `FakeProcessRunner`; nothing in the tests signs in, downloads or runs a real `claude`.
- **Golden fixtures** (`Core.Tests/Fixtures/Jobs/<kind>/`): the instructions, prompt, schema and grammar the retired Python server produced for synthetic jobs. The builder tests hold prompts and schemas equal to them and check grammars by acceptance parity (`GbnfGrammar`, a GBNF-subset matcher in Core.Tests). They are the record of what the model used to receive; change a prompt deliberately and update its fixture in the same commit.
- `AICore.Tests`, `AIItems.Tests`, `AIConversations.Tests` need a real install or the decompile. `GameAssemblyResolver` loads game assemblies on demand. Keep these tests to code paths that do not initialize game state: `Verse.Log.Message` and `LanguageDatabase.activeLanguage` are safe; `GenFilePaths`, `Prefs`, `UnityData` and anything needing a map are not.
- **Trap:** xunit enumerates exported types before the resolver is installed, so a test class must not declare a *field* of a `UnityStubs` struct type (`Rect`, `Vector2`); use a property or a local.
- Ledger tests run real SQLite: `LedgerTestNative` loads the native from the test output's `runtimes/<rid>/native/`; `LedgerTest` is the base class (shared to `AICore.Tests`).
- Opt-in suite: `RWAI_LEDGER_BENCH=1` runs `LedgerBenchmarkTests`.
- Every project exposes internals to its test project via `InternalsVisibleTo` (`RWAI.Core` also to `AICore`).

### Compiler strictness

- `TreatWarningsAsErrors`, `AnalysisMode=AllEnabledByDefault`, `EnforceCodeStyleInBuild` and Meziantou.Analyzer everywhere: any analyzer or style warning fails the build. The root `.editorconfig` is the policy (`var` for locals, file-scoped namespaces, C# 12-14 preferences at warning level, commented tuned severities).
- Relaxations: MA0048 off (small types share a file); MA0051 allows 120 lines / 80 statements; tests (`[**/{Tests,Core.Tests}/**.cs]`) exempt from CA2007, MA0004, MA0006, MA0009. MA0069 and CA2211 are on: mutable state lives in instances or behind properties; visible static fields are `readonly`.
- One-off exception: `#pragma warning disable <ID>` as existing code does. A policy exception: a commented rule in `.editorconfig`.
- To see info-level hints: `dotnet format <project> --verify-no-changes --severity info`. Keep that list empty for library and mod projects.
- **`EnableDefaultCompileItems` is false.** Add every new `.cs` file to the `<Compile Include=...>` list in `Source/<Mod>.csproj` or `AICore/Core/RWAI.Core.csproj`. Dev-feed-only files (window, main button worker, debug action, feed registrations) go in `AICore.csproj`'s separate `Compile` group conditioned on `DEVLOG`; `AICore.Tests` drops `DevLogLayoutTests.cs` outside Debug.
- Both mods keep `Krafs.Publicizer` on `Assembly-CSharp` and compile against `Lib.Harmony` 3.0.0-rc.3 with `ExcludeAssets="runtime"` (the Workshop Harmony supplies it). `RWAI.Core` references neither. `AllowUnsafeBlocks` stays on in `RWAI.Core` for the `LibraryImport` generator (`ProcessInterruptHelper`).

### What a build produces

- `AICore/1.7/Assemblies/` holds exactly `AICore.dll` and `RWAI.Core.dll`; `AIItems.dll` and `AIConversations.dll` under their mods' `1.7/Assemblies/`. The game loads every DLL under `Assemblies/` as managed code, so **no loose NuGet DLL and no native may land there**.
- `AICore/Core/ILRepack.targets` merges and internalizes `Microsoft.Data.Sqlite`, `SQLitePCLRaw.core`, `SQLitePCLRaw.provider.dynamic_cdecl` into `RWAI.Core.dll`. None of those types may appear in its public surface. HTTP, JSON (`System.Text.Json`, source-generated contexts), sockets, crypto and processes come from the game's .NET base library; no package is added for them.
- `RWAI.Core.dll` embeds llamafile's `dlopen-helper` and its source (`Core/Resources/`, Apache-2.0, listed in the notices); `DlopenHelper` writes them to `RWAI/tmp/.cosmo/` on Linux x86_64 and launches llamafile with `TMPDIR=RWAI/tmp` (without the helper, cosmopolitan's dlopen needs a system `cc` and llamafile silently runs on the CPU).
- The mods' `ILRepack.targets` merge only their own assembly; `RWAI.Core`, game assemblies and Harmony are never merged. `StampModVersion` writes `modVersion` from `Directory.Build.props` into `About.xml`.
- `CopySqliteNatives` (in `RWAI.Core.csproj`) puts `e_sqlite3` for win-x64, linux-x64, osx-x64, osx-arm64 into `AICore/1.7/Native/<rid>/`, beside `Assemblies/`. Both folders are gitignored build outputs.
- **Third-party notices:** `AICore/THIRD-PARTY-NOTICES.txt` lists every merged or copied package and the embedded helper. `CheckThirdPartyNotices` fails the build when a `PackageReference` marked `Ships="true"` is not named there at its version. Bumping a shipped package means updating the file; a new shipped package must be marked.

### Releases

- A release is a tag `v<version>` pushed to the superproject; `.github/workflows/release.yml` builds against reference assemblies, runs `RWAI.Core.Tests`, packages the three mods, and opens a **draft prerelease** on `igoforth/RWAILib` (published by hand). `main.yml` builds and runs `RWAI.Core.Tests` on every push/PR.
- 1.7 releases stay **prereleases** until 1.5 is retired, so `releases/latest` keeps serving 1.5's `bootstrap.py` and pyz. The tag must parse as a semantic version above the last. The 1.7 mod downloads nothing from this repo's releases: llamafile comes from `mozilla-ai/llamafile` at the pinned `RuntimeCatalog.LlamafileRelease`, models from Hugging Face or ModelScope.
- **Binary contract between mods:** AIItems and AIConversations compile against `RWAI.Core.csproj` and `AICore.csproj` with `ExcludeAssets=runtime` and use their public types directly. Each checks AICore's `ModVersion` (`AICore/Directory.Build.props`) against its `MinimumCoreVersion` constant (`AIItemsMod.cs`, `AIConversationsMod.cs`) first and applies no patches if AICore is older. When a feature mod comes to need a change to AICore's public surface, bump AICore's `ModVersion` and that mod's `MinimumCoreVersion`.
- **Patching:** apply patches through `ModPatches.Apply(harmony, assembly, log, defaultFeatureKey)` (AICore), never `harmony.PatchAll()`: each `[HarmonyPatch]` class is applied alone, a failure is logged with class and target, and the `PatchReport` (Core) puts an attention dot and the `RWAI_PatchesFailed` line on the mod's settings card. Tag each class with `[PatchFeature("<key>")]` naming the player-facing part it serves. AIConversations unpatches itself entirely on any failure (the hold only works whole). Prefer `CodeMatcher` with a fallback in transpilers (the play-screen chip falls back to a postfix at `StatusChipLayout.FallbackRect`).

### RWAI.Bridge

`AICore/Bridge/RWAI.Bridge.csproj` and `AICore/Bridge.Tests/` are outside `RWAILib.sln` and CI: `RimBridgeServer.Sdk` 2.3.0 restores from a local feed (`RimBridgeSdkFeed`, else `RIMBRIDGE_SDK_FEED`, else `~/.local/src/RimBridgeServer/.nuget-local`, packed with `dotnet pack Source/RimBridgeServer.Sdk -c Release -o .nuget-local`). Build and test it by naming the project. The DLL is deployed by hand under the game root's `BridgeTools/RWAI/`, never in the mod folder. `RwaiBridgeTools` holds the `rwai/*` tools (runtime control, pawns, events, salience, memory, profiles, jobs, trace, dev actions, `restart_game`); ledger reads run on the calling thread, game state through the bridge's dispatcher. The runtime report carries `llamafileVersion` (from `installed.json`) and `ready` (the active provider's readiness). `McpEndpoint` serves every bridge tool over MCP HTTP at `http://127.0.0.1:5175/mcp` (`RWAI_MCP_PORT` overrides; tool names with `/` as `_`) and enables the dev feed and job history itself, so it works against a Release AICore.

## Runtime

### On disk

`RWAI/` sits beside RimWorld's config folder (`Directory.GetParent(GenFilePaths.ConfigFolderPath)/RWAI`). `RuntimeLayout` owns the paths: `bin/llamafile`, `bin/claude/` (managed Claude Code), `models/`, `installed.json` (`InstalledManifest`: llamafile's release tag and the model, with their sizes), `providers/` (`custom.json` and the hosted credentials, owner-only), `ledgers/` (one SQLite file per world, `LedgerFiles.FileName`), `logs/`, `tmp/`. `RuntimeLayout.IsComplete` trusts the recorded download sizes in `installed.json`, never the catalog's `ExpectedBytes`, and requires the recorded llamafile tag to equal the pin. Hosted providers need nothing on disk. `RemoveSuperseded` deletes an earlier install's `bin/python`, `AIServer.pyz`, `.version` and `python-*/` once at start. The 1.5 `RWAI Items/items.dat` is read-only legacy input (`LegacyItemsCache`, `LegacyItemsImport`); nothing writes or deletes it.

### Lifecycle

- `RuntimeSupervisor` (`AICoreMod.Runtime`) owns the lifecycle as `RuntimeState` (`Disabled`, `Installing`, `Starting`, `Online`, `Stopping`, `Faulted`). Its commands are `Enable(size)`, `Disable()`, `Reinstall(size)`, `DisableAndWait(timeout)`. Runs are chained, so two model hosts never run at once. Readers use the immutable `ServerStatusSnapshot` on `RuntimeSupervisor.Snapshot`.
- Workers behind interfaces: `IRuntimeInstall` (`RuntimeInstall` over `RuntimeInstaller`) and `IModelHost`. `ModelHosts` picks a `ProviderSlot(IProvider, IModelHost)` by the settings' provider: Local is `LlamafileProcess` + `LlamafileProvider`; each hosted provider runs under a `ProviderHost` whose readiness is the provider's (signed in and allowed, or the custom server checked). For the run's length the `JobRunner` holds the active provider and is the job client's transport.
- UI actions go through one `RuntimeCommands` instance; which actions a state offers is the pure table `RuntimeActions.For(state, installed)`. On a hosted provider Stop is labelled "Pause" (`RuntimeActions.LabelKey`/`StatusKey`); the supervisor path is the same `Disable`.
- `AICoreSettings` is data only. `ModelProvider` (`Local`, `ChatGpt`, `ClaudeCode`, `CustomServer`); the player picks no hosted model (a custom server keeps the one in its own `custom.json`). `ChangeProvider` drops the memoised install check (`ForgetInstalled`) and restarts a running host.
- Hosted accounts: `ChatGptAccount`, `ClaudeCodeAccount`, `CustomServerSetup` (on `AICoreMod`) follow their provider's status and keep it across switches. Sign-in is pumped from the scheduled task table, independent of any open window, and outlives a runtime stop (the provider is in process).
- Starting stays Busy until the host is ready. `Application.wantsToQuit` calls `DisableAndWait` then `LedgerHost.Close`.
- Install: `RuntimeInstaller` downloads llamafile from `mozilla-ai/llamafile` at the pinned `RuntimeCatalog.LlamafileRelease` (skipped when `installed.json` already records that tag) and the tier's model; there is no update check. Models: four tiers in `RuntimeCatalog` (mini/small/medium Qwen3.5, large Gemma 4 26B-A4B), offered by VRAM via `ModelTiers.Available`; ModelScope instead of HuggingFace for Chinese UI languages. Downloads resume from `.part`. Reset (`RuntimeInstall.Delete`) removes `bin/`, `models/`, `tmp/` and `installed.json`, keeping `ledgers/` and `providers/`.
- Periodic work: the `UIRoot.UIRootUpdate` postfix (`Patches.cs`) drains `GameThread.Perform` and runs the `UpdateTaskTime` table in `Patches.cs` (language refresh, ledger idle close, consolidation, profiles, translations, names, sign-in pump).

### Logging and the dev feed

- `ModLog` (`LogTool.Core`, `AIItemsMod.Log`, ...): `Message`/`Warning`/`Error` go to the game log and the feed; `Debug` is `[Conditional("DEBUG")]` and goes to the feed only. Call it without preprocessor guards.
- `DevLog` (`AICore/Core/Diagnostics/`): categories (`DevLog.Runtime/Process/Provider/Ledger/Perception/UI/Harmony`, `DevLog.Category(name)` for feature mods) writing to a lock-free `TraceRing` once `DevLog.Enable()` has run (Debug AICore and RWAI.Bridge enable it; Release never does, so writes cost one level check). Write `DevLog.Provider.Debug($"...")`; `Trace`/`Debug` are `[Conditional("DEVLOG")]`.
- Spans: `using var span = DevLog.Provider.Method($"...")` (Debug) or `.Operation(...)` (Info); `return span.Return(value)`; `catch (Exception ex) when (span.Fail(ex))`. Spans flow across `await`.
- Use `TraceFormat.Secret` and the credential deny list for anything sensitive in fields.
- Registrations return a `DevRegistration` to dispose: `DevLog.RegisterBoard`, `RegisterBundleSection`, `RegisterExportFolder`, and `DevActions.Register(category, label, run, status?, enabled?)` (wrap ledger-reading statuses in `DevActions.Throttled`). AICore's are in `DevFeedRegistration` (the "Jobs" board over `JobClient.Monitor`) and `DevActionsRegistration`. Dumps go to `RWAI/logs/`.
- The `RWAI_Diagnostics` main button def and icon live under `Dev/`, which `StampLoadFolders` adds to `LoadFolders.xml` in `DEVLOG` (Debug) builds and leaves out of Release builds and the Workshop zip. The dev window's labels are English literals.


## Subsystem Rules

| Subsystem | Rule file |
|---|---|
| Jobs, builders, and LLM providers | [.agents/rules/jobs-and-providers.md](.agents/rules/jobs-and-providers.md) |
| Ledger, perception, and pawn/faction profiles | [.agents/rules/ledger-perception-profiles.md](.agents/rules/ledger-perception-profiles.md) |
| Conversations pipeline and turn orchestration | [.agents/rules/conversations.md](.agents/rules/conversations.md) |
| AIItems, translations, and RimWorld UI | [.agents/rules/items-translations-ui.md](.agents/rules/items-translations-ui.md) |
