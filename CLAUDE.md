# CLAUDE.md

Guidance for coding agents working in this repository.

## What this is

RWAILib runs a language model (a local Qwen3.5 or Gemma 4 GGUF via llamafile, or a hosted provider) and wires it into **RimWorld 1.7**. It is a superproject of git submodules, each its own GitHub repo:

| Dir | Repo | Role |
|-----|------|------|
| `AICore/Source/` | igoforth/RWAI_Core | C# Harmony mod `AICore.dll`: Mod and GameComponent, patches, settings UI, perception hooks, profiles |
| `AICore/Core/` | (same repo) | `RWAI.Core.dll`, a class library with **no game reference**: ledger, job contract and transport, runtime install and process supervision, pure perception/profile/conversation rules, dev feed |
| `AICore/Bridge/` | (same repo) | `RWAI.Bridge`, RimBridgeServer companion tools (outside the solution, see below) |
| `AIItems/` | igoforth/RWAI_Items | Mod: describes an artwork when the player opens its Art tab; shows the text at display time, never in the game's fields. Depends on AICore |
| `AIConversations/` | igoforth/RWAI_Conversations (private) | Mod: model-written conversations over the chat loop's interactions, with bounded effects. Depends on AICore |
| `AIServer/` | igoforth/RWAI_Server | Python 3.13 JSON-RPC server + llamafile driver, shipped as a self-contained `AIServer.pyz` |

- Commit inside the submodule first, then bump the pointer here. `.gitmodules` uses relative URLs, so clone with `--recurse-submodules`.
- **Project boundary:** `RWAI.Core` references no game assembly (no Assembly-CSharp, UnityStubs, Harmony, Steamworks). Anything that needs none of them goes in `AICore/Core/`; anything touching the game stays in `AICore/Source/`. Where Core needs a game fact it takes a seam: `ModLog.Output` (`ILogOutput`; the mod installs `GameLogOutput`), `UpdateLanguage.Install` (`GameLanguage.Current`), `UpdateTaskTime`'s `now`, `ServerProcess`'s version/provider funcs, `DevLog.Tick`/`DevLog.MainThreadId` (set by the `UIRoot.UIRootUpdate` postfix).
- Untracked local `docs/` holds the design docs (`MIGRATION-1.7.md`, `STORAGE.md`, `PROFILES.md`, `CONVERSATION.md`, `PROVIDERS.md`, `PROMPTS.md`, `DEVLOG.md`, ...). When present, consult `MIGRATION-1.7.md` before changing anything it marks for removal. Keep `docs/` untracked.
- `bootstrap.py` at the root is the 1.5 first-run installer, downloaded by 1.5 builds from the latest GitHub release. The 1.7 mod installs its runtime in C# (`RuntimeInstaller`). Keep publishing the script until 1.5 is retired.

## Build

.NET 10 SDK (pinned in `.tool-versions`, asdf). Game assemblies come from `$(RimWorldAssemblyDir)`, resolved in `AICore/Directory.Build.targets` and `AIItems/Directory.Build.targets`: the MSBuild property, else `RIMWORLD_ASSEMBLY_DIR`, else `~/.local/src/RimWorld-1.7-decompiled/lib`; if that holds no `Assembly-CSharp.dll`, the `Krafs.Rimworld.Ref` package's `ref/net10.0` is used (how CI builds). Reference assemblies compile but cannot run, so CI runs only `RWAI.Core.Tests`.

```sh
dotnet build -c Release                                # solution: RWAI.Core, three mods, their tests; stages every mod folder
dotnet build AICore/Core/RWAI.Core.csproj -c Release   # the library alone, no game assemblies needed
dotnet build -c Debug                                  # defines DEBUG and DEVLOG; server runs --loglevel DEBUG
dotnet build RWAILib.sln -c Release -t:Package         # Workshop zips into dist/<Mod>-<modVersion>.zip (Release only)
```

Deploy Debug builds to the test machine (see memory). Packaging is the `Package` target in the root `Directory.Build.targets`: it zips each mod's `ModShip` items (declared in its `.csproj`; a missing listed path fails), rooted at the mod folder, never `Dev/`.

### Tests

```sh
dotnet test                                                # all four C# test projects (xunit)
dotnet test AICore/Core.Tests/RWAI.Core.Tests.csproj --filter "FullyQualifiedName~JobClientTests"
cd AIServer && uv run pytest                               # Python; uv run pytest tests/test_config.py -k small
```

- `RWAI.Core.Tests` (`AICore/Core.Tests/`) references no game assembly and covers the library, including conversations (`ConversationTests.cs`) and the transport.
- `AICore.Tests`, `AIItems.Tests`, `AIConversations.Tests` need a real install or the decompile. `GameAssemblyResolver` loads game assemblies on demand. Keep these tests to code paths that do not initialize game state: `Verse.Log.Message` and `LanguageDatabase.activeLanguage` are safe; `GenFilePaths`, `Prefs`, `UnityData` and anything needing a map are not.
- **Trap:** xunit enumerates exported types before the resolver is installed, so a test class must not declare a *field* of a `UnityStubs` struct type (`Rect`, `Vector2`); use a property or a local.
- Ledger tests run real SQLite: `LedgerTestNative` loads the native from the test output's `runtimes/<rid>/native/`; `LedgerTest` is the base class (shared to `AICore.Tests`).
- Opt-in suites: `RWAI_INTEROP_TESTS=1` (after `cd AIServer && uv sync`) runs `PythonInteropTests`, `PythonConsolidationInteropTests`, `PythonConcurrencyInteropTests` against `tests/support/rpc_stub_server.py` (real method table, faked model; 4th arg `chatgpt`/`custom`/`claude_cli` serves a hosted stub). `RWAI_LEDGER_BENCH=1` runs `LedgerBenchmarkTests`.
- Every project exposes internals to its test project via `InternalsVisibleTo` (`RWAI.Core` also to `AICore`).
- Python: the package imports without side effects; `AIServer.config.current` is set by `main()`, tests install a `Config` through the `configured` fixture in `tests/conftest.py`.

### Compiler strictness

- `TreatWarningsAsErrors`, `AnalysisMode=AllEnabledByDefault`, `EnforceCodeStyleInBuild` and Meziantou.Analyzer everywhere: any analyzer or style warning fails the build. The root `.editorconfig` is the policy (`var` for locals, file-scoped namespaces, C# 12-14 preferences at warning level, commented tuned severities).
- Relaxations: MA0048 off (small types share a file); MA0051 allows 120 lines / 80 statements; tests (`[**/{Tests,Core.Tests}/**.cs]`) exempt from CA2007, MA0004, MA0006, MA0009. MA0069 and CA2211 are on: mutable state lives in instances or behind properties; visible static fields are `readonly`.
- One-off exception: `#pragma warning disable <ID>` as existing code does. A policy exception: a commented rule in `.editorconfig`.
- To see info-level hints: `dotnet format <project> --verify-no-changes --severity info`. Keep that list empty for library and mod projects.
- **`EnableDefaultCompileItems` is false.** Add every new `.cs` file to the `<Compile Include=...>` list in `Source/<Mod>.csproj` or `AICore/Core/RWAI.Core.csproj`. Dev-feed-only files (window, main button worker, debug action, feed registrations) go in `AICore.csproj`'s separate `Compile` group conditioned on `DEVLOG`; `AICore.Tests` drops `DevLogLayoutTests.cs` outside Debug.
- Both mods keep `Krafs.Publicizer` on `Assembly-CSharp` and compile against `Lib.Harmony` 3.0.0-rc.3 with `ExcludeAssets="runtime"` (the Workshop Harmony supplies it). `RWAI.Core` references neither. `AllowUnsafeBlocks` stays on in `RWAI.Core` for the `LibraryImport` generator (`ProcessInterruptHelper`).

### What a build produces

- `AICore/1.7/Assemblies/` holds exactly `AICore.dll` and `RWAI.Core.dll`; `AIItems.dll` and `AIConversations.dll` under their mods' `1.7/Assemblies/`. The game loads every DLL under `Assemblies/` as managed code, so **no loose NuGet DLL and no native may land there**.
- `AICore/Core/ILRepack.targets` merges and internalizes `NuGet.Versioning`, `Microsoft.Data.Sqlite`, `SQLitePCLRaw.core`, `SQLitePCLRaw.provider.dynamic_cdecl` into `RWAI.Core.dll`. None of those types may appear in its public surface (e.g. `RuntimeInstall.ServerVersion` is a string).
- The mods' `ILRepack.targets` merge only their own assembly; `RWAI.Core`, game assemblies and Harmony are never merged. `StampModVersion` writes `modVersion` from `Directory.Build.props` into `About.xml`.
- `CopySqliteNatives` (in `RWAI.Core.csproj`) puts `e_sqlite3` for win-x64, linux-x64, osx-x64, osx-arm64 into `AICore/1.7/Native/<rid>/`, beside `Assemblies/`. Both folders are gitignored build outputs.
- **Third-party notices:** `AICore/THIRD-PARTY-NOTICES.txt` lists every merged or copied package. `CheckThirdPartyNotices` fails the build when a `PackageReference` marked `Ships="true"` is not named there at its version. Bumping a shipped package means updating the file; a new shipped package must be marked. The pyz build writes its own notices via `AIServer/tools/notices.py` (a distribution without SPDX licence/text needs a `SUPPLEMENTS` entry, texts in `AIServer/vendor/notices/`).

### Releases

- A release is a tag `v<version>` pushed to the superproject; `.github/workflows/release.yml` builds against reference assemblies, runs `RWAI.Core.Tests`, packages, builds `AIServer.pyz`, and opens a **draft prerelease** on `igoforth/RWAILib` (published by hand). `main.yml` builds and runs `RWAI.Core.Tests` on every push/PR.
- 1.7 releases stay **prereleases** until 1.5 is retired, so `releases/latest` keeps serving 1.5's `bootstrap.py` and pyz. The tag must parse as a semantic version above the last (it becomes `.version`). The mod picks the server release from the release list (`ServerReleases.Choose` in `GitHubReleases.cs`), never `releases/latest`.
- `PROTOCOL_VERSION` (`AIServer/src/AIServer/rpc.py`, `JsonRpcTransport.ProtocolVersion`) stays 1 until 1.7 ships; change wire shapes on both sides together and redeploy both.
- **Binary contract between mods:** AIItems and AIConversations compile against `RWAI.Core.csproj` and `AICore.csproj` with `ExcludeAssets=runtime` and use their public types directly. Each checks AICore's `ModVersion` (`AICore/Directory.Build.props`) against its `MinimumCoreVersion` constant (`AIItemsMod.cs`, `AIConversationsMod.cs`) first and applies no patches if AICore is older. When a feature mod comes to need a change to AICore's public surface, bump AICore's `ModVersion` and that mod's `MinimumCoreVersion`.
- **Patching:** apply patches through `ModPatches.Apply(harmony, assembly, log, defaultFeatureKey)` (AICore), never `harmony.PatchAll()`: each `[HarmonyPatch]` class is applied alone, a failure is logged with class and target, and the `PatchReport` (Core) puts an attention dot and the `RWAI_PatchesFailed` line on the mod's settings card. Tag each class with `[PatchFeature("<key>")]` naming the player-facing part it serves. AIConversations unpatches itself entirely on any failure (the hold only works whole). Prefer `CodeMatcher` with a fallback in transpilers (the play-screen chip falls back to a postfix at `StatusChipLayout.FallbackRect`).

### RWAI.Bridge

`AICore/Bridge/RWAI.Bridge.csproj` and `AICore/Bridge.Tests/` are outside `RWAILib.sln` and CI: `RimBridgeServer.Sdk` 2.3.0 restores from a local feed (`RimBridgeSdkFeed`, else `RIMBRIDGE_SDK_FEED`, else `~/.local/src/RimBridgeServer/.nuget-local`, packed with `dotnet pack Source/RimBridgeServer.Sdk -c Release -o .nuget-local`). Build and test it by naming the project. The DLL is deployed by hand under the game root's `BridgeTools/RWAI/`, never in the mod folder. `RwaiBridgeTools` holds the `rwai/*` tools (runtime control, pawns, events, salience, memory, profiles, jobs, trace, dev actions, `restart_game`); ledger reads run on the calling thread, game state through the bridge's dispatcher. `McpEndpoint` serves every bridge tool over MCP HTTP at `http://127.0.0.1:5175/mcp` (`RWAI_MCP_PORT` overrides; tool names with `/` as `_`) and enables the dev feed and job history itself, so it works against a Release AICore.

### AIServer (Python)

- Python `==3.13.*`, managed with uv (`uv sync`, `uv run`, `uv lock`; build backend `uv_build`).
- `uv run python tools/build_pyz.py` (from `AIServer/`) builds `AIServer.pyz`: stages the package and `uv.lock` deps, packs translations, byte-compiles and drops `.py` sources, installs `loader.py` as `__main__.py`, unpacks the per-platform python-build-standalone CPython slots listed in `vendor/manifest.toml` (URL + sha256; `vendor/` archives are a gitignored cache) under `python/<os>/<arch>/`, writes a deterministic zip, then import-checks it under the host and vendored Linux interpreters.
- **The host minor must equal `PYTHON_MINOR`** (`.pyc` magic). Manifest refresh steps are in `AIServer/README.md`.
- **Compiled extensions are stripped** from the pyz (they would not match the runtime interpreter). Runtime deps must work as pure Python (SQLAlchemy without Cython, fastjsonschema, integer-arithmetic JWT verification).
- `main()` resolves `bin/llamafile` and `models/` relative to the cwd (`RWAI/`); grammars and translations are read via `importlib.resources`.

## Job contract and transport

Newline-delimited JSON-RPC 2.0, one object per line, hand-rolled on both sides (no StreamJsonRpc, no Newtonsoft).

| Where | What |
|---|---|
| `AICore/Core/Jobs.cs` | The job contract: closed unions `Job` / `JobResult` with one nested case per kind (`ArtDescription`, `Consolidation`, `Origin`, `OriginSplit`, `Persona`, `Saga`, `Translation`, `Conversation`), `JobRequest`/`JobResponse` envelopes |
| `AICore/Core/JsonRpc.cs`, `JsonRpcTransport.cs` | Connection, ids, cancellation, source-generated `RpcJsonContext`; the `IJobTransport` with hello, heartbeat, provider status and account calls (`IProviderServer`) |
| `AICore/Core/Conversations/ConverseWire.cs` | `converse` wire records and their one mapping from `Job.Conversation` |
| `AICore/Core/JobClient.cs`, `JobMonitor.cs` | Bounded job queue and delivery loop; job board |
| `AIServer/src/AIServer/rpc.py`, `methods.py`, `jobs.py` | Framing and cancellation; the method table; job dataclasses and `SupportedLanguage` |

Rules:
- Wire names are snake_case; `SupportedLanguage` travels as its number and must match the server's enum order in `jobs.py`.
- Methods: `hello`, `ping`, `shutdown`, `ledger_stats`, one per job kind (`art_description`, `consolidate`, `write_origin`, `split_origin`, `write_persona`, `write_saga`, `translate_texts`, `converse`), and provider account methods (`provider_status`, `provider_login*`, `provider_logout`, `provider_install*` for Claude Code, `provider_uninstall` (any provider's server removes the managed Claude Code copy and its sign-in), `provider_config`/`provider_check` for a custom server). Read params in `methods.py` and the C# wire records.
- Error mapping, uniform across job methods: bad params, a missing/unreadable/newer-schema ledger, or an event outside the chain → **invalid params**; a reply that does not parse as the job's shape → **internal error**; a provider that cannot answer (signed out, plan limit, endpoint down) → internal error whose `data` carries the provider's `code` and HTTP `status`. A `names` param that is not an object of strings is invalid params.
- Cancellation is `$/cancelRequest`. Job methods are gated on `client.ready` and run inside `JobGate`, which admits the provider's `max_concurrent_jobs` (`config.JOB_CONCURRENCY`, reported in `hello`) and drops to one at a time after a throttle until a job succeeds.
- Jobs that need ledger data get `ledger_path` + `chain` and **read the ledger themselves**; the mod flushes the writer before submitting.
- **Callbacks arrive in any order** and on the thread pool. `JobClient` keeps up to `MaxConcurrentJobs` in flight. A caller that needs an order (one pawn's profile chain, a rebuild's windows) submits the next job from the previous one's answer via `JobClient.Submit<TResult>(job, callback, unanswered, language?)` (returns the job id, or null when the backlog refused). Hop to the game thread with `GameThread.Perform`. A dropped connection requeues in-flight jobs in order; a job that fails on a live connection is reported unanswered. `Cancel(jobId)` cancels exactly one job.
- A job's language is captured at submit (pass it explicitly when you store the language with the result).
- Endpoint: `ServerProcess.ChooseEndpoint` picks a fresh pipe per launch (Unix socket on Linux/macOS, localhost TCP on Windows), passed as `--rpc unix:/path` or `--rpc tcp:host:port`.

## Runtime

### On disk

`RWAI/` sits beside RimWorld's config folder (`Directory.GetParent(GenFilePaths.ConfigFolderPath)/RWAI`). `RuntimeLayout` owns the paths: `bin/{python,llamafile}`, `bin/claude/` (managed Claude Code), `models/`, `AIServer.pyz`, `.version`, `installed.json` (`InstalledManifest`), `providers/` (hosted credentials, owner-only, written only by the server), `ledgers/` (one SQLite file per world, `LedgerFiles.FileName`), `logs/`. `RuntimeLayout.IsComplete` trusts the recorded download sizes in `installed.json`, never the catalog's `ExpectedBytes`. Hosted providers need only the runtime files, no GGUF. The 1.5 `RWAI Items/items.dat` is read-only legacy input (`LegacyItemsCache`, `LegacyItemsImport`); nothing writes or deletes it.

### Lifecycle

- `RuntimeSupervisor` (`AICoreMod.Runtime`) owns the lifecycle as `RuntimeState` (`Disabled`, `CheckingUpdate`, `Installing`, `Starting`, `Online`, `Stopping`, `Faulted`). Its commands are `Enable(size, checkForUpdates)`, `Disable()`, `Reinstall(size)`, `DisableAndWait(timeout)`. Runs are chained, so two servers never run at once. Readers use the immutable `ServerStatusSnapshot` on `RuntimeSupervisor.Snapshot`.
- Workers behind interfaces: `IRuntimeInstall` (`RuntimeInstall` over `RuntimeInstaller`) and `IServerProcess` (`ServerProcess`, which installs the `JsonRpcTransport` on `AICoreMod.Client` and removes it when the process ends; nothing else starts or stops the client).
- UI actions go through one `RuntimeCommands` instance; which actions a state offers is the pure table `RuntimeActions.For(state, installed)`. On a hosted provider Stop is labelled "Pause" (`RuntimeActions.LabelKey`/`StatusKey`); the supervisor path is the same `Disable`.
- `AICoreSettings` is data only. `ModelProvider` (`Local`, `ChatGpt`, `ClaudeCode`, `CustomServer`; `WireName` → `local`, `chatgpt`, `claude_cli`, `custom`); the player picks no hosted model (a custom server keeps the one in its own `custom.json`). `ChangeProvider` drops the memoised install check (`ForgetInstalled`) and restarts a running server.
- Hosted accounts: `ChatGptAccount`, `ClaudeCodeAccount`, `CustomServerSetup` (on `AICoreMod`) learn from every hello's `accounts` and from the running provider's live status, and keep that across switches. Sign-in/setup is pumped from the scheduled task table, independent of any open window.
- Launch: `bin/python AIServer.pyz --loglevel --modelsize --model <file> --rpc ... --parent-pid <pid>` (hosted: `--provider <wire>`, no llamafile, no `--modelsize`), cwd `RWAI/`. Starting stays Busy until the server reports ready (hosted: signed in and allowed). Stop asks over RPC, then SIGINT, then kills the tree, each wait bounded. `Application.wantsToQuit` calls `DisableAndWait` then `LedgerHost.Close`. The server's `watchdog.py` exits when the game's pid is gone.
- Updates: `ServerReleases.Choose(releases, includePrereleases)` takes the highest non-draft release with a parseable tag and an `AIServer.pyz` asset, prereleases only when "Include test versions" is on, and `UpdateAvailableAsync` compares against the same choice (never offers a downgrade). llamafile comes from `mozilla-ai/llamafile` `releases/latest`. Models: four tiers in `RuntimeCatalog` (mini/small/medium Qwen3.5, large Gemma 4 26B-A4B), offered by VRAM via `ModelTiers.Available`; ModelScope instead of HuggingFace for Chinese UI languages. Downloads resume from `.part`.
- Periodic work: the `UIRoot.UIRootUpdate` postfix (`Patches.cs`) drains `GameThread.Perform` and runs the `UpdateTaskTime` table in `ScheduledTasks.cs` (language refresh, ledger idle close, consolidation, profiles, translations, names, sign-in pump).

### Logging and the dev feed

- `ModLog` (`LogTool.Core`, `AIItemsMod.Log`, ...): `Message`/`Warning`/`Error` go to the game log and the feed; `Debug` is `[Conditional("DEBUG")]` and goes to the feed only. Call it without preprocessor guards.
- `DevLog` (`AICore/Core/Diagnostics/`): categories (`DevLog.Runtime/Process/Rpc/Ledger/Perception/UI/Server/Harmony`, `DevLog.Category(name)` for feature mods) writing to a lock-free `TraceRing` once `DevLog.Enable()` has run (Debug AICore and RWAI.Bridge enable it; Release never does, so writes cost one level check). Write `DevLog.Rpc.Debug($"...")`; `Trace`/`Debug` are `[Conditional("DEVLOG")]`.
- Spans: `using var span = DevLog.Rpc.Method($"...")` (Debug) or `.Operation(...)` (Info); `return span.Return(value)`; `catch (Exception ex) when (span.Fail(ex))`. Spans flow across `await`.
- Use `TraceFormat.Secret` and the credential deny list for anything sensitive in fields.
- Registrations return a `DevRegistration` to dispose: `DevLog.RegisterBoard`, `RegisterBundleSection`, `RegisterExportFolder`, and `DevActions.Register(category, label, run, status?, enabled?)` (wrap ledger-reading statuses in `DevActions.Throttled`). AICore's are in `DevFeedRegistration` and `DevActionsRegistration`. Dumps go to `RWAI/logs/`.
- The `RWAI_Diagnostics` main button def and icon live under `Dev/`, which `LoadFolders.xml` adds and the Workshop zip omits. The dev window's labels are English literals.

## Ledger (`AICore/Core/Ledger/`)

- **Append-only SQLite, one file per world.** No code path deletes or updates rows; a change is a new version and the latest visible row wins. Everything the mods generate or remember lives here; the save carries only a token and an optional snapshot (`GameComponent_RWAI`).
- Native `e_sqlite3` loaded by `SqliteNative` from `1.7/Native/<rid>/` (no `DllImport` in the merged DLL).
- `LedgerSchema` owns DDL and pragmas; layout version is `PRAGMA user_version`, migrated by `DataMigrations` (`IDataMigration<TData>`). The server's `ledger.py` mirrors the schema table for table; change both together. Tables: `timelines`, `save_points`, `events`, `event_pawns`, `state`, `salience`. One `seq` counter for the whole file.
- Salience is per pawn per event (score 0-10, `MemoryDecay` class, reason); re-scores are new rows. Decay half-lives live in code (`DecayPolicy`), the class comes from the model.
- **Identity is the timeline, not the save.** `Timelines.Resolve` continues, forks at the save's watermark, imports a snapshot, or creates fresh. Visibility is the ancestry `TimelineChain`, passed to every query as a JSON array joined through `json_each` so SQL text stays constant. The save's token is taken inside `ExposeData` (Saving mode).
- `LedgerWriter` is the single writer (bounded channel, batched transactions; seq returned at enqueue). `LedgerQuery` reads on one connection under a lock. `LedgerSession` wraps both per game with a write-through cache (`SetState` is readable at once). Payload JSON-path indexes are built on demand via `EnsurePayloadIndexAsync`.
- `EventPayload` is a `[JsonDerivedType]` union serialized by `LedgerJsonContext`; `fmt` records the payload layout version. `EventKind` 2-10 are perception cases, 11 is `Conversation`.
- `LedgerSnapshot` is the portable part embedded in saves when `IncludeSnapshotInSaves` is on.
- `LedgerFile.Open` runs `quick_check`; a failing file is renamed `.corrupt-<stamp>` and replaced; a newer-schema file is left alone and the ledger stays unavailable.
- Server side: `ledger.py` opens the file read-only (`mode=ro` URI, `NullPool`), requires SQLite ≥ `MIN_SQLITE` (3.38) and refuses a newer schema. Keep server SQL within that floor.

## Perception

Game adapters in `AICore/Source/Perception/` (`PerceptionPatches.cs`, `Capture`, `Witnesses`, `Consolidator`); pure rules in `AICore/Core/Perception/` (`EventSeverity`, `EventThrottle`, `EventFeed`, `Perceivers`, `LullDetector`, `ConsolidationLedger`).

- Hooks are Harmony postfixes that read the game on the game thread, build one `EventEnvelope` and hand it to `EventFeed`, which only enqueues. **No hook waits on or reads the ledger.** Hooks record only while `ProgramState.Playing` on the main thread (`Capture.Recording`); a failing hook is logged once.
- `CaptureScope` folds the letters, messages and tales the game sends inside a hooked action into that hook's event.
- `EventSeverity` (0 = not recorded) and `EventThrottle` (per kind and subject windows) gate what is written. `Perceivers.Of` decides witnesses (sight) and hearers (earshot by region walk) with `PawnRole.Witness`/`Heard`.
- Interaction severity: the named table in `EventSeverity` overrides; unlisted defs take `InteractionDefault` over `InteractionFacts` (read by `InteractionFactsReader` from the def's thoughts, fight chance and chat-loop weight); `RWAIEventExtension.severity` on a def wins over both.
- Consolidation: `LullDetector` picks rest moments; `ConsolidationLedger.Plan` submits a `Job.Consolidation` window (at most `ConsolidationLimits.MaxEvents`); the result applies on the game thread (`ConsolidationLedger.Apply`) as salience rows and a `memory` state row, then may offer a saga entry (`SagaRules.Candidate`). `Consolidator.Reconsolidate` rebuilds a pawn's history window by window in order (`Rebuild` flag; rebuilds never write sagas). Only one consolidation or rebuild per pawn is in flight.
- "Online" for perception and profiles means the runtime is Online; on a hosted provider the provider notice's Continue is the consent for background requests.

## Profiles (`AICore/Core/Profiles/`, `AICore/Source/Profiles/`)

- Who gets a profile is `ProfileService.Eligible` over `ProfileEligibility.For`: every humanlike, flesh or not, with `RWAIProfileExtension.profiles` on the race def to opt out or in; the tab, backlog, sagas, encounters and consolidation all ask it. `ColonyBeginnings` tells born, made (`EncounterCause.Created`, `made_in_colony` on `write_origin`) and met.
- Pipeline: game XML (`Scribe.saver.DebugOutputFor`, `PawnReflection`) → `ReflectedNode` → `ProfileClean.Run(tree, IProfileResolver)` → `CleanPawn` → `PawnDigest` → `PawnDraft`. `GameProfileResolver` is the live resolver; `ProfileFixture` (`Core.Tests/Fixtures/NewTribe2.json`) the test one.
- Stored parts, each a versioned `state` row keyed by pawn id with `Source` (Model/Player) and `Tick`: `origin` (`PawnOrigin`: one paragraph plus the Bio tab's `Childhood`/`Adulthood` split from it), `persona`, `saga` (at most `SagaLimits.MaxEntries`), `encounter` (`PawnEncounter`, written once), `profile` (player notes), `profile_view` (Bio switch), `colony_seed`. Caps live in `ProfileLimits`, matching the server's grammars and schemas; every record's `Clipped()` enforces them on player edits too.
- `ProfileService` (`AICoreMod.Profiles`) runs each pawn's chain strictly in order (origin → split → persona) with one job per pawn at a time, retries via `ProfileRetries`, and serves the Profile tab, Bio tab and `Card(pawn, name)` from its cache. `SagaRules.Merge` enforces the saga cap whatever the server returns. `EncounterRecorder` writes encounters from incident and quest scopes (`EncounterFrames`).
- `PawnCard.Render` is the text a job voicing a pawn puts in its prompt.
- New-game screen (`StartingStories`, `AICoreMod.Starting`; pure `StartingStoryBoard`/`StartingFingerprint` in Core): while `Page_ConfigureStartingPawns` shows (`StartingStories.Configuring`), the starting pawns' `write_origin` and `split_origin` run before any game or ledger exists, the selected pawn first (after `Settle`), the other starting pawns one at a time (after `BackgroundSettle`), at most two jobs. Pre-game the starting pawns are the game's temporary pawns, so `PawnReflection`, `GameNames` and `PawnLookup` work there; no map or settlement exists, so the founder encounter is built from the scenario and starting tile. Answers are held in memory, tokenized with the job's names, keyed by pawn id and the fingerprint (backstories, gender, age, traits, xenotype, genes, language; not the name) and the job id; a changed fingerprint cancels the job and drops its answer; a story without an answer in `ProfileService.FlightLimit` fails and can be retried. Bio tooltips read the held parts (`BioBackstory.PartFor`); the page shows a chip and a mark beside the backstories (`StartingStoryPatches.cs`). `ProfileService.GameStarted` stores the founders' held origins through `AdoptOrigin` (Source Model, language kept) before seeding, so their chains start at the split or persona; persona is never written pre-game, and nothing reaches the save.
- Player-facing UI: `ITab_Profile` (added in code by `ProfileTabs`), `ProfileEditor`, the Bio tab patches in `BioTab.cs` (only replace the game's text when it still starts with the game's own description, so another mod's rewrite stands).

### Languages

- **Every prompt is written in the game's language and never names a language**; the model answers in the language it is asked in. Keep game labels as the game translated them, and frame them with translated keys.
- **Stored model text in another language never reaches a prompt.** Every stored text records its `SupportedLanguage` (missing counts as English). `PawnRecords.ForPrompt` keeps only parts in the current language; `ProfileService.Card` leaves others out and queues a translation.
- `RecordTranslator` (`ProfileService.Translations`) translates a pawn's stored rows just in time (`Then(pawn, next)` gates profile, saga and consolidation jobs) and in a quiet background pass that yields to all other work. A translation is a new row version with the same Source and Tick.
- Prompt-bound keyed text goes through `KeyedText` / `TextFrame.Checked` (a translated frame is used only when it has exactly the English `{n}` placeholders). Draft and encounter sentences use `DraftPhrases` / `EncounterPhrases` built by `DraftLabels`; conversation situations use `SituationPhrases` via `SituationReader`. Gendered sentences are whole frames per gender, never glued words.
- Server side: every word the server adds around facts is a Babel template rendered in the job's locale (`phrasing.say`), one template per whole clause. A job sets its locale before reading the ledger.

### Name placeholders (`NameTokens.cs`)

- Names in stored model text are placeholders `⟦key|name⟧` (U+27E6/U+27E7); keys `colony`, `settlement:<id>`, `pawn:<thingIDNumber>`, `pawn:<id>:full`. The name part is the fallback when the key no longer resolves.
- Write path: clip the rendered text first, then tokenize with the job's `NameSet` (from `GameNames.ForJob`). `ProfileText.Clip` never cuts inside a placeholder.
- Read path: render with `GameNames.Directory` (`NameTokens.Render`, `NameDirectory`). Jobs receive rendered text; jobs whose server reads stored text itself carry a `names` map (server: `names.py`).
- A pawn without a name of its own (`Unnamed`) is never a name: render it as its current label.
- **Event payloads are history and are never rewritten**; they keep names as recorded. Art text tokenizes only the artist's names.
- `NameMigrationRunner` / `NameMigration` upgrade old rows once per timeline, gated by the `name_placeholders` mark at `NameMigrationMark.CurrentVersion`; bump it when the migration must rerun.

## Conversations

Pure rules and contract in `AICore/Core/Conversations/` (`ConversationRules.cs`, `ConversationBudget.cs`, `ConversationScheduler.cs`, `SituationText.cs`, `Topics.cs`, `ConversationJob.cs`, `ConverseWire.cs`); game side in `AIConversations/Source/` (`HoldPatches.cs`, `Conversations.cs`, `ConversationApply.cs`, `Outcomes.cs`, `SituationPatches.cs`, `SituationReader.cs`, `TopicReader.cs`, `TopicCapture.cs`, `BubbleOverlay.cs`, `ConversationProfileSection.cs`). Server: `conversation.py`. Design: `docs/CONVERSATION.md` (16 topics, 19 the topic lab, 20 what phases 2-5 built, 21 the plan for openness and pair knowledge).

- Scope (`ConversationCatalog`): held from the chat loop, `DeepTalk`, `Slight`, `Insult`, `KindWords`, `Chitchat` and the consequential `RomanceAttempt` (random, and Biotech's ordered try-romance), `MarriageProposal`, `Breakup`; accompanying, a social fight's aftermath (`MentalState_SocialFighting.PostEnd`), a one-speaker break line for an announced colonist break (`TryStartMentalState`), a warden's `RecruitAttempt` voiced after vanilla's worker settled it.
- Admission by `ConversationScheduler` (per-provider token bucket, per-pawn and per-pair throttles, a lane that only uses a free slot while no other job is queued). Situations are `FollowsEvent` candidates: the per-pawn cooldown of the talk that led there does not decline them; the bucket, daily cap, pair throttle and busy speakers still do. Held interactions are admitted at once or not at all; situations (`Conversations.Situation`) may queue and are taken each frame (`TakeQueued`); a failed situation means no words.
- **Consequential outcomes are rolled first** (`Conversations.Offer`): vanilla's `SuccessChance` / `AcceptanceChance`, the breakup at `ConversationOdds.BreakupGoesAhead` (a talked-out breakup gives both a code-set deep talk and holds the pair's next breakup 60,000 ticks). The roll is `trigger.ending` (`ConversationEnding`, stated by `converse_ending_*_t`); the reply has no decision and no sides. The hold skips the worker's `Interacted`; `Outcomes.Apply` runs it on the rolled branch under `ForcedOutcome` (chance forced to 2 or -1), appends its packs to the held entry and sends its letter after the lines are logged. Fallback runs the worker on the same rolled branch (a breakup goes ahead). The "Words for romances, proposals and breakups" setting off leaves them wholly vanilla. The payload's `Ending` records what happened (`void` when it no longer could).
- Hold: on admission `HoldScope` suppresses vanilla's interaction thoughts and the log hook (`InteractionCapture.Held`). **The social fight is rolled first, vanilla's way** (`CheckSocialFightStart` prefix: vanilla's checks and one `Rand.Value` against `SocialFightChance`), kept as `PendingConversation.FightRoll`; a rolled fight is the conversation's fixed ending and stands whatever the reply says. The model never decides a fight. Under vanilla's "always social fight" debug setting every interaction is an `Insult` (`HoldScope.Effective`, as vanilla's `TryInteractWith`) and fights. At apply (`ConversationEffects.AtApply`) a rolled fight never becomes a cold shoulder: it starts if still possible (composed, possible both ways, the recipient can reach the initiator), stands without a second start if the game already set them fighting, else nothing comes of it and the stored ending is `void`.
- Reply limits are a length budget, not a turn count: `LineBounds(Min, Max, Budget)` per `TriggerSpec.Budget` (`ConversationCatalog.Lines(spec, fightRolled)`), in weighted characters where Han, kana and Hangul count 2.5 on both sides (`SituationText.Measure`, `AIServer/src/AIServer/measure.py`). The prompt (`converse_lines_t`) states only the length, the initiator speaks first; the local grammar spends the budget in counted units, the hosted schema bounds lines and count. `conversation.fit` and `ConversationLines.Fit` are the same trim and always keep the first and last lines; the shared cases in `AICore/Core.Tests/Fixtures/ConversationLengths.json` and `AIServer/tests/fixtures/conversation_lengths.json` must stay identical.
- Effects are clamped by `ConversationEffects` to vanilla's thought ranges and signs. **The model never decides an outcome:** the game rolls it at vanilla's odds before the request (the social fight today; romance, proposal and breakup in phase 2) and the prompt states it as the ending. Pair knowledge and topics shape how it is voiced, never whether it happens; the reply carries no decision.
- **Never quote a past conversation's line in a prompt**: the next talk copies it. The pair's last 3 talks within 15 days (`TopicLedger.Talks`) travel as `talked`, each its stored `Gist` (or, without one, its kind) with how long ago, and the server's `converse_talked_t` line turns the talk to something new or back to one of them; conversations stay out of the shared-events block ("Lately between them").
- Every reply carries `gist` (3 to 60 characters, grammar and closed schema in parity), stored tokenized on `EventPayload.Conversation.Gist`; rows without it still read.
- Cards are voice cards (`ProfileService.VoiceCard`, `PawnCard.Voice`: the persona's three words and the origin's first sentence); what a speaker brings up is drawn per conversation (`TopicPool`, `TopicWeights`, `TopicSampler`): its top 24 scored events, the origin's other sentences, saga entries, want, fear, habit, and what stands out now (feeling, gear, job, something nearby, an event the listener did not see), weighted `base × willing × fit × told` and drawn without replacement under `StableHash` seeds of log id, tick and pawn. Openness is not judged yet: fears and memories scored 8 or more count as close, the rest open. Chitchat draws one item a speaker, or half the time (`VanillaTopicTurn`) puts vanilla's topic in the beat instead (`RWAI_ConvBeatTopic`), read from the log entry's own `subject` resolution (`TopicCapture`, a resolver postfix applied apart from the hold's patches) and filtered by the `RWAI_ConvTopicDeny` word list; DeepTalk two a speaker; KindWords, Slight and Insult one for the initiator and one half the time for the recipient. A romance, proposal or breakup never draws a situational item (fit 0: what the pair shares, wants, fears and saga voice it); a recruit's prisoner leans on its past, wants and fears. Labels are `RWAI_ConvTopic*` frames, worded "in their own words, as a passing mention, not a recital" by `converse_topics_t`.
- The reply's `used` (topic ids `t1`.., enumerated in grammar and schema, mapped back to indices) becomes `EventPayload.Conversation.Topics` (`TopicRef`), which `TopicLedger` (per session, read from the newest 2,000 conversations) turns into the told cut; on the local provider the server adds what the lines' words show (`conversation.touched`).
- Failure, cancel or timeout runs the held vanilla parts in vanilla's order (`Conversations.Fallback`); a late reply is discarded.
- Lines play over the pawns per `ConversationPlayback.NotPlayed` (its reason goes to the feed): speakers alive on one map (`MapHeld`) and the moment holding (`PendingConversation.Holds`: a break line's break goes on); an interaction's reply also needs them near and inside `LateSeconds` (20); a situation's plays wherever each stands, whenever it lands before the timeout. A carried pawn speaks from over its carrier. Unplayed lines are still stored and logged.
- Situations (`SituationPatches.cs`, pure rules in `SituationRules.cs`): a pawn speaks when alive, spawned or carried, conscious (downed is fine), awake and able to talk (`Situations.State`). A fight's aftermath runs `AftermathDelayTicks` after it ends: both talk (`FightAftermath`), or when one is knocked out or dead the other speaks alone over them (`FightAftermathAlone`, a monologue). Every situation not offered writes a Debug feed line with its reason (`Situations.Skipped`).
- The overlay draws from a `MapInterfaceOnGUI_BeforeMainTabs` postfix, with no MapComponent, so saves carry no trace of the mod.
- One speaker alone is a monologue: `LineBounds.Monologue`, no sides, `converse_lines_alone_t`; the server takes 1 to 6 speakers, and an ending needs two.
- The Profile tab lists a pawn's recent conversations through AICore's `ProfileTabSections` (`IProfileTabSection`), read from `TopicLedger.Recent` in memory.
- Dev actions (Conversations group): "Converse: selected pair" (each held def; consequential ones rolled or with a picked ending; held or nothing: a refused pair skips `TryInteractWith` and the refusal goes to the feed and a message), "Fight aftermath: selected pair", "Break line: selected pawn", "Recruit talk: selected warden and prisoner", "Dump conversations", "Budget".
- `SituationText.Measure` counts Han/kana/Hangul as 2.5 Latin characters for budgets.

## AIItems (art, books, epitaphs, relic legends)

- An artwork is described **only when the player opens its Art tab** (`ITab_Art.FillTab` postfix → `UpdateItemDescriptions.Viewed`). Other callers of `CompArt.GenerateImageDescription` (craft letter, info card, tooltips) keep the game's text and send nothing.
- **Never write the game's fields** (`CompArt.titleInt` etc.); nothing of ours reaches the save. `ArtDisplay_Patch` transpiles the displays to `ArtDisplay.Title`/`Description`, which show the stored text or the game's own.
- `ArtView` (pure) decides: a stored `ArtText` is current when it is in the game's language and, for a kept title (`KeptTitle`: unique weapon name or styled thing's precept label), written for that title. Another language means describe again (no translation).
- Input: the game's title and description without rich-text tags (`ArtFacts.Text`), `KeepTitle`, the `ArtPiece` from `ArtReader.Piece` (labels, the tale's record when the image tells one), and the artist (`ArtReader.Author`, with their card when exactly one pawn has that full name).
- Lookups never touch the ledger: `ArtShelf` holds the current game's texts, filled on load. Results store via `ArtState.Set` (`art` state row + `ArtDescribed` event) on the game thread, dropped when the session changed.
- `Enrichments` categories (`Art`, `Books`, `Epitaphs`, `Relics`) are toggled in `AIItemsSettings` / `ItemsSettingsPage`; off means no jobs and the game's text; rows stay.
- Gated on Online and `AICoreMod.NoticeRead(ProviderNotice.ArtistsVersion)`; a sarcophagus plate with someone in it (`ArtReader.Deceased`: name, date of death, `ProfileService.Card`, sent as `ArtPiece.Deceased`) on `BuriedVersion`. Plates ride on the `Art` switch.
- Books mirror art: `ITab_Book.FillTab` postfix → `UpdateBookDescriptions.Viewed` → `Job.BookDescription` (`describe_book`, facts from `BookReader` as `BookFacts`), stored as state kind `book` with its language and no event, gated on `BooksVersion`. `BookShelf` (keyed by thingIDNumber) feeds `BookDisplay_Patch` (label getters, `DrawBookDescPanel`) and `Book_DescriptionDetailed_Patch`; they show the stored text **only while `BookDisplay.Drawing`** (set around `Root.OnGUI`), so text the game builds while ticking (messages, quests, tales) keeps the game's title and never reaches the save.
- Epitaphs: a burial (`Building_Grave.Notify_HauledTo`) or a grave selected without a current epitaph (`GetInspectString`) calls `UpdateEpitaphs.Consider`, for the known dead only (named, `ProfileService.Eligible`, a `ProfileService.Card`). After a writer flush it sends `Job.Epitaph` (`write_epitaph`; the server reads the pawn's own death through `ledger.death_of`). The line is tokenized against `GameNames.ForJob`, stored as kind `epitaph` keyed `pawn:<id>` (it follows the person, not the stone), and shown as one inspect-string line.
- Relic legends (Ideology): selecting a relic, its info card (`SpecialDisplayStats` adds a Legend row) or hovering it on the ideoligion page calls `UpdateRelicLegends.Seen` → `Job.RelicLegend` (`write_relic_legend`, the ideoligion's description as canon), stored as kind `relic` keyed `Precept_<ID>`. A legend is current only in the game's language and while its `Basis` hash (ideoligion name and description, relic name) matches; the tooltip shows it only while `DisplayPass.Drawing`.
- Shared plumbing: `ItemShelf<T>`, `ItemFlights<T>` and `DisplayPass` (`ItemShelf.cs`). Gates: `ProviderNotice.EpitaphsVersion` and `RelicsVersion` (5).

## AIServer internals (`AIServer/src/AIServer/`)

- `AIServer.main` (`__init__.py`) runs supervised asyncio tasks (`supervisor`): llamafile on `:50052` (`run_llama_forever`, flags in `config.build_config`), `client.run` (health check, warm-up, `client.ready`) or `client.run_hosted`, the RPC server, the parent watchdog.
- `loader.py` (the pyz's `__main__`) extracts the platform's CPython slot to `python-<HHMMSS>/` and re-execs under it with `-I`.
- `provider.py`: a job builds one `StructuredRequest` (schema, GBNF grammar, instructions, prompt, language, `sampling`) and calls `Provider.complete_structured`; the provider picks the model from the request name (`tiers.py`). Every reply shape is fixed twice: a GBNF grammar for the local sampler and a **closed** JSON schema (`validate.require_closed`: `additionalProperties: false`, all required, bounded lengths/enums) for hosted providers; keep them in parity (`tests/test_schemas.py`, `tests/support/gbnf.py`). `provider.validated` retries once with the error.
- Job modules: `art.py`, `consolidation.py`, `profiles.py`, `translation.py`, `conversation.py`; fixed schemas in `schemas/`. `ledger.py` (read-only queries mirroring `LedgerQuery.cs`, `grounding_block` anchors), `names.py`, `phrasing.py`, `templates.py` (Babel prompts), `punctuation.py`.
- Translation jobs send names as opaque numbered markers (`Markers`), never as words.
- Local model: llamafile, 8k context, `-fit on`, thinking disabled at launch and per request (a GBNF grammar is not applied inside a thought block). **Keep `--reasoning-format none` off** or the empty think block leaks into replies. `--model` names the GGUF; `--modelsize` only picks a file when `--model` is absent. No prompt varies by tier or provider.
- On Linux `dlopen_helper.py` installs a prebuilt cosmopolitan `dlopen-helper` under `RWAI/tmp/.cosmo/` (else llamafile silently runs on CPU without a system `cc`). Rebuild the binary in `cosmo/` only when llamafile's helper source changes.
- Model per task (`tiers.py`): `JOB_TIERS` maps each request name to `fast` (converse, consolidate, translate_texts), `balanced` (art, book, relic, epitaph, saga, persona, split) or `strong` (write_origin). Claude Code runs the floating aliases haiku/sonnet/opus (never fable: `-p` bills it to usage credits unasked); an alias the plan refuses steps its tier down for the session. ChatGPT takes, per tier word (luna, astra), the newest listed slug, `balanced` the account's default (the listing's first); a missing tier falls back to the default; without a listing (`LIST_TIMEOUT_SECONDS`, retried in the background) `CHATGPT_KNOWN` stands in, and a slug the route refuses as unknown is set aside. `ProviderStatus.tier_models` carries the table to the Runtime card. `pinned=` on a provider (measure tools only) sends every job to one model.
- Hosted providers in `providers/`:
  - `chatgpt.py` + `chatgpt_auth.py`: Sign in with ChatGPT (PKCE, loopback callback, issued client id, JWKS verification), Responses API with `store: false`; a request with `StructuredRequest.effort` (`config.REASONING_EFFORTS`, `converse`: low) sends `reasoning.effort`, dropped for a model that refuses it, and each request logs its model, seconds and reasoning tokens. Logs never contain codes, verifiers or tokens. The notice's Continue label "Continue with ChatGPT" is required by OpenAI.
  - `custom.py`: any OpenAI-chat-compatible endpoint; key kept only in `providers/custom.json`, never in the mod's settings. Trusts the `grammar` extension only on servers that answer `/props`.
  - `claude_cli.py`, `claude_install.py`, `claude_login.py`: Claude Code on the player's own Claude plan. **Invariants:** run the player's `claude` (or the managed copy under `bin/claude/` with its own `CLAUDE_CONFIG_DIR`); never read, copy or store its credentials; never set `CLAUDE_CODE_OAUTH_TOKEN`, an API key or any `ANTHROPIC_*`/other `CLAUDE_*` variable (environment is the `ENV_KEEP` allow-list); never spoof a User-Agent or client id; never pass `--bare`; send nothing unless signed in with a Claude plan (an API-key login is `needs_login`); all tools removed per request; cancel with SIGTERM and a grace period. Install reproduces the official download with SHA-256 and size checks; updates are a fresh download. Uninstall (`remove_managed`) touches only the managed copy: its own `claude auth logout`, then `bin/claude/`, its config dir and the login scratch, after the provider has stopped its sign-in, install and running requests (cancelled as `not_installed`).

## Translations

26 languages besides English, machine-translated through OpenRouter (`OPENROUTER_API_KEY`) by PEP 723 `translate.py` scripts that translate only what is missing (`--no-translate`, `--all`, `--language`).

- C# mods: `cd AICore && uv run Tools/translate.py` (same in `AIItems/`, `AIConversations/`; the three scripts are identical copies — keep them so) regenerates `Languages/*/Keyed/*.xml` from `Languages/English` (`--key` to limit). Put a comment right before a key in the English file to give context (what it is, what each `{n}` is); short or ambiguous prompt words (`RWAI_Conv*`, `RWAI_Card*`, `RWAI_Draft*`) need one.
- AIServer:
  ```sh
  uv run pybabel extract -F babel.cfg -c TRANSLATORS: -o locales/messages.pot .
  uv run pybabel update -i locales/messages.pot -d locales --no-fuzzy-matching
  uv run tools/translate.py            # --check lists placeholder and wrong-language problems offline
  uv run tools/compile_translations.py && uv run tools/convert_translations.py
  ```
  Prompts are `string.Template`s: a translation carries exactly the English placeholder set (`$name`, `${name}`, `$$`), untranslated and uninflected. Put `# TRANSLATORS:` comments on templates. `tests/test_templates.py` renders every template in every locale.

## UI (`AICore/Source/UI/`)

- Layout math lives in pure `*Layout` types (`ButtonRowLayout`, `NoticeLayout`, `StatusBarLayout`, `ShelfLayout`, `WelcomeLayout`, `SettingsRowLayout`, `ProfileTabLayout`, `BioToggleLayout`, `DevLogLayout`, `StatusChipLayout`); test those, draw in the thin widget classes. Every button row goes through `ButtonRowLayout`; every settings row through `SettingsRowLayout`.
- `Notice` is the dialog base (`Welcome`, `ProviderNotice`, `ErrorNotice`, `Confirmation`, `InfoNotice`). `Confirmation.AskAsync` asks from any thread.
- Settings: `SettingsPage` (status bar, accounts strip `AccountsRow`, card shelf `CardShelf`). Feature mods add a card by implementing `ISettingsCardProvider` (`SettingsCard.cs`); discovery is automatic. `RuntimeCardPage` is configuration only; actions live in the status bar and accounts strip. The strip's Claude Code line never switches providers (the Runtime card's "Answers come from" does); for the managed copy it ends with Uninstall, behind a destructive `Confirmation`, which leaves the row at "Not installed" [Install for you].
- `ProviderNotice` must be read (at the version a job needs, `AICoreMod.NoticeRead`) before a hosted provider is used. Bump `ProviderNotice.Version` when what leaves the computer changes, and gate the new job on that version.
- Player-facing text: plain words for what the mod does, nothing about internals or unbuilt features. Raw server text never shows inline (use `ErrorNotice`'s Details).
