# RWAILib

**English** · [简体中文](README.zh-Hans.md) · [Русский](README.ru.md)

**Local, offline AI for RimWorld. No API keys, no cloud, no data leaving your machine.**

RWAILib is a framework that runs a small open-weight language model ([Qwen3.5](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), or [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) on large GPUs) entirely on your own computer and wires it into RimWorld. The first feature built on it rewrites the flavor text of in-game artwork with AI-generated titles and descriptions. The framework is designed so that more AI-driven features can be added over time.

It ships as two Steam Workshop mods backed by a self-contained Python AI server that the mod downloads and manages for you.

- **RimWorldAI Core**: the framework ([Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938006))
- **RimWorldAI Items**: AI artwork descriptions ([Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938552))

> Supported RimWorld version: **1.7** (the `master` branch holds the 1.5 release) · Requires [Harmony](https://steamcommunity.com/sharedfiles/filedetails/?id=2009463077) · 27 in-game languages

---

## Features

- **Runs 100% locally.** The model runs on your hardware via [llamafile](https://github.com/Mozilla-Ocho/llamafile). Nothing is sent to any external API.
- **Zero-config setup.** No API keys. On first run the mod auto-downloads the runtime and a model sized to your GPU.
- **AI artwork descriptions.** Open any sculpture or artwork and its title and description are replaced with a freshly written one. Results are cached.
- **Hardware-aware model selection.** Picks a model tier based on your available VRAM, or choose one yourself.
- **Localized.** Generates text in the language RimWorld is running in (27 supported).

## How it works

RWAILib is three cooperating pieces. The two C# mods run inside RimWorld; the Python server runs as a separate local process and is the only part that touches the model.

```mermaid
flowchart LR
    subgraph RimWorld["RimWorld (C#, Harmony)"]
        A[AIItems<br/>art Harmony patch]
        B[AICore<br/>JobClient + ServerManager]
    end
    subgraph Local["Local process"]
        C[AIServer<br/>Python JSON-RPC server]
        D[llamafile<br/>GGUF model]
    end
    A -- JobRequest --> B
    B -- JSON-RPC over a local socket --> C
    C -- HTTP :50052 --> D
    D -- text --> C
    C -- JobResponse --> B
    B -- callback --> A
```

When you view a piece of art, AIItems' Harmony patch hashes it and submits a `JobRequest`. AICore's `JobClient` forwards it over JSON-RPC to the Python server, which prompts the local model and returns a new title and description in a `JobResponse`. The result is cached so the model only runs once per item.

| Component | Language | Responsibility |
|-----------|----------|----------------|
| **AICore** | C# (Harmony) | The framework. Bootstraps, launches, and supervises the Python server; owns the JSON-RPC connection; settings UI; model selection; auto-update. |
| **AIItems** | C# (Harmony) | Feature mod. Hooks `CompArt.GenerateImageDescription` to swap in AI text; caches results per item. Depends on AICore. |
| **AIServer** | Python 3.11 | JSON-RPC server that drives a local llamafile instance and generates the text. Distributed as a self-contained `.pyz`. |

The C#↔Python contract is a small newline-delimited JSON-RPC 2.0 protocol over a Unix socket (localhost TCP on Windows): `hello`, `ping`, `art_description` and `shutdown`, with one method per job kind so new job types can be added without touching the others. Both ends are hand-rolled: `AICore/Source/JsonRpc*.cs` and `AIServer/src/AIServer/rpc.py`.

## Installation

Subscribe to both mods on the Steam Workshop and enable them (load **Harmony → Core → Items**):

1. [RimWorldAI Core](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938006)
2. [RimWorldAI Items](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938552)

On first launch, Core shows a welcome dialog where you pick a model size and confirm. It then downloads the runtime and model into `RWAI/` under your RimWorld config directory (e.g. `~/.config/unity3d/Ludeon Studios/RimWorld by Ludeon Studios/RWAI/` on Linux). This is a one-time download.

### Requirements & model sizes

A GPU is strongly recommended. The model is chosen automatically from your VRAM, but you can override it in the mod settings:

| Size | Model | Download |
|------|-------|----------|
| **Mini** | Qwen3.5-2B (Q4_K_M) | ~1.3 GB |
| **Small** | Qwen3.5-4B (Q4_K_M) | ~2.7 GB |
| **Medium** | Qwen3.5-9B (Q4_K_M) | ~5.7 GB |
| **Large** | Gemma 4 26B-A4B (QAT Q4_0) | ~14.4 GB |

Users in regions without HuggingFace access get the same files from [ModelScope](https://modelscope.cn) automatically based on the in-game language.

## Configuration

In-game mod settings (RimWorldAI Core):

- **Enable / disable** the AI service (starts/stops the local server).
- **Model size**: Mini / Small / Medium / Large / Custom.
- **Check for updates on startup**: compares your installed server version against the latest GitHub release.

## Privacy

Everything runs locally. The only network access is the one-time download of the runtime and model (from GitHub, HuggingFace, or ModelScope) and the optional update check against the GitHub releases API. No game data or generated text is ever sent off your machine.

## Building from source

The repository uses git submodules for the three components.

### C# mods (AICore + AIItems)

Requires the [.NET SDK](https://dotnet.microsoft.com/en-us/download).

```sh
git clone --recurse-submodules https://github.com/igoforth/RWAILib.git
cd RWAILib
dotnet build -f net472 -c Release
```

Or via the [Cake](https://cakebuild.net/) script, which builds both projects in order:

```sh
dotnet cake          # builds AICore then AIItems
```

### AIServer (Python)

The server is packaged as a [PEP 441](https://peps.python.org/pep-0441/) `.pyz` zipapp that bundles a platform-specific Python interpreter and `grpcio`, so it runs without a system Python install. Build it with Python 3.11 and [`uv`](https://docs.astral.sh/uv/). See [`AIServer/README.md`](AIServer/README.md) for the full packaging steps (zipapp creation, translation compilation, and vendoring per-platform Python + wheels).

### Releases

GitHub Actions handle CI and distribution: `main.yml` builds the mods on every push, and `release.yml` packages and publishes a release when a `v*` tag is pushed. The mod fetches `AIServer.pyz` and `.version` from the latest release at runtime.

## Repository layout

```
RWAILib/
├── AICore/        # C# framework mod (submodule: RWAI_Core)
├── AIItems/       # C# artwork-description mod (submodule: RWAI_Items)
├── AIServer/      # Python JSON-RPC server + llamafile driver (submodule: RWAI_Server)
├── bootstrap.py   # First-run downloader (curl, llamafile, server, model)
├── build.cake     # Cake build for the two C# mods
└── RWAILib.sln
```

## License

[MIT](LICENSE) © 2024 Ian Goforth

Releases published for RimWorld 1.5 remain available under the MIT license they were released with.

Author: **Trojan** · Discord `igoforth` · Steam `TrojanRL` · GitHub [`igoforth`](https://github.com/igoforth)
