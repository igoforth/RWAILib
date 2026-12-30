# RWAILib

**English** · [简体中文](README.zh-Hans.md) · [Русский](README.ru.md)

**Local AI for RimWorld. No API keys, no cloud, no data leaving your machine, unless you choose a plan you already pay for.**

RWAILib is a framework that runs a small open-weight language model ([Qwen3.5](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), or [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) on large GPUs) on your own computer and wires it into RimWorld. The same mod can instead use a ChatGPT or Claude plan you already have, or a llama.cpp-compatible server you run yourself. The first feature built on it rewrites the flavor text of in-game artwork with AI-generated titles and descriptions; colonists' life stories, memories and conversations followed. The framework is designed so that more AI-driven features can be added over time.

It ships as Steam Workshop mods. Everything runs inside the game: the mod downloads [llamafile](https://github.com/mozilla-ai/llamafile) and a model for you, launches llamafile beside the game, and writes every prompt and reads every reply itself.

- **RimWorldAI Core**: the framework ([Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938006))
- **RimWorldAI Items**: AI artwork descriptions ([Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938552))
- **RimWorldAI Conversations**: model-written conversations between colonists ([Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3866699218))

> Supported RimWorld version: **1.7** (the `master` branch holds the 1.5 release) · Requires [Harmony](https://steamcommunity.com/sharedfiles/filedetails/?id=2009463077) · 27 in-game languages

---

## Features

- **Runs locally by default.** The model runs on your hardware via [llamafile](https://github.com/mozilla-ai/llamafile). Nothing is sent to any external API unless you pick a hosted plan.
- **Zero-config setup.** No API keys. On first run the mod auto-downloads llamafile and a model sized to your GPU.
- **AI items, stories and conversations.** Fresh titles and descriptions for artwork and books, epitaphs for the known dead, legends for relics, colonist life stories and memories, and spoken conversations between colonists.
- **Hardware-aware model selection.** Picks a model tier based on your available VRAM, or choose one yourself.
- **Localized.** Generates text in the language RimWorld is running in (27 supported).

## How it works

RWAILib is C# mods running inside RimWorld. AICore holds the framework; the feature mods submit jobs to it. For the local model, AICore launches llamafile beside the game and talks to its HTTP endpoint; for a hosted provider it talks to that provider directly.

```mermaid
flowchart LR
    subgraph RimWorld["RimWorld (C#, Harmony)"]
        A[AIItems<br/>art Harmony patch]
        B[AICore<br/>JobClient + JobRunner]
    end
    subgraph Local["Local process"]
        D[llamafile<br/>GGUF model]
    end
    A -- JobRequest --> B
    B -- prompt + grammar, HTTP --> D
    D -- text --> B
    B -- callback --> A
```

When you view a piece of art, AIItems' Harmony patch hashes it and submits a `JobRequest`. AICore's `JobRunner` builds the prompt and the reply's shape (a JSON schema and a matching GBNF grammar), asks the model, parses the reply and hands back a `JobResponse` with the new title and description. The result is cached so the model only runs once per item.

| Component | Language | Responsibility |
|-----------|----------|----------------|
| **AICore** | C# (Harmony) | The framework. Installs and supervises llamafile and the model; builds every prompt and parses every reply (`RWAI.Core`); the hosted providers; settings UI; model selection. |
| **AIItems** | C# (Harmony) | Feature mod. Describes artwork, books, epitaphs and relic legends; shows the text at display time. Depends on AICore. |
| **AIConversations** | C# (Harmony) | Feature mod. Model-written conversations over the game's social interactions, with bounded effects. Depends on AICore. |

Every job kind is one builder in `AICore/Core/Jobs/`: it turns the job's facts into a prompt and a reply shape, and reads the reply back. New job kinds are added without touching the others.

## Installation

Subscribe to the mods on the Steam Workshop and enable them (load **Harmony → Core → Items / Conversations**):

1. [RimWorldAI Core](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938006)
2. [RimWorldAI Items](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938552)
3. [RimWorldAI Conversations](https://steamcommunity.com/sharedfiles/filedetails/?id=3866699218)

On first launch, Core shows a welcome dialog where you pick where the answers come from (your GPU, a ChatGPT or Claude plan, or your own server) and, for the local model, its size. It then downloads llamafile and the model into `RWAI/` under your RimWorld config directory (e.g. `~/.config/unity3d/Ludeon Studios/RimWorld by Ludeon Studios/RWAI/` on Linux). This is a one-time download.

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

- **Start / stop** the AI (launches or stops the local model; pauses requests on a hosted plan).
- **Answers come from**: your GPU, ChatGPT, Claude Code, or a server you run.
- **Model size**: Mini / Small / Medium / Large / Custom.

## Privacy

With the local model everything runs on your machine. The only network access is the one-time download of llamafile and the model (from GitHub, HuggingFace, or ModelScope). No game data or generated text is sent off your machine. A hosted plan sends the prompts to that provider under its own terms, after you have read what leaves the computer; llamafile moves with the mod, so there is no update check.

## Building from source

The repository uses git submodules for the mods.

### C# mods

Requires the [.NET SDK](https://dotnet.microsoft.com/en-us/download) (the version pinned in `.tool-versions`).

```sh
git clone --recurse-submodules https://github.com/igoforth/RWAILib.git
cd RWAILib
dotnet build -c Release                  # the solution: RWAI.Core, the three mods and their tests
dotnet build -c Release -t:Package       # the Workshop zips under dist/
```

### Releases

GitHub Actions handle CI and distribution: `main.yml` builds the mods on every push, and `release.yml` packages the three mods and opens a draft release when a `v*` tag is pushed. llamafile and the models are downloaded by the mod from their own releases.

## Repository layout

```
RWAILib/
├── AICore/        # C# framework mod (submodule: RWAI_Core)
├── AIItems/       # C# artwork-description mod (submodule: RWAI_Items)
├── AIConversations/  # C# conversations mod (submodule: RWAI_Conversations)
├── bootstrap.py   # The 1.5 line's first-run downloader
└── RWAILib.sln
```

## License

[MIT](LICENSE) © 2024 Ian Goforth

Releases published for RimWorld 1.5 remain available under the MIT license they were released with.

Author: **Trojan** · Discord `igoforth` · Steam `TrojanRL` · GitHub [`igoforth`](https://github.com/igoforth)
