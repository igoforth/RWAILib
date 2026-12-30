# RWAILib

[English](README.md) · **简体中文** · [Русский](README.ru.md)

**为 RimWorld 提供本地 AI。无需 API 密钥，无需云端，数据不会离开你的电脑——除非你选择使用自己已订阅的云端方案。**

RWAILib 是一个框架，它在你自己的电脑上运行一个小型开放权重语言模型（[Qwen3.5](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)，大显存显卡上为 [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)），并将其接入 RimWorld。同一个模组也可以改用你已有的 ChatGPT 或 Claude 订阅方案，或是你自己运行的 llama.cpp 兼容服务器。基于该框架构建的第一个功能用 AI 生成的标题和描述重写了游戏内艺术品的风味文本；随后又加入了殖民者的生平故事、记忆与对话。框架的设计便于日后逐步加入更多由 AI 驱动的功能。

它以创意工坊（Steam Workshop）模组的形式发布。一切都在游戏进程内运行：模组为你下载 [llamafile](https://github.com/mozilla-ai/llamafile) 和模型，在游戏旁启动 llamafile，并自行构建每一条提示词、解析每一条回复。

- **RimWorldAI Core**：框架本体（[创意工坊](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938006)）
- **RimWorldAI Items**：AI 艺术品、书籍、墓志铭与圣物传说（[创意工坊](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938552)）
- **RimWorldAI Conversations**：由模型撰写的殖民者对话（[创意工坊](https://steamcommunity.com/sharedfiles/filedetails/?id=3866699218)）

> 支持的 RimWorld 版本：**1.7**（`master` 分支保留 1.5 版本） · 需要 [Harmony](https://steamcommunity.com/sharedfiles/filedetails/?id=2009463077) · 支持 27 种游戏内语言

---

## 功能特性

- **默认完全本地运行。** 模型通过 [llamafile](https://github.com/mozilla-ai/llamafile) 在你的硬件上运行。除非你主动选择托管方案，否则不会向任何外部 API 发送数据。
- **零配置安装。** 无需 API 密钥。首次运行时，模组会自动下载 llamafile 和与你的 GPU 相匹配的模型。
- **AI 物品、故事与对话。** 为艺术品与书籍撰写全新标题和描述，为熟识的逝者铭刻墓志铭，为圣物撰写传说，并生成殖民者生平故事、记忆以及殖民者之间的有声交谈。
- **按硬件选择模型。** 根据可用显存（VRAM）自动选择模型档位，也可以自行指定。
- **多语言本地化。** 以 RimWorld 当前运行的语言生成文本（支持 27 种）。

## 工作原理

RWAILib 是运行在 RimWorld 内部的 C# 模组。AICore 承载框架本体，各功能模组向其提交任务。使用本地模型时，AICore 在游戏旁启动 llamafile 并访问其 HTTP 端点；使用托管方案时，AICore 直接与对应服务通信。

```mermaid
flowchart LR
    subgraph RimWorld["RimWorld (C#, Harmony)"]
        A[AIItems<br/>art Harmony patch]
        B[AICore<br/>JobClient + JobRunner]
    end
    subgraph Local["Local process"]
        D[llamafile<br/>GGUF 模型]
    end
    A -- JobRequest --> B
    B -- prompt + grammar, HTTP --> D
    D -- text --> B
    B -- callback --> A
```

当你查看一件艺术品时，AIItems 的 Harmony 补丁会对其计算哈希并提交一个 `JobRequest`。AICore 的 `JobRunner` 构建提示词与回复格式（JSON Schema 及对应的 GBNF 语法），向模型发起请求，解析回复并在 `JobResponse` 中返回新的标题和描述。结果会被缓存，因此每件物品只会运行一次模型。

| 组件 | 语言 | 职责 |
|------|------|------|
| **AICore** | C#（Harmony） | 框架本体。安装并监管 llamafile 与模型；构建所有提示词并解析所有回复（`RWAI.Core`）；托管服务接入；设置界面；模型选择。 |
| **AIItems** | C#（Harmony） | 功能模组。为艺术品、书籍、墓志铭和圣物传说生成文本，并在显示时呈现。依赖 AICore。 |
| **AIConversations** | C#（Harmony） | 功能模组。围绕游戏社交交互生成殖民者对话，并带有受限的游戏内效果。依赖 AICore。 |

每种任务类型对应 `AICore/Core/Jobs/` 中的一个构建器：它将任务事实转换为提示词和回复结构，并将模型回复解析回结果。新增任务类型不会影响已有任务。

## 安装

在创意工坊订阅这些模组并启用它们（加载顺序为 **Harmony → Core → Items / Conversations**）：

1. [RimWorldAI Core](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938006)
2. [RimWorldAI Items](https://steamcommunity.com/sharedfiles/filedetails/?id=3269938552)
3. [RimWorldAI Conversations](https://steamcommunity.com/sharedfiles/filedetails/?id=3866699218)

首次启动时，Core 会弹出欢迎对话框，让你选择回答来源（本机 GPU、ChatGPT 或 Claude 方案，或自建服务器），并为本地模型选择尺寸。随后它会将 llamafile 和模型下载到 RimWorld 配置目录下的 `RWAI/` 文件夹中（例如在 Linux 上为 `~/.config/unity3d/Ludeon Studios/RimWorld by Ludeon Studios/RWAI/`）。这是一次性下载。

### 系统要求与模型尺寸

强烈建议使用 GPU。模型会根据你的显存自动选择，但你也可以在模组设置中覆盖：

| 尺寸 | 模型 | 下载大小 |
|------|------|----------|
| **Mini** | Qwen3.5-2B (Q4_K_M) | ~1.3 GB |
| **Small** | Qwen3.5-4B (Q4_K_M) | ~2.7 GB |
| **Medium** | Qwen3.5-9B (Q4_K_M) | ~5.7 GB |
| **Large** | Gemma 4 26B-A4B (QAT Q4_0) | ~14.4 GB |

对于无法访问 HuggingFace 的地区，模组会根据游戏内语言自动从 [ModelScope（魔搭）](https://modelscope.cn) 下载相同文件。

## 配置

游戏内模组设置（RimWorldAI Core）：

- **启动 / 停止** AI（启动或停止本地模型；在托管方案下为暂停请求）。
- **回答来源**：这台电脑、ChatGPT、Claude Code 或你运行的服务器。
- **模型尺寸**：Mini / Small / Medium / Large / Custom。

## 隐私

使用本地模型时，一切都在你的机器上运行。唯一的网络访问是一次性下载 llamafile 和模型（来自 GitHub、HuggingFace 或 ModelScope），任何游戏数据或生成文本都不会离开你的电脑。选择托管方案时，在你阅读并确认哪些内容会离开电脑后，提示词会按照对应服务商的条款发送给该服务商；llamafile 版本随模组固定，没有自动更新检查。

## 从源码构建

本仓库使用 git 子模块管理各个模组。

### C# 模组

需要 [.NET SDK](https://dotnet.microsoft.com/en-us/download)（版本固定在 `.tool-versions` 中）。

```sh
git clone --recurse-submodules https://github.com/igoforth/RWAILib.git
cd RWAILib
dotnet build -c Release                  # 构建解决方案：RWAI.Core、三个模组及其测试
dotnet build -c Release -t:Package       # 在 dist/ 下生成创意工坊压缩包
```

### 发行

GitHub Actions 负责 CI 与分发：`main.yml` 在每次推送时构建模组，`release.yml` 在推送 `v*` 标签时打包三个模组并创建草稿预发布版本。llamafile 与模型由模组直接从各自官方发布源下载。

## 仓库结构

```
RWAILib/
├── AICore/           # C# 框架模组（子模块：RWAI_Core）
├── AIItems/          # C# 物品与铭文描述模组（子模块：RWAI_Items）
├── AIConversations/  # C# 殖民者对话模组（子模块：RWAI_Conversations）
├── bootstrap.py      # 1.5 分支使用的首次运行下载脚本
└── RWAILib.sln
```

## 许可证

[MIT](LICENSE) © 2024 Ian Goforth

为 RimWorld 1.5 发布的版本继续按照其发布时所用的 MIT 许可证提供。

作者：**Trojan** · Discord `igoforth` · Steam `TrojanRL` · GitHub [`igoforth`](https://github.com/igoforth)
