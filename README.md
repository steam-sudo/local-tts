# Local TTS

基于 Apple Silicon [MLX](https://github.com/ml-explore/mlx) 与 [`mlx-audio`](https://github.com/Blaizzy/mlx-audio) 的本地多模型语音合成（TTS）服务，提供 Web 控制台、内置网页录音棚、声音克隆/设计/导演、低延迟原生流式输出，以及兼容 OpenAI 风格的 HTTP API。

## 核心特性

- **多模型热切换**：单驻留统一内存架构，支持 `Breeze-TTS-2`、`Ming-3.0`、`Qwen3-TTS` 及自定义 Hugging Face / 本地 MLX 模型；切换时自动卸载旧模型并清理 MLX 显存缓存。
- **三大合成模式**：
  - **声音设计（Voice Design）**：无需参考音频，用自然语言描述即可捏出定制人声（Breeze-TTS-2 / Ming-3.0）。
  - **声音克隆（Voice Clone）**：6–10 秒干净干声即可 1:1 复刻音色，全模型共享本地音色库并做内存重采样缓存。
  - **声音导演（Voice Direction）**：在保留克隆音色身份的基础上，叠加自然语言指令控制情绪、语速与强弱（Breeze-TTS-2）。
- **低延迟原生流式输出**：支持 `stream: true` 分块返回 `wav` / `pcm`（s16le）音频流，可边生成边播放。
- **长文本工程优化**：按段落/句末/逗号自动切分，可配置句间与段间静音停顿、淡入淡出、`ffmpeg` 无变调变速与 `-16 LUFS` 响度标准化；Breeze-TTS-2 声音设计模式下自动以首段锁定音色，保证长文一致性并提速后续段落。
- **开箱即用的 Web UI 与录音棚**：内置单页控制台（`/`），支持模型热切换、参数调节、流式/批量试听、浏览器直接录制并裁剪参考音色。
- **macOS 后台常驻与 Agent Skill**：提供 LaunchAgent 一键安装脚本，并附带可供 AI Agent 调用的 `skills/local-tts/SKILL.md`。

## 支持模型

| 预设 ID | 别称 | Hugging Face 仓库 | 量化 | 体积参考 | 采样率 | 特点 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`breeze-tts-2-8bit`**（默认） | `breeze-tts-2`, `breeze` | `mlx-community/Breeze-TTS-2-mlx-8bit` | `mxfp8` | 4.60 GB | 24 kHz | 中英双语、声音设计/克隆/导演、原生流式、行内副语言事件 |
| `breeze-tts-2-bf16` | — | `mlx-community/Breeze-TTS-2-mlx` | `bf16` | 7.63 GB | 24 kHz | Breeze-TTS-2 全精度版本 |
| `breeze-tts-2-4bit` | — | `mlx-community/Breeze-TTS-2-mlx-4bit` | `mxfp4` | 3.04 GB | 24 kHz | Breeze-TTS-2 轻量高速版本 |
| `ming3-tts` | `ming3`, `ming-3.0` | `mlx-community/Ming-3.0-tts-0.5B-bf16` | `bf16` | 3.00 GB | 44.1 kHz | 10 个官方内置真人音色、结构化情绪/语速/方言控制 |
| `qwen3-tts` | `qwen3`, `qwen3-tts-8bit` | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` | `8bit` | 3.10 GB | 24 kHz | 轻量多语种声音克隆 |

> 也支持直接传入任意兼容的 Hugging Face Repo ID 或本地模型目录路径，服务端会自动按 `config.json` 或名称识别模型家族。

## 环境要求

- **硬件与系统**：Apple Silicon Mac（M1 / M2 / M3 / M4，建议 16 GB+ 统一内存）
- **Python**：`>=3.11, <3.14`
- **包管理器**：[`uv`](https://docs.astral.sh/uv/)
- **系统依赖**：`ffmpeg`（用于参考音频标准化、变速、响度归一化与多格式转码）

```bash
brew install uv ffmpeg
```

## 快速开始

### 1. 安装依赖与配置环境变量

```bash
git clone https://github.com/steam-sudo/local-tts.git
cd local-tts
uv sync --extra dev
cp .env.example .env
```

按需编辑 `.env`（默认加载 `mlx-community/Breeze-TTS-2-mlx-8bit`，监听 `0.0.0.0:8000`，首次启动会自动从 Hugging Face 下载权重）：

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | 监听地址与端口（`0.0.0.0` 允许局域网访问） |
| `MODEL_ID` | `mlx-community/Breeze-TTS-2-mlx-8bit` | 默认启动模型（预设别名或 HF Repo ID） |
| `DEFAULT_VOICE` | 空 | 默认克隆音色名（对应 `voices/<name>/`） |
| `API_KEY` | 空 | 可选鉴权密钥；留空免密，配置后需携带 `Authorization: Bearer <API_KEY>` |
| `PRELOAD_MODEL` | `true` | 启动时是否预加载模型到统一内存 |
| `MAX_CHARS_PER_CHUNK` | 空（自动） | 单段最大字数（留空按模型自动选择：Breeze=120 / Ming=90） |
| `SENTENCE_PAUSE_MS` / `PARAGRAPH_PAUSE_MS` | `250` / `450` | 句间 / 段间静音停顿（毫秒） |
| `LOUDNORM` | `true` | 批量模式是否启用 `-16 LUFS` 响度标准化 |
| `STREAMING_INTERVAL` | `1.5` | 流式增量解码步长（秒） |

### 2. 启动服务

```bash
# 前台启动
./scripts/run_server.sh
```

启动后打开浏览器访问 **http://127.0.0.1:8000** 即可使用 Web 控制台与内置录音棚。

### 3. 安装为 macOS 后台常驻服务（可选）

```bash
./scripts/install_launchd.sh
```

服务日志默认输出到 `logs/server.log` 与 `logs/error.log`。

## 添加克隆音色

推荐准备 **6–10 秒**无背景音、低混响的干净干声及逐字稿，任选以下方式入库（自动经 `ffmpeg` 标准化为 24 kHz 单声道 WAV 并保存在 `voices/<name>/`）：

- **网页录音棚**：在 `http://127.0.0.1:8000` 展开「声音克隆录音棚与音色管理」，直接朗读录制或上传音视频文件。
- **命令行脚本**：
  ```bash
  ./scripts/prepare_voice.sh my_voice /path/to/sample.wav "今天我们来聊一个看似普通，但其实非常反常识的科学现象。"
  ```
- **HTTP 接口**：
  ```bash
  curl -X POST http://127.0.0.1:8000/v1/voices \
    -F "name=my_voice" \
    -F "ref_text=今天我们来聊一个看似普通，但其实非常反常识的科学现象。" \
    -F "audio=@/path/to/sample.wav"
  ```

## API 调用示例

主要接口一览：

- `GET /` — Web 控制台
- `GET /health` — 服务状态、当前驻留模型与可用音色
- `GET /v1/models` — 列出所有预设模型、本地缓存状态与能力表
- `POST /v1/models/load` / `POST /v1/models/unload` — 热切换或卸载模型
- `GET / POST / DELETE /v1/voices`、`GET /v1/voices/{name}/audio` — 音色管理与试听
- `POST /v1/audio/speech` — 批量或流式语音合成

### 声音设计（批量 WAV）

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "breeze-tts-2-8bit",
    "instruct": "一位温柔自信的年轻女性，声音清晰，语气亲切自然。",
    "input": "[笑] 欢迎来到今晚的科普节目。\n\n为什么天空是蓝色的？答案就在太阳光的瑞利散射里。",
    "cfg_scale": 4.0,
    "response_format": "wav",
    "loudnorm": true
  }' \
  --output output.wav
```

### 声音克隆 / 声音导演

```bash
# 仅传 voice（不传 instruct）为纯克隆，跳过 CFG 速度约快 2 倍；同时传 instruct 为声音导演
curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "breeze-tts-2-8bit",
    "voice": "my_voice",
    "instruct": "放慢语速，用克制而认真的语气讲述。",
    "input": "[清嗓子] 接下来这一点非常关键，请你仔细听完。",
    "cfg_scale": 4.0,
    "response_format": "wav"
  }' \
  --output direction.wav
```

### 低延迟流式播放（PCM + `ffplay`）

```bash
curl -sN -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "breeze-tts-2-8bit",
    "instruct": "A warm, clear young woman with a friendly tone.",
    "input": "(laugh) Streaming audio directly from Breeze TTS 2 on Apple Silicon.",
    "stream": true,
    "streaming_interval": 1.0,
    "response_format": "pcm"
  }' | ffplay -f s16le -ar 24000 -ac 1 -nodisp -autoexit -
```

### 热切换模型

```bash
curl -X POST http://127.0.0.1:8000/v1/models/load \
  -H "Content-Type: application/json" \
  -d '{"model": "ming3-tts"}'
```

## 项目结构

```text
.
├── app/
│   ├── main.py              # FastAPI 路由与 OpenAI 风格接口
│   ├── engine.py            # 单驻留推理引擎、并发锁、热切换与流式调度
│   ├── config.py            # Pydantic Settings 环境配置
│   ├── voices.py            # 本地参考音色管理与校验
│   ├── text_splitter.py     # 中英文长文本分句与段落切分
│   ├── audio_post.py        # ffmpeg 标准化、拼接、变速、响度归一与编码
│   ├── models/              # 模型注册表与适配器（breeze / ming3 / qwen3）
│   └── static/index.html    # Web 控制台与内置录音棚
├── scripts/
│   ├── run_server.sh        # 服务启动脚本
│   ├── install_launchd.sh   # macOS LaunchAgent 后台服务安装脚本
│   └── prepare_voice.sh     # 命令行参考音频标准化脚本
├── docs/                    # 模型参考手册、长文本 API 与录音规范
├── skills/local-tts/        # 供 AI Agent 调用的 Skill 说明
├── tests/                   # 离线单元测试与真机 MLX 冒烟测试
└── voices/                  # 本地克隆音色目录（默认被 git 忽略）
```

## 测试

```bash
# 运行离线单元测试（不加载真实权重）
.venv/bin/pytest

# 运行 Apple Silicon 真机 MLX 集成冒烟测试
.venv/bin/pytest -m live
```

## 详细文档

- [Breeze-TTS-2 (MLX) 技术参考手册](docs/breeze-tts-2-reference.md)
- [Ming-3.0 (MLX) 技术参考手册](docs/ming3-reference.md)
- [长文本优化、多模型热切换与局域网 API 手册](docs/long-text-and-api.md)
- [声音克隆录制与素材规范](docs/voice-cloning-guide.md)
- [Agent Skill 定义](skills/local-tts/SKILL.md)

## 模型许可说明

使用各底层模型权重时请遵守其上游许可证条款：

- **Breeze-TTS-2**：模型权重、衍生 MLX 权重及生成的音频输出受 [BreezeBlue Research and Non-Commercial License](https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/main/LICENSE) 约束，仅限研究与非商业用途。
- **Ming-3.0 / Qwen3-TTS**：请遵循对应 Hugging Face 模型仓库的开源许可协议。
