# Breeze-TTS-2 (MLX) 技术参考手册

> **长期维护主模型**：默认 `mlx-community/Breeze-TTS-2-mlx-8bit`（4.60 GB，`mxfp8` 量化，原生 24 kHz 单声道，Apple Silicon MLX 推理）
> **底层实现**：`mlx_audio/tts/models/breeze_tts/breeze_tts.py`（要求 `mlx-audio>=0.6.10`）
> **适配器位置**：`app/models/breeze.py`

> **许可证提醒（重要）**：
> 上游推理代码为 Apache-2.0，但 **Breeze-TTS-2 模型权重、衍生 MLX 权重以及本地自托管生成的音频输出受 [BreezeBlue Research and Non-Commercial License](https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/main/LICENSE) 约束，仅限研究与非商业用途**。如需商用请遵循 BreezeBlue 官方条款或切换至其他商业许可模型。

---

## 1. 可用 MLX 量化版本（均已在目录中预设）

| 预设别名 | Hugging Face 仓库 | 量化方式 | 磁盘体积 | 推荐场景 |
| :--- | :--- | :--- | :--- | :--- |
| **`breeze-tts-2-8bit`**（默认，别名 `breeze-tts-2` / `breeze`） | `mlx-community/Breeze-TTS-2-mlx-8bit` | `mxfp8` (gs=32) | 4.60 GB | **默认推荐**：音质接近 bf16，在 M1/M2/M3/M4 Pro 内存带宽下解码更快，约占 5–6 GB 统一内存 |
| **`breeze-tts-2-bf16`** | `mlx-community/Breeze-TTS-2-mlx` | `bf16` | 7.63 GB | 全精度无损参考，32 GB+ 内存充裕且追求极限细节时选用 |
| **`breeze-tts-2-4bit`** | `mlx-community/Breeze-TTS-2-mlx-4bit` | `mxfp4` (gs=32) | 3.04 GB | 16 GB 内存或追求更低首音延迟与更高吞吐 |

可通过 `POST /v1/models/load` 或 Web UI 顶部模型选择器随时热切换，切换时会自动卸载旧模型并清理 MLX 统一内存缓存。

---

## 2. 三大核心模式

Breeze-TTS-2 原生支持中英双语，不设固定内置音色列表，围绕以下三种模式工作：

| 模式 | 所需字段 | `cfg_scale` 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| **声音设计（Voice Design）** | `instruct`（或 `style`），不传 `voice` | 自动默认 **`4.0`** | 零样本用自然语言描述音色与风格，描述语言应与正文语言一致 |
| **声音克隆（Voice Clone）** | `voice`（对应 `voices/<name>/`），不传 `instruct` | 自动 **`None`**（关闭 CFG） | 复刻参考音频的音色与韵律；关闭 CFG 可省去双倍前向计算（约 2× 提速） |
| **声音导演（Voice Direction）** | `voice` + `instruct` 同时传入 | 自动默认 **`4.0`** | 保留参考音频的说话人身份，同时用自然语言调整语速、情绪、强弱与表现力 |

### 长文本 Voice Design 音色自锁定机制
纯声音设计模式在长文本被拆成多段时，如果每段独立随机采样容易出现说话人漂移。本服务在 `BreezeTTSAdapter` + `TTSEngine` 中内置了自动锚点锁定：
1. 首段自动按 `55` 字上限切分，使其落在 `0.5s – 15.0s` 最佳参考音频时长内。
2. 首段合成完成后，自动将首段波形（`mx.array`）与首段文本作为第 2..N 段的参考锚点并以纯克隆路径（关闭 CFG）继续生成——既锁定全篇音色一致，又让后续段落提速约一倍。
3. 无论是批量合成还是流式合成均自动生效。

---

## 3. 行内副语言事件标签

直接插入正文任意位置即可生效（中英文括号风格不同）：

- **中文（方括号）**：`[笑]`、`[叹气]`、`[咳嗽]`、`[清嗓子]`
- **英文（圆括号）**：`(laugh)`、`(sigh)`、`(cough)`、`(clears throat)`

示例：
- 中文：`[笑] 欢迎来到今晚的故事时间，让我们一起开始吧。`
- 英文：`(clears throat) We need to discuss what happened last night.`

---

## 4. 推理参数调优指南

| 参数 | 默认值 | 建议范围 | 说明 |
| :--- | :--- | :--- | :--- |
| `cfg_scale` | 设计/导演 `4.0`；纯克隆 `None` | `2.5 – 5.0` | 指令遵循强度。过高可能带来轻度紧绷感，过低则指令效果偏弱 |
| `temperature` | `0.9` | `0.6 – 1.0` | 采样随机性；调低更稳重克制，调高更有情绪起伏 |
| `top_p` | `1.0` | `0.85 – 1.0` | 核采样截断 |
| `top_k` | `50` | `20 – 80` | Top-K 采样上限 |
| `repetition_penalty` | `1.0` | `1.0 – 1.15` | 轻度抑制长句重复卡顿 |
| `max_tokens` | `750` | `300 – 1200` | 单段最大声学帧数（12.5 Hz，750 帧 ≈ 60 秒） |
| `seed` | `null` | `>= 0` | 固定随机种子复现结果（多段合成自动按 `seed + chunk_idx` 递增） |
| `streaming_interval` | `1.5` | `0.5 – 3.0` | 流式增量解码步长（秒）；越小首音越快、单块解码开销略增 |

---

## 5. 调用示例

### 5.1 声音设计（批量 WAV + `-16 LUFS`）
```bash
curl -X POST http://MBP.local:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "breeze-tts-2-8bit",
    "instruct": "一位温柔自信的年轻女性，声音清晰，语气亲切自然。",
    "input": "[笑] 欢迎来到今晚的故事时间，让我们一起开始吧。",
    "cfg_scale": 4.0,
    "response_format": "wav",
    "loudnorm": true
  }' \
  --output breeze_design.wav
```

### 5.2 声音导演（克隆音色 + 表达指令）
```bash
curl -X POST http://MBP.local:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "breeze-tts-2-8bit",
    "voice": "my_voice",
    "instruct": "放慢语速，用克制而认真的语气讲述。",
    "input": "[清嗓子] 接下来这一点非常关键，请你仔细听完。",
    "cfg_scale": 4.0,
    "response_format": "wav"
  }' \
  --output breeze_direction.wav
```

### 5.3 原生低延迟流式播放（`curl` + `ffplay`）
```bash
curl -sN -X POST http://MBP.local:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "breeze-tts-2-8bit",
    "instruct": "一位充满好奇心的年轻科普博主，声音清脆明亮。",
    "input": "[笑] 你有没有想过，为什么天空是蓝色的？",
    "stream": true,
    "streaming_interval": 1.0,
    "response_format": "pcm"
  }' | ffplay -f s16le -ar 24000 -ac 1 -nodisp -autoexit -
```
