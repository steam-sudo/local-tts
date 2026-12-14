---
name: local-tts
description: Use when generating voiceovers, narration, cloned speech, voice-designed audio, voice-directed performances, or streaming audio via the LAN Local TTS server (MLX Breeze-TTS-2 at http://MBP.local:8000). Handles Chinese/English script preprocessing, Breeze-TTS-2 inline vocal events, Voice Design / Voice Clone / Voice Direction modes, parameter tuning, and audio export.
---

# Local TTS 语音合成技能（Breeze-TTS-2 MLX）

通过局域网内的本地 Apple Silicon MLX 语音合成服务（长期固定使用 **Breeze-TTS-2**，原生 24 kHz 中英双语）生成高质量短视频旁白、克隆人声、自然语言声音设计、声音导演或低延迟流式音频。

- **默认服务地址**：`${LOCAL_TTS_URL:-http://MBP.local:8000}`（若 `.local` 无法解析，改用 `http://<LAN_IP>:8000`）
- **可选鉴权**：若设置了 `LOCAL_TTS_API_KEY`，请求头加 `Authorization: Bearer $LOCAL_TTS_API_KEY`
- **默认固定模型**：`breeze-tts-2-8bit`（`mlx-community/Breeze-TTS-2-mlx-8bit`，24 kHz 单声道，支持声音设计 / 声音克隆 / 声音导演 / 原生流式；仅当用户明确要求其他精度时才传 `breeze-tts-2-bf16` 或 `breeze-tts-2-4bit`）
- **重要约束**：不要传 Ming-3.0 的内置音色名（如 `灵语汐`）、旧副语言标签（如 `[Breathing]`）或旧参数（`emotion` / `ddpm_steps` / `ming_speed` / `dialect`）。

---

## 执行工作流（严格按顺序）

### 第 1 步：检查服务与本地克隆音色
调用前先确认服务在线并获取已保存的本地克隆音色：

```bash
TTS_URL="${LOCAL_TTS_URL:-http://MBP.local:8000}"
AUTH_HEADER=()
[ -n "${LOCAL_TTS_API_KEY:-}" ] && AUTH_HEADER=(-H "Authorization: Bearer $LOCAL_TTS_API_KEY")

curl -sS "$TTS_URL/health"
curl -sS "${AUTH_HEADER[@]}" "$TTS_URL/v1/voices"
```

- 检查 `active_model.alias` 是否为 `breeze-tts-2-8bit`（若不是，在合成请求里显式传 `"model": "breeze-tts-2-8bit"` 即可自动切回）。
- **模式决策规则**：
  1. **用户指定了克隆音色，且无需改变语气** → 用 **声音克隆（Voice Clone）**：传 `voice: "<音色名>"`，**不传 `instruct`**（跳过 CFG，速度约快 2×）。
  2. **用户指定了克隆音色，且要求控制语气/情绪/语速** → 用 **声音导演（Voice Direction）**：同时传 `voice: "<音色名>"` 与 `instruct`，`cfg_scale: 4.0`。
  3. **用户未指定克隆音色（或 `voices` 为空），或要求捏新声音** → 用 **声音设计（Voice Design）**：**不要传 `voice`**，用自然语言写 `instruct`（`cfg_scale: 4.0`）。

### 第 2 步：文案预处理（提质关键）
1. **清除非朗读字符**：去掉 Markdown 符号（`**`、`#`、`- `、反引号、URL）。
2. **数字与单位口语化**（中文科普/旁白推荐）：把容易误读的写法转为自然读法，如 `2026年` → `二零二六年`、`95%` → `百分之九十五`、`3.14` → `三点一四`、`-40℃` → `零下四十摄氏度`。
3. **用空行控制段落节奏**：按知识点/转折点拆段并留一个空行，服务端会自动在段间插入 `450ms` 停顿、句间插入 `250ms` 停顿；长文纯声音设计模式下，服务端会自动用首段锁定音色并在后续段提速。
4. **仅使用 Breeze-TTS-2 原生行内副语言事件**（克制使用，每 1–2 分钟文案 2–4 个即可）：
   - **中文（必须用方括号 `[]`）**：`[笑]`、`[叹气]`、`[咳嗽]`、`[清嗓子]`
   - **英文（必须用圆括号 `()`）**：`(laugh)`、`(sigh)`、`(cough)`、`(clears throat)`

### 第 3 步：选择模式与参数

| 模式 | 必填字段 | 推荐参数 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **声音设计（Voice Design）** | `instruct`（不传 `voice`） | `cfg_scale: 4.0` | 无需参考音频，直接按描述生成定制人声 |
| **声音克隆（Voice Clone）** | `voice`（不传 `instruct`） | 不传 `cfg_scale`（关闭 CFG 更快） | 1:1 复刻 `voices/<name>/` 里的真人参考音色 |
| **声音导演（Voice Direction）** | `voice` + `instruct` | `cfg_scale: 4.0` | 保持克隆音色身份，同时引导情绪、节奏与强弱 |
| **低延迟流式（Streaming）** | 以上任一模式 + `stream: true` | `response_format: "wav"` 或 `"pcm"`，`streaming_interval: 1.0` | 实时播放、边生成边输出 |

**`instruct` 编写原则与常用模板**（指令语言务必与正文语言一致）：
- 温柔知性科普女声：`"一位温柔自信的年轻女性，声音清晰，语气亲切自然，表达轻快而富有感染力。"`
- 磁性纪录片男声：`"一位声音低沉有磁性的成熟男性纪录片旁白，吐字清晰，节奏从容舒缓，充满理性与厚度。"`
- 活力短视频解说：`"一位充满好奇心的年轻科普博主，声音清脆明亮，语速适中，语气生动有趣。"`
- 声音导演（严肃放慢）：`"放慢语速，用克制而认真的语气讲述，重点字句略微停顿。"`
- 英文旁白：`"A warm, thoughtful young woman with a clear voice and a calm, expressive delivery."`

**完整参数速查（`POST /v1/audio/speech` JSON 字段）**：

| 字段 | 类型 | 默认值 | 取值范围 / 填写说明 |
| :--- | :--- | :--- | :--- |
| `input` | `string` | **必填** | `1–20000` 字，支持中英双语及上述 8 个行内副语言标签 |
| `model` | `string` | `"breeze-tts-2-8bit"` | 默认留空即可；需切换精度时可传 `"breeze-tts-2-bf16"` / `"breeze-tts-2-4bit"` |
| `voice` | `string \| null` | `null` | 本地克隆音色名（对应 `voices/<name>/`）；声音设计模式必须留空或省略 |
| `instruct` | `string \| null` | `null` | 最长 1000 字，声音设计人设或声音导演表达指令（语言与正文一致） |
| `response_format` | `string` | `"wav"` | 批量支持 `"wav"` / `"mp3"` / `"flac"` / `"opus"` / `"pcm"`；流式仅支持 `"wav"` / `"pcm"` |
| `cfg_scale` | `float \| null` | 设计/导演 `4.0`；纯克隆关闭 | `0.5–10.0`（建议 `2.5–5.0`），控制指令遵循强度 |
| `temperature` | `float \| null` | `0.9` | `0.0–2.0`（建议 `0.6–1.0`），调低更稳重、调高更有起伏 |
| `top_p` | `float \| null` | `1.0` | `0.0–1.0`，核采样截断 |
| `top_k` | `int \| null` | `50` | `0–500`，Top-K 采样上限 |
| `repetition_penalty` | `float \| null` | `1.0` | `>0.0–3.0`（长句偶发卡顿时建议 `1.05–1.15`） |
| `max_tokens` | `int \| null` | `750` | `50–2048`，单段最大声学帧数（12.5 Hz，750 帧 ≈ 60 秒） |
| `seed` | `int \| null` | `null` | `0–4294967295`，固定随机种子复现同文案结果 |
| `speed` | `float` | `1.0` | `0.5–2.0`，批量模式后期无变调变速（微调用 `1.05`） |
| `loudnorm` | `bool` | `true` | 批量模式是否启用 `-16 LUFS` 响度标准化（剪映/PR 成片建议 `true` + `"wav"`） |
| `max_chars_per_chunk` | `int \| null` | `120` | `20–400`，单段自动分句字数上限 |
| `sentence_pause_ms` | `int` | `250` | `0–2000`，句间静音停顿毫秒 |
| `paragraph_pause_ms` | `int` | `450` | `0–3000`，段间（空行）静音停顿毫秒 |
| `stream` | `bool` | `false` | `true` 开启低延迟流式输出（不走 `speed`/`loudnorm` 后期） |
| `streaming_interval` | `float` | `1.5` | `0.5–5.0` 秒，流式增量解码步长（越小首音越快） |

### 附：上传新的克隆音色（`POST /v1/voices`）
若用户提供了一段 6–12 秒干净参考音频及其逐字稿，可先入库再调用克隆/声音导演模式：

```bash
curl -sS -X POST "$TTS_URL/v1/voices" \
  "${AUTH_HEADER[@]}" \
  -F "name=my_voice" \
  -F "ref_text=这是参考音频里一字不差的逐字稿。" \
  -F "audio=@/path/to/clean_sample.wav"
```

### 第 4 步：调用 API 生成音频

服务端使用单并发 GPU 推理锁，1–2 分钟长文案请将超时设为 `>= 300` 秒。

#### 示例 A：声音设计（批量 WAV 成片，最常用）
```bash
TTS_URL="${LOCAL_TTS_URL:-http://MBP.local:8000}"
AUTH_HEADER=()
[ -n "${LOCAL_TTS_API_KEY:-}" ] && AUTH_HEADER=(-H "Authorization: Bearer $LOCAL_TTS_API_KEY")

curl -sS --max-time 300 -D /tmp/tts_headers.txt \
  -X POST "$TTS_URL/v1/audio/speech" \
  -H "Content-Type: application/json" \
  "${AUTH_HEADER[@]}" \
  -d '{
    "model": "breeze-tts-2-8bit",
    "instruct": "一位温柔自信的年轻女性，声音清晰，语气亲切自然，表达轻快而富有感染力。",
    "input": "[笑] 你有没有想过，为什么天空是蓝色的？\n\n其实这和太阳光的瑞利散射有关。蓝光波长比红光短得多，穿过大气层时更容易被空气分子散射到四面八方。",
    "cfg_scale": 4.0,
    "response_format": "wav",
    "sentence_pause_ms": 250,
    "paragraph_pause_ms": 450,
    "loudnorm": true
  }' \
  --output output.wav
```

#### 示例 B：声音克隆 / 声音导演（使用 `voices/<name>/` 音色）
```bash
# 纯克隆去掉 "instruct" 和 "cfg_scale" 即可提速约 2 倍
curl -sS --max-time 300 -D /tmp/tts_headers.txt \
  -X POST "$TTS_URL/v1/audio/speech" \
  -H "Content-Type: application/json" \
  "${AUTH_HEADER[@]}" \
  -d '{
    "model": "breeze-tts-2-8bit",
    "voice": "my_voice",
    "instruct": "放慢语速，用克制而认真的语气讲述。",
    "input": "[清嗓子] 接下来这一点非常关键，请你仔细听完。",
    "cfg_scale": 4.0,
    "response_format": "wav",
    "loudnorm": true
  }' \
  --output output.wav
```

#### 示例 C：原生流式输出（低延迟 WAV / PCM）
```bash
curl -sSN --max-time 300 -D /tmp/tts_headers.txt \
  -X POST "$TTS_URL/v1/audio/speech" \
  -H "Content-Type: application/json" \
  "${AUTH_HEADER[@]}" \
  -d '{
    "model": "breeze-tts-2-8bit",
    "instruct": "A bright, friendly young woman with a clear voice.",
    "input": "(laugh) Streaming audio directly from Breeze TTS 2 on Apple Silicon.",
    "cfg_scale": 4.0,
    "stream": true,
    "streaming_interval": 1.0,
    "response_format": "wav"
  }' \
  --output output_stream.wav
```

### 第 5 步：校验输出并汇报
检查 HTTP 状态码为 `200`、音频文件体积 > 0，并读取响应头指标（模型、模式、时长、耗时、RTF、分段数）汇报给用户：

```bash
grep -iE "^HTTP|^X-TTS-" /tmp/tts_headers.txt && ls -lh output.wav
```

---

## 常见错误速查
- **400 Breeze-TTS-2 无内置音色**：不要传 Ming 内置音色名；克隆模式需先 `GET /v1/voices` 核对本地音色名，无本地音色时留空 `voice` 并填写 `instruct` 走声音设计模式。
- **400 流式输出仅支持 wav 或 pcm**：启用 `stream: true` 时必须将 `response_format` 设为 `"wav"` 或 `"pcm"`。
- **401 Unauthorized**：检查 `LOCAL_TTS_API_KEY` 是否与服务端 `.env` 一致。
- **连接超时 / 无法解析 `MBP.local`**：改用 `http://<LAN_IP>:8000`，并确认 Mac 端服务在线。
