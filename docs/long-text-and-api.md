# 长文本优化、多模型热切换与局域网 API 手册

> 服务地址：`http://MBP.local:8000` 或本机 `http://127.0.0.1:8000`
> 默认长期维护主模型：`breeze-tts-2-8bit`（`mlx-community/Breeze-TTS-2-mlx-8bit`，24 kHz，原生流式）
> 同时维护备选模型：`ming3-tts`（44.1 kHz + 10 个官方内置真人音色）、`qwen3-tts`（24 kHz 轻量克隆）

---

## 1. 多模型架构与热切换

本服务采用单驻留多模型适配器架构（`app/models/`）：同一时间统一内存中仅驻留一个模型，切换模型时自动释放旧模型并执行 `gc.collect()` 与 `mx.clear_cache()`。

| 预设 ID | 别称 | 底层仓库 | 采样率 | 特点 |
| :--- | :--- | :--- | :--- | :--- |
| `breeze-tts-2-8bit`（默认） | `breeze-tts-2`, `breeze` | `mlx-community/Breeze-TTS-2-mlx-8bit` | 24 kHz | 中英双语、声音设计/克隆/导演、原生流式 |
| `breeze-tts-2-bf16` | — | `mlx-community/Breeze-TTS-2-mlx` | 24 kHz | Breeze 全精度版本 |
| `breeze-tts-2-4bit` | — | `mlx-community/Breeze-TTS-2-mlx-4bit` | 24 kHz | Breeze 轻量高速版本 |
| `ming3-tts` | `ming3`, `ming-3.0` | `mlx-community/Ming-3.0-tts-0.5B-bf16` | 44.1 kHz | 10 个官方内置音色、结构化情绪/方言控制 |
| `qwen3-tts` | `qwen3`, `qwen3-tts-8bit` | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` | 24 kHz | 轻量多语种声音克隆 |

---

## 2. 长文本优化策略

1. **自动分句与停顿控制（`app/text_splitter.py`）**：
   - 按空行（段落）→ 句末标点 → 逗号子句切分。
   - 默认单段字数按模型自动适配（`Breeze-TTS-2 = 120 字`，`Ming-3.0 / Qwen3 = 90 字`），也可通过 `max_chars_per_chunk` 覆盖。
   - 批量模式拼接时自动加入 `5ms` 淡入淡出、`sentence_pause_ms`（默认 `250ms`）与 `paragraph_pause_ms`（默认 `450ms`）。
2. **Breeze-TTS-2 Voice Design 首段音色自锁定**：
   - 纯声音设计模式合成多段文案时，首段按 55 字上限切分并自动作为第 2..N 段的参考锚点，确保长文本全篇音色一致且后续段提速约 2×。
3. **全模型参考音频内存缓存**：
   - 按 `(ref_audio_path, mtime, sample_rate)` 缓存重采样后的 `mx.array`，长文本多段克隆零重复磁盘读盘与重采样。

---

## 3. HTTP API 完整参考

若 `.env` 配置了 `API_KEY`，除 `/` 与 `/health` 外需携带 `Authorization: Bearer <API_KEY>`。

### 3.1 健康检查与模型管理
- `GET /health`：返回 `status`, `model_id`, `model_loaded`, `busy`, `switching`, `voices`, `auth_required`, `active_model`（含 `capabilities`）。
- `GET /v1/models`：列出全部预设模型及本地缓存状态（`cached`）、加载状态（`loaded`）与 `capabilities`。
- `POST /v1/models/load`：显式热切换模型，请求体 `{"model": "ming3-tts"}`。
- `POST /v1/models/unload`：卸载当前驻留模型并立即释放 MLX 统一内存缓存。

### 3.2 音色管理
- `GET /v1/voices[?model=<alias>]`：返回本地克隆音色 `voices` 与目标模型的 `builtin_voices`。
- `POST /v1/voices`：`multipart/form-data` 上传 `name`、`ref_text`、`audio`（自动 `ffmpeg` 标准化为 24 kHz 单声道 PCM16 WAV 并响度归一化，全模型通用）。
- `DELETE /v1/voices/{name}`：删除音色并清理缓存。

### 3.3 核心合成接口 `POST /v1/audio/speech`

| 字段 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `model` | `string \| null` | `null` | 留空/`default`/`tts-1` 使用当前激活模型；传入其他预设或 HF Repo ID 自动热切换 |
| `input` | `string` | 必填 | 待合成正文（1–20000 字） |
| `voice` | `string \| null` | `null` | 本地克隆音色名（Breeze/Ming/Qwen3）或 Ming 官方内置音色名（如 `灵语汐`） |
| `instruct` | `string \| null` | `null` | 自然语言声音设计或声音导演指令（Breeze 与 Ming 均支持；Breeze 支持与 `voice` 同传实现声音导演） |
| `style` | `string \| null` | `null` | 零样本声音设计描述（Breeze 中等价于 `instruct`；Ming 中进入 Voice Design） |
| `response_format` | `string` | `"wav"` | 批量支持 `wav`/`mp3`/`flac`/`opus`/`pcm`；流式仅支持 `wav`/`pcm` |
| `stream` | `bool` | `false` | 设为 `true` 启用流式分块音频返回（`StreamingResponse`） |
| `streaming_interval` | `float \| null` | `1.5` | 流式增量解码步长（秒，`0.5 – 5.0`） |
| `cfg_scale` | `float \| null` | 模型默认 | Breeze 设计/导演默认 `4.0`，Ming 默认 `2.0`（`0.5 – 10.0`） |
| `temperature` | `float \| null` | 模型默认 | Breeze 默认 `0.9`，Ming 默认 `0.0`（`0.0 – 2.0`） |
| `top_p` / `top_k` / `repetition_penalty` | `float/int \| null` | 模型默认 | Breeze / Qwen3 采样控制 |
| `max_tokens` / `seed` | `int \| null` | 模型默认 | 单段最大帧数 / 固定随机种子 |
| `speaker_tag` | `string \| null` | `"S0"` | Breeze 原生说话人标签覆盖（一般无需修改） |
| `emotion` / `ming_speed` / `pitch` / `volume` / `dialect` / `ddpm_steps` / `sigma` | — | `null` | Ming-3.0 专属结构化与扩散采样参数 |
| `lang_code` | `string` | `"Chinese"` | Qwen3 与 Ming-3.0 多语种控制（`ja`/`ko`/`de`/`fr`/`es`） |
| `speed` | `float` | `1.0` | 批量模式后期 `ffmpeg atempo` 无变调变速（`0.5 – 2.0`） |
| `max_chars_per_chunk` | `int \| null` | 自动 | 覆盖默认分句字数上限（`20 – 400`） |
| `sentence_pause_ms` / `paragraph_pause_ms` | `int \| null` | `250 / 450` | 句间 / 段间停顿毫秒 |
| `loudnorm` | `bool \| null` | `true` | 批量模式是否启用 `-16 LUFS` 响度标准化 |

**响应头指标**：
- 批量模式：`X-TTS-Model`、`X-TTS-Mode`、`X-TTS-Sample-Rate`、`X-TTS-Audio-Seconds`、`X-TTS-Elapsed-Seconds`、`X-TTS-RTF`、`X-TTS-Chunks`。
- 流式模式：`X-TTS-Model`、`X-TTS-Mode`、`X-TTS-Sample-Rate`、`X-TTS-Channels`、`X-TTS-Sample-Format`（`s16le`）、`X-TTS-Streaming-Mode`。

---

## 4. Python 调用示例（批量 + 流式）

```python
import httpx

BASE = "http://MBP.local:8000"

# 1. 批量生成（Breeze-TTS-2 声音设计）
resp = httpx.post(
    f"{BASE}/v1/audio/speech",
    json={
        "model": "breeze-tts-2-8bit",
        "instruct": "一位温柔自信的年轻女性，声音清晰，语气亲切。",
        "input": "[笑] 欢迎收看今天的科普节目。\n\n为什么天空是蓝色的？答案就在太阳光的散射里。",
        "response_format": "wav",
        "loudnorm": True,
    },
    timeout=300,
)
resp.raise_for_status()
with open("breeze_batch.wav", "wb") as f:
    f.write(resp.content)
print("RTF:", resp.headers["X-TTS-RTF"], "Mode:", resp.headers["X-TTS-Mode"])

# 2. 流式接收 WAV
with httpx.stream(
    "POST",
    f"{BASE}/v1/audio/speech",
    json={
        "model": "breeze-tts-2-8bit",
        "instruct": "A warm, clear female voice.",
        "input": "(laugh) Streaming audio directly from Apple Silicon MLX.",
        "stream": True,
        "streaming_interval": 1.0,
        "response_format": "wav",
    },
    timeout=300,
) as r:
    r.raise_for_status()
    with open("breeze_stream.wav", "wb") as f:
        for chunk in r.iter_bytes():
            f.write(chunk)
```

---

## 5. 本机服务运维与测试

```bash
# 查看健康状态与当前模型
curl -s http://127.0.0.1:8000/health | python3 -m json.tool

# 重启后台 LaunchAgent 常驻服务
launchctl kickstart -k gui/$(id -u)/com.nier.local-tts

# 运行离线单元测试（约 1 秒）
.venv/bin/pytest

# 运行真机 MLX 集成冒烟测试
.venv/bin/pytest -m live

# 查看运行日志
tail -f logs/server.log logs/error.log
```
