from typing import Any

from app.models.base import (
    BaseTTSAdapter,
    ModelCapabilities,
    ParalinguisticTag,
    ResolvedVoice,
    SynthesisRequest,
)
from app.voices import get_voice

BREEZE_DEFAULT_CFG_SCALE = 4.0
BREEZE_FIRST_CHUNK_MAX_CHARS = 55

BREEZE_TAGS: tuple[ParalinguisticTag, ...] = (
    ParalinguisticTag("[笑]", "笑声", "zh"),
    ParalinguisticTag("[叹气]", "叹气", "zh"),
    ParalinguisticTag("[咳嗽]", "咳嗽", "zh"),
    ParalinguisticTag("[清嗓子]", "清嗓子", "zh"),
    ParalinguisticTag("(laugh)", "Laugh", "en"),
    ParalinguisticTag("(sigh)", "Sigh", "en"),
    ParalinguisticTag("(cough)", "Cough", "en"),
    ParalinguisticTag("(clears throat)", "Clears throat", "en"),
)

BREEZE_ADVANCED_PARAMS: dict[str, dict[str, Any]] = {
    "cfg_scale": {
        "label": "CFG 强度（设计/导演默认 4.0）",
        "type": "float",
        "default": 4.0,
        "min": 0.5,
        "max": 10.0,
        "step": 0.5,
    },
    "temperature": {
        "label": "采样温度（默认 0.9）",
        "type": "float",
        "default": 0.9,
        "min": 0.0,
        "max": 2.0,
        "step": 0.05,
    },
    "top_p": {
        "label": "Top-P（默认 1.0）",
        "type": "float",
        "default": 1.0,
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "top_k": {
        "label": "Top-K（默认 50）",
        "type": "int",
        "default": 50,
        "min": 0,
        "max": 500,
        "step": 5,
    },
    "repetition_penalty": {
        "label": "重复惩罚（默认 1.0）",
        "type": "float",
        "default": 1.0,
        "min": 0.5,
        "max": 2.0,
        "step": 0.05,
    },
    "max_tokens": {
        "label": "单段最大帧数（默认 750）",
        "type": "int",
        "default": 750,
        "min": 50,
        "max": 2048,
        "step": 50,
    },
    "seed": {
        "label": "随机种子（留空随机）",
        "type": "int",
        "default": None,
        "min": 0,
        "max": 2147483647,
        "step": 1,
    },
    "streaming_interval": {
        "label": "流式分块间隔秒数（默认 1.5）",
        "type": "float",
        "default": 1.5,
        "min": 0.5,
        "max": 5.0,
        "step": 0.25,
    },
}


def _effective_instruct(req: SynthesisRequest) -> str | None:
    if req.instruct and req.instruct.strip():
        return req.instruct.strip()
    if req.style and req.style.strip():
        return req.style.strip()
    return None


class BreezeTTSAdapter(BaseTTSAdapter):
    family = "breeze"

    def capabilities(self, model: Any | None = None) -> ModelCapabilities:
        sr = int(getattr(model, "sample_rate", 24000)) if model is not None else 24000
        return ModelCapabilities(
            family="breeze",
            sample_rate=sr,
            default_max_chars=120,
            streaming_mode="native",
            supports_voice_clone=True,
            supports_voice_design=True,
            supports_voice_direction=True,
            supports_structured_controls=False,
            supports_builtin_voices=False,
            supports_lang_code=False,
            builtin_voices=(),
            paralinguistic_tags=BREEZE_TAGS,
            advanced_params=BREEZE_ADVANCED_PARAMS,
            notes="中英双语；支持声音设计/声音克隆/声音导演及原生流式解码。权重受 BreezeBlue 研究与非商用许可约束。",
        )

    def resolve_voice(
        self, req: SynthesisRequest, model: Any | None = None
    ) -> ResolvedVoice:
        instruct = _effective_instruct(req)
        voice_name = (req.voice_name or "").strip()

        if voice_name:
            try:
                profile = get_voice(voice_name)
            except FileNotFoundError as exc:
                raise ValueError(
                    f"Breeze-TTS-2 无内置音色，找不到本地克隆音色 '{voice_name}'。"
                    "请先上传参考音频到 voices/ 目录，或留空 voice 并填写 instruct 使用声音设计模式。"
                ) from exc
            mode = "voice_direction" if instruct else "voice_clone"
            return ResolvedVoice(
                voice_profile=profile,
                builtin_voice=None,
                mode=mode,
                label=profile.name,
            )

        if instruct:
            return ResolvedVoice(
                voice_profile=None,
                builtin_voice=None,
                mode="voice_design",
                label="design",
            )

        try:
            profile = get_voice(None)
        except FileNotFoundError as exc:
            raise ValueError(
                "Breeze-TTS-2 需要指定本地克隆音色（voice）或填写声音设计指令（instruct / style）"
            ) from exc
        return ResolvedVoice(
            voice_profile=profile,
            builtin_voice=None,
            mode="voice_clone",
            label=profile.name,
        )

    def first_chunk_max_chars(
        self, req: SynthesisRequest, resolved: ResolvedVoice
    ) -> int | None:
        if resolved.mode == "voice_design":
            return BREEZE_FIRST_CHUNK_MAX_CHARS
        return None

    def should_capture_anchor(
        self, chunk_idx: int, total_chunks: int, resolved: ResolvedVoice
    ) -> bool:
        return resolved.mode == "voice_design" and chunk_idx == 0 and total_chunks > 1

    def build_generate_kwargs(
        self,
        chunk_text: str,
        req: SynthesisRequest,
        resolved: ResolvedVoice,
        *,
        chunk_idx: int,
        ref_audio_arr: Any | None,
        anchor: tuple[Any, str] | None,
        stream: bool,
    ) -> dict[str, Any]:
        # Breeze injects `[{voice}]` as a speaker token; never forward local profile names here.
        speaker = (req.speaker_tag or "S0").strip() or "S0"
        gen_kwargs: dict[str, Any] = {
            "text": chunk_text,
            "voice": speaker,
            "split_pattern": None,
        }

        if anchor is not None and resolved.mode == "voice_design":
            anchor_audio, anchor_text = anchor
            gen_kwargs["ref_audio"] = anchor_audio
            gen_kwargs["ref_text"] = anchor_text
            # Clone directly from Chunk 0 anchor so timbre stays locked and 2x CFG overhead is skipped.
            gen_kwargs["cfg_scale"] = None
        else:
            if resolved.voice_profile is not None:
                gen_kwargs["ref_audio"] = (
                    ref_audio_arr
                    if ref_audio_arr is not None
                    else str(resolved.voice_profile.ref_audio)
                )
                gen_kwargs["ref_text"] = resolved.voice_profile.ref_text

            instruct = _effective_instruct(req)
            if instruct:
                gen_kwargs["instruct"] = instruct
                # mlx-audio disables CFG when cfg_scale is None; Breeze requires ~4.0 for instruction following.
                gen_kwargs["cfg_scale"] = (
                    BREEZE_DEFAULT_CFG_SCALE if req.cfg_scale is None else req.cfg_scale
                )
            else:
                gen_kwargs["cfg_scale"] = None

        if req.max_tokens is not None:
            gen_kwargs["max_tokens"] = req.max_tokens
        if req.temperature is not None:
            gen_kwargs["temperature"] = req.temperature
        if req.top_p is not None:
            gen_kwargs["top_p"] = req.top_p
        if req.top_k is not None:
            gen_kwargs["top_k"] = req.top_k
        if req.repetition_penalty is not None:
            gen_kwargs["repetition_penalty"] = req.repetition_penalty
        if req.seed is not None:
            gen_kwargs["seed"] = req.seed + chunk_idx
        if stream:
            gen_kwargs["stream"] = True
            if req.streaming_interval is not None:
                gen_kwargs["streaming_interval"] = req.streaming_interval

        return gen_kwargs

    def on_stream_abort(self, model: Any) -> None:
        tokenizer = getattr(model, "audio_tokenizer", None)
        decoder = getattr(tokenizer, "decoder", None)
        reset = getattr(decoder, "reset_streaming_state", None)
        if callable(reset):
            reset()
