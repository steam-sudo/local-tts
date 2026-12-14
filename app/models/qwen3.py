from typing import Any

from app.models.base import (
    BaseTTSAdapter,
    ModelCapabilities,
    ResolvedVoice,
    SynthesisRequest,
)
from app.voices import get_voice

QWEN3_ADVANCED_PARAMS: dict[str, dict[str, Any]] = {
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
        "label": "重复惩罚（ICL 最低 1.5）",
        "type": "float",
        "default": 1.5,
        "min": 1.0,
        "max": 2.5,
        "step": 0.05,
    },
    "max_tokens": {
        "label": "单段最大 Token 数",
        "type": "int",
        "default": 1200,
        "min": 50,
        "max": 2048,
        "step": 50,
    },
}


class Qwen3Adapter(BaseTTSAdapter):
    family = "qwen3"

    def capabilities(self, model: Any | None = None) -> ModelCapabilities:
        sr = int(getattr(model, "sample_rate", 24000)) if model is not None else 24000
        tts_type = getattr(getattr(model, "config", None), "tts_model_type", "base")
        return ModelCapabilities(
            family="qwen3",
            sample_rate=sr,
            default_max_chars=90,
            streaming_mode="native",
            supports_voice_clone=True,
            supports_voice_design=(tts_type == "voice_design"),
            supports_voice_direction=False,
            supports_structured_controls=False,
            supports_builtin_voices=False,
            supports_lang_code=True,
            builtin_voices=(),
            paralinguistic_tags=(),
            advanced_params=QWEN3_ADVANCED_PARAMS,
            notes="24 kHz 轻量多语种声音克隆模型（Base 版需上传参考音频与文本）。",
        )

    def resolve_voice(
        self, req: SynthesisRequest, model: Any | None = None
    ) -> ResolvedVoice:
        tts_type = getattr(getattr(model, "config", None), "tts_model_type", "base")
        instruct = (req.instruct or "").strip() or (req.style or "").strip() or None
        if tts_type == "voice_design" and instruct and not (req.voice_name or "").strip():
            return ResolvedVoice(
                voice_profile=None,
                builtin_voice=None,
                mode="voice_design",
                label="design",
            )
        try:
            profile = get_voice(req.voice_name)
        except FileNotFoundError as exc:
            raise ValueError(str(exc)) from exc
        return ResolvedVoice(
            voice_profile=profile,
            builtin_voice=None,
            mode="voice_clone",
            label=profile.name,
        )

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
        gen_kwargs: dict[str, Any] = {
            "text": chunk_text,
            "lang_code": req.lang_code,
            "split_pattern": None,
        }
        if resolved.voice_profile is not None:
            gen_kwargs["ref_audio"] = (
                ref_audio_arr
                if ref_audio_arr is not None
                else str(resolved.voice_profile.ref_audio)
            )
            gen_kwargs["ref_text"] = resolved.voice_profile.ref_text
        else:
            instruct = (req.instruct or "").strip() or (req.style or "").strip() or None
            if instruct:
                gen_kwargs["instruct"] = instruct

        if req.temperature is not None:
            gen_kwargs["temperature"] = req.temperature
        if req.top_p is not None:
            gen_kwargs["top_p"] = req.top_p
        if req.top_k is not None:
            gen_kwargs["top_k"] = req.top_k
        if req.repetition_penalty is not None:
            gen_kwargs["repetition_penalty"] = req.repetition_penalty
        if req.max_tokens is not None:
            gen_kwargs["max_tokens"] = req.max_tokens
        if stream:
            gen_kwargs["stream"] = True
            if req.streaming_interval is not None:
                gen_kwargs["streaming_interval"] = req.streaming_interval

        return gen_kwargs

    def on_stream_abort(self, model: Any) -> None:
        tokenizer = getattr(model, "speech_tokenizer", None)
        decoder = getattr(tokenizer, "decoder", None)
        reset = getattr(decoder, "reset_streaming_state", None)
        if callable(reset):
            reset()
