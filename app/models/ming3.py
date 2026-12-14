from typing import Any

from app.models.base import (
    BaseTTSAdapter,
    BuiltinVoice,
    ModelCapabilities,
    ParalinguisticTag,
    ResolvedVoice,
    SynthesisRequest,
)
from app.voices import get_voice

BUILTIN_MING_VOICES: tuple[BuiltinVoice, ...] = (
    BuiltinVoice("灵语汐", "少女音 · 朝气清脆明亮"),
    BuiltinVoice("灵小安", "少女音 · 二次元甜美萌系"),
    BuiltinVoice("灵婉", "少女音 · 清澈甜美治愈"),
    BuiltinVoice("灵小雅", "少女音 · 元气甜美播报"),
    BuiltinVoice("灵小汐", "少女音 · 邻家清澈自然"),
    BuiltinVoice("灵楷", "男声 · 磁性纪录片旁白"),
    BuiltinVoice("灵小锋", "男声 · 温暖笃定稳重"),
    BuiltinVoice("灵旭", "男声 · 清澈书卷气"),
    BuiltinVoice("灵朵儿", "女声 · 温润知性纪录片"),
    BuiltinVoice("灵小芸", "女声 · 温暖知性播客"),
)
BUILTIN_MING_VOICE_NAMES = {v.name for v in BUILTIN_MING_VOICES}

MING3_TAGS: tuple[ParalinguisticTag, ...] = (
    ParalinguisticTag("[Breathing]", "吸气", "zh"),
    ParalinguisticTag("[Sigh]", "叹气", "zh"),
    ParalinguisticTag("[Laughter]", "笑声", "zh"),
    ParalinguisticTag("[Uhm]", "嗯…", "zh"),
    ParalinguisticTag("[Cough]", "轻咳", "zh"),
    ParalinguisticTag("[Surprise-ah]", "惊讶啊", "zh"),
    ParalinguisticTag("[Surprise-oh]", "惊讶哦", "zh"),
    ParalinguisticTag("[Question-ei]", "疑问诶", "zh"),
    ParalinguisticTag("[Confirmation-en]", "肯定嗯", "zh"),
    ParalinguisticTag("[Dissatisfaction-hnn]", "不满哼", "zh"),
)

MING3_ADVANCED_PARAMS: dict[str, dict[str, Any]] = {
    "cfg_scale": {
        "label": "CFG 强度（默认 2.0）",
        "type": "float",
        "default": 2.0,
        "min": 0.5,
        "max": 5.0,
        "step": 0.1,
    },
    "ddpm_steps": {
        "label": "采样步数 ddpm_steps（默认 10）",
        "type": "int",
        "default": 10,
        "min": 4,
        "max": 30,
        "step": 1,
    },
    "temperature": {
        "label": "采样温度（默认 0.0）",
        "type": "float",
        "default": 0.0,
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "sigma": {
        "label": "采样噪声 sigma（默认 0.25）",
        "type": "float",
        "default": 0.25,
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
}

_MING3_EXTRA_LANGS = {"de", "es", "fr", "ja", "ko"}


def resolve_builtin_ming_voice(name: str | None) -> str | None:
    if not name:
        return None
    cleaned = name.strip()
    if cleaned.startswith("builtin:"):
        return cleaned[len("builtin:") :].strip() or None
    if cleaned in BUILTIN_MING_VOICE_NAMES:
        return cleaned
    return None


def build_ming_instruct(req: SynthesisRequest) -> str | None:
    if req.instruct and req.instruct.strip():
        return req.instruct.strip()
    kwargs: dict[str, str] = {}
    if req.emotion:
        kwargs["emotion"] = req.emotion
    if req.ming_speed:
        kwargs["speed"] = req.ming_speed
    if req.pitch:
        kwargs["pitch"] = req.pitch
    if req.volume:
        kwargs["volume"] = req.volume
    if req.dialect:
        kwargs["dialect"] = req.dialect
    if req.style and req.style.strip():
        kwargs["style"] = req.style.strip()
    if not kwargs:
        return None
    from mlx_audio.tts.models.bailingmm.bailingmm import ming3_instruction

    return ming3_instruction(**kwargs)


class Ming3Adapter(BaseTTSAdapter):
    family = "ming3"

    def capabilities(self, model: Any | None = None) -> ModelCapabilities:
        sr = int(getattr(model, "sample_rate", 44100)) if model is not None else 44100
        return ModelCapabilities(
            family="ming3",
            sample_rate=sr,
            default_max_chars=90,
            streaming_mode="fragment",
            supports_voice_clone=True,
            supports_voice_design=True,
            supports_voice_direction=False,
            supports_structured_controls=True,
            supports_builtin_voices=True,
            supports_lang_code=True,
            builtin_voices=BUILTIN_MING_VOICES,
            paralinguistic_tags=MING3_TAGS,
            advanced_params=MING3_ADVANCED_PARAMS,
            notes="原生 44.1 kHz 输出，支持 10 个官方内置真人音色、结构化情绪/方言/基础属性与 14 个副语言标签。",
        )

    def resolve_voice(
        self, req: SynthesisRequest, model: Any | None = None
    ) -> ResolvedVoice:
        has_design_or_freeform = bool(
            (req.style and req.style.strip()) or (req.instruct and req.instruct.strip())
        )
        builtin = (
            resolve_builtin_ming_voice(req.voice_name)
            if not has_design_or_freeform
            else None
        )
        if builtin:
            return ResolvedVoice(
                voice_profile=None,
                builtin_voice=builtin,
                mode="builtin_voice",
                label=builtin,
            )
        if has_design_or_freeform and not (req.voice_name or "").strip():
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
        ming_instruct = build_ming_instruct(req)
        gen_kwargs: dict[str, Any] = {"text": chunk_text}

        if resolved.builtin_voice:
            gen_kwargs["voice"] = resolved.builtin_voice
        elif resolved.voice_profile is not None:
            gen_kwargs["ref_audio"] = (
                ref_audio_arr
                if ref_audio_arr is not None
                else str(resolved.voice_profile.ref_audio)
            )
            gen_kwargs["ref_text"] = resolved.voice_profile.ref_text
        elif ming_instruct:
            gen_kwargs["use_zero_spk_emb"] = True
        else:
            raise ValueError("未指定克隆音色、内置音色或声音设计描述")

        if ming_instruct and not resolved.builtin_voice:
            gen_kwargs["instruct"] = ming_instruct
        if req.lang_code and req.lang_code.lower() in _MING3_EXTRA_LANGS:
            gen_kwargs["lang_code"] = req.lang_code.lower()
        if req.cfg_scale is not None:
            gen_kwargs["cfg_scale"] = req.cfg_scale
        if req.ddpm_steps is not None:
            gen_kwargs["ddpm_steps"] = req.ddpm_steps
        if req.temperature is not None:
            gen_kwargs["temperature"] = req.temperature
        if req.sigma is not None:
            gen_kwargs["sigma"] = req.sigma
        if stream:
            gen_kwargs["stream"] = True

        return gen_kwargs
