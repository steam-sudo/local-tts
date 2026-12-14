from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from app.voices import VoiceProfile

ModelFamily = Literal["breeze", "ming3", "qwen3"]
StreamingMode = Literal["native", "fragment", "chunk"]


@dataclass(frozen=True)
class ParalinguisticTag:
    tag: str
    label: str
    lang: str = "zh"


@dataclass(frozen=True)
class BuiltinVoice:
    name: str
    desc: str


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    aliases: tuple[str, ...]
    repo_id: str
    family: ModelFamily
    display_name: str
    quantization: str
    size_hint: str
    license: str
    is_custom: bool = False


@dataclass(frozen=True)
class ModelCapabilities:
    family: ModelFamily
    sample_rate: int
    default_max_chars: int
    streaming_mode: StreamingMode
    supports_voice_clone: bool = True
    supports_voice_design: bool = False
    supports_voice_direction: bool = False
    supports_structured_controls: bool = False
    supports_builtin_voices: bool = False
    supports_lang_code: bool = False
    builtin_voices: tuple[BuiltinVoice, ...] = ()
    paralinguistic_tags: tuple[ParalinguisticTag, ...] = ()
    advanced_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SynthesisRequest:
    text: str
    model: str | None = None
    voice_name: str | None = None
    response_format: str = "wav"
    speed: float = 1.0
    lang_code: str = "Chinese"
    instruct: str | None = None
    style: str | None = None
    speaker_tag: str | None = None
    emotion: str | None = None
    ming_speed: str | None = None
    pitch: str | None = None
    volume: str | None = None
    dialect: str | None = None
    cfg_scale: float | None = None
    ddpm_steps: int | None = None
    temperature: float | None = None
    sigma: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    max_tokens: int | None = None
    seed: int | None = None
    max_chars_per_chunk: int | None = None
    sentence_pause_ms: int | None = None
    paragraph_pause_ms: int | None = None
    loudnorm: bool | None = None
    stream: bool = False
    streaming_interval: float | None = None


@dataclass
class ResolvedVoice:
    voice_profile: VoiceProfile | None
    builtin_voice: str | None
    mode: str
    label: str


class BaseTTSAdapter(ABC):
    family: ModelFamily

    @abstractmethod
    def capabilities(self, model: Any | None = None) -> ModelCapabilities:
        ...

    @abstractmethod
    def resolve_voice(
        self, req: SynthesisRequest, model: Any | None = None
    ) -> ResolvedVoice:
        ...

    def default_max_chars(self) -> int:
        return self.capabilities().default_max_chars

    def first_chunk_max_chars(
        self, req: SynthesisRequest, resolved: ResolvedVoice
    ) -> int | None:
        return None

    def should_capture_anchor(
        self, chunk_idx: int, total_chunks: int, resolved: ResolvedVoice
    ) -> bool:
        return False

    @abstractmethod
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
        ...

    def on_stream_abort(self, model: Any) -> None:
        return None
