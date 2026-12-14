import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from app.audio_post import normalize_reference_audio
from app.config import settings

_VOICE_NAME_RE = re.compile(r"^[a-zA-Z0-9_\-一-鿿]{1,48}$")


@dataclass
class VoiceProfile:
    name: str
    ref_audio: Path
    ref_text: str
    duration_sec: float


def validate_voice_name(name: str) -> str:
    cleaned = name.strip()
    if not _VOICE_NAME_RE.match(cleaned):
        raise ValueError("音色名称仅支持中英文、数字、下划线或短横线（1-48 字符）")
    return cleaned


def evaluate_voice_warnings(duration_sec: float) -> list[str]:
    warnings: list[str] = []
    if duration_sec < 3.0:
        warnings.append(
            f"参考音频仅 {duration_sec:.1f} 秒（推荐 6–10 秒），音色特征可能偏弱。"
        )
    elif duration_sec > 15.0:
        warnings.append(
            f"参考音频长达 {duration_sec:.1f} 秒（推荐 6–10 秒、不超过 15 秒），过长可能影响克隆稳定性。"
        )
    return warnings


def list_voices() -> list[VoiceProfile]:
    voices: list[VoiceProfile] = []
    if not settings.voices_dir.exists():
        return voices

    for d in sorted(settings.voices_dir.iterdir()):
        if not d.is_dir():
            continue
        wav = d / "ref.wav"
        txt = d / "ref.txt"
        if wav.is_file() and txt.is_file():
            try:
                dur = float(sf.info(str(wav)).duration)
            except Exception:
                dur = 0.0
            voices.append(
                VoiceProfile(
                    name=d.name,
                    ref_audio=wav,
                    ref_text=txt.read_text(encoding="utf-8").strip(),
                    duration_sec=round(dur, 2),
                )
            )
    return voices


def get_voice(name: str | None) -> VoiceProfile:
    target = (name or "").strip() or settings.default_voice
    if not target:
        all_voices = list_voices()
        if not all_voices:
            raise FileNotFoundError("尚未配置任何克隆音色，请先上传参考音频或放入 voices/ 目录")
        return all_voices[0]

    safe_target = validate_voice_name(target)
    voice_dir = settings.voices_dir / safe_target
    wav = voice_dir / "ref.wav"
    txt = voice_dir / "ref.txt"
    if not (wav.is_file() and txt.is_file()):
        raise FileNotFoundError(f"找不到音色 '{safe_target}'（需要 voices/{safe_target}/ref.wav 和 ref.txt）")

    dur = float(sf.info(str(wav)).duration)
    return VoiceProfile(
        name=safe_target,
        ref_audio=wav,
        ref_text=txt.read_text(encoding="utf-8").strip(),
        duration_sec=round(dur, 2),
    )


def save_voice(name: str, audio_bytes: bytes, filename: str, ref_text: str) -> VoiceProfile:
    safe_name = validate_voice_name(name)
    cleaned_text = ref_text.strip()
    if not cleaned_text:
        raise ValueError("参考文本 ref_text 不能为空")

    voice_dir = settings.voices_dir / safe_name
    existed = voice_dir.exists()
    voice_dir.mkdir(parents=True, exist_ok=True)
    dst_wav = voice_dir / "ref.wav"
    dst_txt = voice_dir / "ref.txt"

    suffix = Path(filename or "upload.wav").suffix or ".wav"
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_path = Path(tmpdir) / f"raw{suffix}"
        tmp_norm = Path(tmpdir) / "norm.wav"
        raw_path.write_bytes(audio_bytes)
        duration = normalize_reference_audio(raw_path, tmp_norm)
        if duration <= 0.1:
            if not existed:
                shutil.rmtree(voice_dir, ignore_errors=True)
            raise ValueError("参考音频时长过短（需大于 0.1 秒），请确认麦克风或音频文件包含有效人声")
        shutil.copyfile(tmp_norm, dst_wav)

    dst_txt.write_text(cleaned_text, encoding="utf-8")
    return VoiceProfile(
        name=safe_name,
        ref_audio=dst_wav,
        ref_text=cleaned_text,
        duration_sec=round(duration, 2),
    )


def delete_voice(name: str) -> bool:
    safe_name = validate_voice_name(name)
    voice_dir = settings.voices_dir / safe_name
    if not voice_dir.exists():
        return False
    shutil.rmtree(voice_dir)
    return True
