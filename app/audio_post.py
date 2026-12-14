import io
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def apply_fade(audio: np.ndarray, sample_rate: int, fade_ms: float = 5.0) -> np.ndarray:
    fade_samples = int(sample_rate * fade_ms / 1000.0)
    if fade_samples <= 1 or len(audio) < fade_samples * 2:
        return audio
    out = audio.copy()
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=out.dtype)
    out[:fade_samples] *= ramp
    out[-fade_samples:] *= ramp[::-1]
    return out


def apply_fade_in(audio: np.ndarray, sample_rate: int, fade_ms: float = 5.0) -> np.ndarray:
    fade_samples = int(sample_rate * fade_ms / 1000.0)
    if fade_samples <= 1 or len(audio) < fade_samples:
        return audio
    out = audio.copy()
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=out.dtype)
    out[:fade_samples] *= ramp
    return out


def build_streaming_wav_header(
    sample_rate: int, channels: int = 1, bits_per_sample: int = 16
) -> bytes:
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    unknown_size = 0xFFFFFFFF
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        unknown_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        unknown_size,
    )


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def silence_pcm16_bytes(sample_rate: int, duration_ms: int) -> bytes:
    samples = int(sample_rate * max(duration_ms, 0) / 1000.0)
    return b"\x00\x00" * samples if samples > 0 else b""


def concat_segments(
    segments: list[tuple[np.ndarray, bool]],
    sample_rate: int,
    sentence_pause_ms: int = 250,
    paragraph_pause_ms: int = 450,
) -> np.ndarray:
    if not segments:
        return np.zeros(0, dtype=np.float32)

    pieces: list[np.ndarray] = []
    sent_sil = np.zeros(int(sample_rate * max(sentence_pause_ms, 0) / 1000.0), dtype=np.float32)
    para_sil = np.zeros(int(sample_rate * max(paragraph_pause_ms, 0) / 1000.0), dtype=np.float32)

    for idx, (seg, is_para_end) in enumerate(segments):
        arr = np.asarray(seg, dtype=np.float32).reshape(-1)
        pieces.append(apply_fade(arr, sample_rate))
        if idx < len(segments) - 1:
            sil = para_sil if is_para_end else sent_sil
            if len(sil) > 0:
                pieces.append(sil)

    return np.concatenate(pieces)


def encode_audio(
    audio: np.ndarray,
    sample_rate: int,
    fmt: str = "wav",
    speed: float = 1.0,
    loudnorm: bool = True,
) -> tuple[bytes, str]:
    fmt = fmt.lower().strip()
    if fmt not in {"wav", "mp3", "flac", "opus", "pcm"}:
        fmt = "wav"

    needs_ffmpeg = fmt not in {"wav", "pcm"} or loudnorm or abs(speed - 1.0) > 1e-3
    if not needs_ffmpeg:
        if fmt == "pcm":
            return float32_to_pcm16_bytes(audio), f"audio/pcm;rate={sample_rate}"
        buf = io.BytesIO()
        sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue(), "audio/wav"

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.wav"
        out_path = Path(tmpdir) / f"out.{fmt}"
        sf.write(in_path, audio, sample_rate, format="WAV", subtype="PCM_16")

        filters: list[str] = []
        if abs(speed - 1.0) > 1e-3:
            clamped = max(0.5, min(2.0, speed))
            filters.append(f"atempo={clamped:.3f}")
        if loudnorm:
            filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")

        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(in_path)]
        if filters:
            cmd.extend(["-af", ",".join(filters)])
        cmd.extend(["-ar", str(sample_rate), "-ac", "1"])

        if fmt == "mp3":
            cmd.extend(["-c:a", "libmp3lame", "-b:a", "192k"])
            mime = "audio/mpeg"
        elif fmt == "flac":
            cmd.extend(["-c:a", "flac"])
            mime = "audio/flac"
        elif fmt == "opus":
            cmd.extend(["-c:a", "libopus", "-b:a", "96k"])
            mime = "audio/opus"
        elif fmt == "pcm":
            cmd.extend(["-f", "s16le", "-c:a", "pcm_s16le"])
            mime = f"audio/pcm;rate={sample_rate}"
        else:
            cmd.extend(["-c:a", "pcm_s16le"])
            mime = "audio/wav"

        cmd.append(str(out_path))
        subprocess.run(cmd, check=True)
        return out_path.read_bytes(), mime


def normalize_reference_audio(src_path: Path, dst_path: Path) -> float:
    """Convert any uploaded audio/video clip into 24kHz mono 16-bit PCM WAV."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "pcm_s16le",
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
        str(dst_path),
    ]
    subprocess.run(cmd, check=True)
    info = sf.info(str(dst_path))
    return float(info.duration)
