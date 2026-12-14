from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

import app.config as config_mod
import app.engine as engine_mod


@dataclass
class FakeResult:
    audio: np.ndarray
    sample_rate: int


class FakeDecoder:
    def __init__(self) -> None:
        self.reset_calls = 0

    def reset_streaming_state(self) -> None:
        self.reset_calls += 1


class FakeTokenizer:
    def __init__(self) -> None:
        self.decoder = FakeDecoder()


class FakeTTSModel:
    def __init__(
        self,
        model_type: str = "breeze",
        sample_rate: int = 24000,
        chunk_seconds: float = 2.0,
        subchunks_per_call: int = 3,
    ) -> None:
        self.model_type = model_type
        self.sample_rate = sample_rate
        self.chunk_seconds = chunk_seconds
        self.subchunks_per_call = subchunks_per_call
        self.calls: list[dict[str, Any]] = []
        self.audio_tokenizer = FakeTokenizer()
        self.speech_tokenizer = FakeTokenizer()

    def generate(self, **kwargs: Any):
        self.calls.append(dict(kwargs))
        total_samples = int(self.sample_rate * self.chunk_seconds)
        t = np.linspace(0.0, self.chunk_seconds, total_samples, dtype=np.float32)
        wave = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        if kwargs.get("stream"):
            parts = np.array_split(wave, self.subchunks_per_call)
            for part in parts:
                yield FakeResult(audio=part, sample_rate=self.sample_rate)
        else:
            yield FakeResult(audio=wave, sample_rate=self.sample_rate)


@pytest.fixture
def temp_voices_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config_mod.settings, "voices_dir", voices_dir)
    monkeypatch.setattr(config_mod.settings, "default_voice", "")
    return voices_dir


@pytest.fixture
def sample_voice(temp_voices_dir: Path) -> str:
    name = "demo_voice"
    vdir = temp_voices_dir / name
    vdir.mkdir(parents=True, exist_ok=True)
    sr = 24000
    t = np.linspace(0.0, 2.0, sr * 2, dtype=np.float32)
    wave = (0.15 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    sf.write(str(vdir / "ref.wav"), wave, sr, format="WAV", subtype="PCM_16")
    (vdir / "ref.txt").write_text("这是一段用于测试声音克隆的参考文本。", encoding="utf-8")
    return name


@pytest.fixture
def fake_mlx_loader(monkeypatch: pytest.MonkeyPatch):
    loaded_models: dict[str, FakeTTSModel] = {}
    load_history: list[str] = []
    clear_calls: list[int] = []
    ref_audio_loads: list[tuple[str, int]] = []

    def _fake_load_model(repo_id: str) -> FakeTTSModel:
        load_history.append(repo_id)
        lower = repo_id.lower()
        if "ming" in lower:
            model = FakeTTSModel(model_type="bailingmm", sample_rate=44100)
        elif "qwen" in lower:
            model = FakeTTSModel(model_type="qwen3_tts", sample_rate=24000)
        else:
            model = FakeTTSModel(model_type="breeze", sample_rate=24000)
        loaded_models[repo_id] = model
        return model

    def _fake_load_audio(path: str, sample_rate: int) -> np.ndarray:
        ref_audio_loads.append((path, sample_rate))
        return np.zeros(sample_rate, dtype=np.float32)

    def _fake_clear() -> None:
        clear_calls.append(1)

    monkeypatch.setattr(engine_mod, "_load_mlx_model", _fake_load_model)
    monkeypatch.setattr(engine_mod, "_load_ref_audio_array", _fake_load_audio)
    monkeypatch.setattr(engine_mod, "_clear_mlx_memory", _fake_clear)

    return {
        "models": loaded_models,
        "load_history": load_history,
        "clear_calls": clear_calls,
        "ref_audio_loads": ref_audio_loads,
    }
