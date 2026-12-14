import io
import struct

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import app.config as config_mod
import app.main as main_mod
from app.engine import TTSEngine


@pytest.fixture
def client(monkeypatch, fake_mlx_loader, temp_voices_dir):
    monkeypatch.setattr(config_mod.settings, "preload_model", False)
    monkeypatch.setattr(config_mod.settings, "api_key", "")
    test_engine = TTSEngine(initial_model_id="breeze-tts-2-8bit")
    monkeypatch.setattr(main_mod, "engine", test_engine)
    with TestClient(main_mod.app) as c:
        yield c


def test_health_and_models_list(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["active_model"]["alias"] == "breeze-tts-2-8bit"
    assert body["active_model"]["family"] == "breeze"
    assert body["active_model"]["capabilities"]["supports_voice_direction"] is True

    m = client.get("/v1/models")
    assert m.status_code == 200
    mdata = m.json()
    assert mdata["object"] == "list"
    assert mdata["active_model"] == "breeze-tts-2-8bit"
    ids = [item["id"] for item in mdata["data"]]
    assert "breeze-tts-2-8bit" in ids
    assert "breeze-tts-2-bf16" in ids
    assert "breeze-tts-2-4bit" in ids
    assert "ming3-tts" in ids
    assert "qwen3-tts" in ids


def test_model_load_and_unload_endpoints(client):
    r = client.post("/v1/models/load", json={"model": "ming3-tts"})
    assert r.status_code == 200
    assert r.json()["model"]["alias"] == "ming3-tts"
    assert r.json()["model"]["sample_rate"] == 44100

    v = client.get("/v1/voices")
    assert v.status_code == 200
    assert len(v.json()["builtin_voices"]) == 10

    u = client.post("/v1/models/unload")
    assert u.status_code == 200
    assert client.get("/health").json()["model_loaded"] is False

    bad = client.post("/v1/models/load", json={"model": "does-not-exist"})
    assert bad.status_code == 400


def test_breeze_batch_and_streaming_speech(client):
    # Batch Voice Design
    r = client.post(
        "/v1/audio/speech",
        json={
            "input": "[笑] 你好，这是 Breeze-TTS-2 批量测试。",
            "instruct": "温柔清晰的年轻女声",
            "response_format": "wav",
            "loudnorm": False,
        },
    )
    assert r.status_code == 200
    assert r.headers["X-TTS-Model"] == "breeze-tts-2-8bit"
    assert r.headers["X-TTS-Mode"] == "voice_design"
    assert r.headers["X-TTS-Sample-Rate"] == "24000"
    assert r.content[:4] == b"RIFF"

    # Streaming PCM
    rs = client.post(
        "/v1/audio/speech",
        json={
            "input": "你好，这是流式测试。",
            "instruct": "温柔清晰的年轻女声",
            "response_format": "pcm",
            "stream": True,
        },
    )
    assert rs.status_code == 200
    assert rs.headers["X-TTS-Sample-Rate"] == "24000"
    assert rs.headers["X-TTS-Sample-Format"] == "s16le"
    assert len(rs.content) > 0
    assert len(rs.content) % 2 == 0

    # Streaming WAV
    rw = client.post(
        "/v1/audio/speech",
        json={
            "input": "你好，这是流式 WAV 测试。",
            "instruct": "温柔清晰的年轻女声",
            "response_format": "wav",
            "stream": True,
        },
    )
    assert rw.status_code == 200
    assert rw.content[:4] == b"RIFF"
    assert struct.unpack_from("<I", rw.content, 24)[0] == 24000

    # Streaming mp3 rejected with clean 400
    rb = client.post(
        "/v1/audio/speech",
        json={
            "input": "你好",
            "instruct": "温柔女声",
            "response_format": "mp3",
            "stream": True,
        },
    )
    assert rb.status_code == 400


def test_speech_on_demand_hot_switch_to_ming3(client):
    r = client.post(
        "/v1/audio/speech",
        json={
            "model": "ming3-tts",
            "voice": "灵语汐",
            "input": "你好，这是切换到 Ming-3.0 的测试。",
            "response_format": "wav",
            "loudnorm": False,
        },
    )
    assert r.status_code == 200
    assert r.headers["X-TTS-Model"] == "ming3-tts"
    assert r.headers["X-TTS-Sample-Rate"] == "44100"


def test_voice_upload_and_breeze_voice_direction(client):
    buf = io.BytesIO()
    sr = 24000
    wave = (0.1 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 1.5, int(sr * 1.5)))).astype(
        np.float32
    )
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)

    up = client.post(
        "/v1/voices",
        data={"name": "speaker_a", "ref_text": "这是一段参考音频的逐字稿。"},
        files={"audio": ("ref.wav", buf.read(), "audio/wav")},
    )
    assert up.status_code == 200
    assert up.json()["name"] == "speaker_a"

    r = client.post(
        "/v1/audio/speech",
        json={
            "voice": "speaker_a",
            "instruct": "语气沉稳认真，略微放慢语速。",
            "input": "[叹气] 让我们重新审视这个问题。",
            "response_format": "wav",
            "loudnorm": False,
        },
    )
    assert r.status_code == 200
    assert r.headers["X-TTS-Mode"] == "voice_direction"


def test_api_key_enforcement(monkeypatch, client):
    monkeypatch.setattr(config_mod.settings, "api_key", "secret123")
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 401
    assert (
        client.get("/v1/models", headers={"Authorization": "Bearer secret123"}).status_code
        == 200
    )


def _make_wav_bytes(duration_sec: float, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    n = int(sr * duration_sec)
    wave = (0.12 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0, duration_sec, n))).astype(
        np.float32
    )
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_voice_duration_warnings_and_audio_audition(monkeypatch, client):
    # Short clip (< 3s) returns warning
    short_up = client.post(
        "/v1/voices",
        data={"name": "short_v", "ref_text": "短音频测试。"},
        files={"audio": ("short.wav", _make_wav_bytes(1.5), "audio/wav")},
    )
    assert short_up.status_code == 200
    assert len(short_up.json()["warnings"]) == 1
    assert "推荐 6–10 秒" in short_up.json()["warnings"][0]

    # Optimal clip (6.5s) returns no warnings
    opt_up = client.post(
        "/v1/voices",
        data={"name": "opt_v", "ref_text": "这是一段时长落在黄金区间的参考音频测试文本。"},
        files={"audio": ("opt.wav", _make_wav_bytes(6.5), "audio/wav")},
    )
    assert opt_up.status_code == 200
    assert opt_up.json()["warnings"] == []

    # Long clip (> 15s) returns warning
    long_up = client.post(
        "/v1/voices",
        data={"name": "long_v", "ref_text": "这是一段超过十五秒的参考音频测试文本。"},
        files={"audio": ("long.wav", _make_wav_bytes(16.0), "audio/wav")},
    )
    assert long_up.status_code == 200
    assert len(long_up.json()["warnings"]) == 1
    assert "不超过 15 秒" in long_up.json()["warnings"][0]

    # Audition saved voice audio
    aud = client.get("/v1/voices/opt_v/audio")
    assert aud.status_code == 200
    assert aud.headers["content-type"] == "audio/wav"
    assert aud.headers["cache-control"] == "no-store"
    assert aud.content[:4] == b"RIFF"

    # Missing voice -> 404, invalid name -> 400
    assert client.get("/v1/voices/missing_voice/audio").status_code == 404
    assert client.get("/v1/voices/bad..name!/audio").status_code == 400

    # Auth enforcement on audio audition endpoint
    monkeypatch.setattr(config_mod.settings, "api_key", "secret123")
    assert client.get("/v1/voices/opt_v/audio").status_code == 401
    assert (
        client.get(
            "/v1/voices/opt_v/audio", headers={"Authorization": "Bearer secret123"}
        ).status_code
        == 200
    )
