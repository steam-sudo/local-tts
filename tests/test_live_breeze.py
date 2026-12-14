import asyncio
import struct

import pytest

from app.engine import TTSEngine
from app.models import SynthesisRequest, is_model_cached_locally

pytestmark = pytest.mark.live


def test_live_breeze_8bit_design_stream_and_hotswitch(tmp_path, monkeypatch):
    if not is_model_cached_locally("mlx-community/Breeze-TTS-2-mlx-8bit"):
        pytest.skip("Breeze-TTS-2-mlx-8bit not downloaded in local Hugging Face cache")

    import app.config as config_mod

    monkeypatch.setattr(config_mod.settings, "voices_dir", tmp_path / "voices")
    (tmp_path / "voices").mkdir(parents=True, exist_ok=True)

    eng = TTSEngine(initial_model_id="breeze-tts-2-8bit")
    try:
        # 1. Voice Design (multi-chunk verifying anchor lock)
        req_design = SynthesisRequest(
            text="[笑] 欢迎来到本地语音合成测试。\n\n这段话用于验证多段生成时的音色锁定效果。",
            instruct="一位温柔自信的年轻女性，声音清晰，语气亲切自然。",
            response_format="wav",
            seed=42,
            loudnorm=False,
        )
        wav_bytes, mime, meta = asyncio.run(eng.synthesize(req_design))
        assert mime == "audio/wav"
        assert wav_bytes[:4] == b"RIFF"
        assert meta["sample_rate"] == 24000
        assert meta["audio_seconds"] > 1.0
        assert meta["chunks"] == 2

        # Save generated audio as a temporary reference voice to test Voice Clone & Direction
        vdir = tmp_path / "voices" / "live_clone"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "ref.wav").write_bytes(wav_bytes)
        (vdir / "ref.txt").write_text(
            "欢迎来到本地语音合成测试。这段话用于验证多段生成时的音色锁定效果。",
            encoding="utf-8",
        )

        # 2. Voice Clone (no CFG)
        req_clone = SynthesisRequest(
            text="这是一句声音克隆测试。",
            voice_name="live_clone",
            response_format="wav",
            seed=7,
            loudnorm=False,
        )
        clone_bytes, _, clone_meta = asyncio.run(eng.synthesize(req_clone))
        assert clone_bytes[:4] == b"RIFF"
        assert clone_meta["mode"] == "voice_clone"
        assert clone_meta["audio_seconds"] > 0.5

        # 3. Voice Direction (clone + instruct)
        req_dir = SynthesisRequest(
            text="[叹气] 这件事我们得放慢节奏慢慢聊。",
            voice_name="live_clone",
            instruct="放慢语速，语气克制认真。",
            response_format="wav",
            seed=9,
            loudnorm=False,
        )
        dir_bytes, _, dir_meta = asyncio.run(eng.synthesize(req_dir))
        assert dir_bytes[:4] == b"RIFF"
        assert dir_meta["mode"] == "voice_direction"
        assert dir_meta["audio_seconds"] > 0.5

        # 4. Native Streaming WAV
        req_stream = SynthesisRequest(
            text="Hello from Breeze TTS 2 streaming mode.",
            instruct="A bright, friendly young woman with a clear voice.",
            response_format="wav",
            stream=True,
            streaming_interval=1.0,
            seed=11,
        )

        async def _collect_stream() -> bytes:
            ctx = await eng.prepare_stream(req_stream)
            parts = []
            async for piece in eng.synthesize_stream(req_stream, ctx):
                parts.append(piece)
            return b"".join(parts)

        stream_bytes = asyncio.run(_collect_stream())
        assert stream_bytes[:4] == b"RIFF"
        assert struct.unpack_from("<I", stream_bytes, 24)[0] == 24000
        assert len(stream_bytes) > 4400

        # 5. Hot-switch to Ming-3.0 (if cached) and back to Breeze-TTS-2
        if is_model_cached_locally("mlx-community/Ming-3.0-tts-0.5B-bf16"):
            ming_req = SynthesisRequest(
                model="ming3-tts",
                voice_name="灵语汐",
                text="切换到明模型测试。",
                response_format="wav",
                loudnorm=False,
            )
            ming_bytes, _, ming_meta = asyncio.run(eng.synthesize(ming_req))
            assert ming_bytes[:4] == b"RIFF"
            assert ming_meta["sample_rate"] == 44100

            back_info = asyncio.run(eng.switch_model("breeze-tts-2-8bit"))
            assert back_info["alias"] == "breeze-tts-2-8bit"
            assert back_info["sample_rate"] == 24000
    finally:
        asyncio.run(eng.unload())
