import asyncio
import struct

import pytest

import app.engine as engine_mod
from app.engine import TTSEngine
from app.models import SynthesisRequest
from tests.conftest import FakeTTSModel


def test_hot_switch_unloads_previous_model_and_clears_cache(fake_mlx_loader, sample_voice):
    eng = TTSEngine(initial_model_id="breeze-tts-2-8bit")
    asyncio.run(eng.ensure_loaded())
    assert eng.is_loaded is True
    assert eng.active_spec.alias == "breeze-tts-2-8bit"
    assert eng.sample_rate == 24000

    # Calling synthesize once warms ref_audio cache
    req_clone = SynthesisRequest(
        text="测试参考音频缓存。", voice_name=sample_voice, loudnorm=False
    )
    asyncio.run(eng.synthesize(req_clone))
    assert len(fake_mlx_loader["ref_audio_loads"]) == 1

    # Second call hits ref_audio cache
    asyncio.run(eng.synthesize(req_clone))
    assert len(fake_mlx_loader["ref_audio_loads"]) == 1

    # Switch to Ming-3.0 -> unloads Breeze, clears MLX cache & ref_audio cache
    info = asyncio.run(eng.switch_model("ming3-tts"))
    assert info["alias"] == "ming3-tts"
    assert info["sample_rate"] == 44100
    assert len(fake_mlx_loader["clear_calls"]) >= 1
    assert eng._ref_audio_cache == {}

    # Switching to already-loaded model is a no-op
    before_loads = len(fake_mlx_loader["load_history"])
    info2 = asyncio.run(eng.switch_model("ming3-tts"))
    assert info2["load_seconds"] == 0.0
    assert len(fake_mlx_loader["load_history"]) == before_loads


def test_switch_failure_recovers_cleanly(monkeypatch, fake_mlx_loader):
    eng = TTSEngine(initial_model_id="breeze-tts-2-8bit")
    asyncio.run(eng.ensure_loaded())
    assert eng.is_loaded is True

    def _boom(_repo_id: str):
        raise RuntimeError("simulated OOM")

    monkeypatch.setattr(engine_mod, "_load_mlx_model", _boom)
    with pytest.raises(RuntimeError, match="simulated OOM"):
        asyncio.run(eng.switch_model("ming3-tts"))

    assert eng.active_spec.alias == "breeze-tts-2-8bit"
    assert eng.is_loaded is False
    assert eng.is_switching is False


def test_breeze_voice_design_anchors_subsequent_chunks(fake_mlx_loader, temp_voices_dir):
    eng = TTSEngine(initial_model_id="breeze-tts-2-8bit")
    long_text = (
        "第一段开场白简短自然，用来锁定音色。"
        "\n\n"
        "第二段继续讲述具体的科学原理，看看是否自动复用第一段音频作为音色锚点。"
    )
    req = SynthesisRequest(text=long_text, instruct="温柔知性女声", loudnorm=False)
    audio_bytes, mime, meta = asyncio.run(eng.synthesize(req))

    assert mime == "audio/wav"
    assert len(audio_bytes) > 44
    assert meta["chunks"] == 2
    assert meta["mode"] == "voice_design"

    breeze_model = fake_mlx_loader["models"]["mlx-community/Breeze-TTS-2-mlx-8bit"]
    assert len(breeze_model.calls) == 2
    # Chunk 0 uses instruct + cfg_scale=4.0, no ref_audio
    assert breeze_model.calls[0]["instruct"] == "温柔知性女声"
    assert breeze_model.calls[0]["cfg_scale"] == 4.0
    assert "ref_audio" not in breeze_model.calls[0]
    # Chunk 1 anchors to Chunk 0 audio + text and skips CFG
    assert "ref_audio" in breeze_model.calls[1]
    assert breeze_model.calls[1]["ref_text"] == "第一段开场白简短自然，用来锁定音色。"
    assert "instruct" not in breeze_model.calls[1]
    assert breeze_model.calls[1]["cfg_scale"] is None


def test_breeze_anchor_skipped_when_chunk0_out_of_range(monkeypatch, temp_voices_dir):
    short_model = FakeTTSModel(model_type="breeze", sample_rate=24000, chunk_seconds=0.1)
    monkeypatch.setattr(engine_mod, "_load_mlx_model", lambda _r: short_model)

    eng = TTSEngine(initial_model_id="breeze-tts-2-8bit")
    req = SynthesisRequest(text="短开头。\n\n第二段内容。", instruct="温柔女声", loudnorm=False)
    asyncio.run(eng.synthesize(req))

    assert len(short_model.calls) == 2
    assert "ref_audio" not in short_model.calls[1]
    assert short_model.calls[1]["instruct"] == "温柔女声"


def test_streaming_wav_emits_header_and_abort_releases_lock(fake_mlx_loader, temp_voices_dir):
    eng = TTSEngine(initial_model_id="breeze-tts-2-8bit")
    req = SynthesisRequest(
        text="第一句流式输出。\n\n第二句流式输出。",
        instruct="明亮清晰的年轻女声",
        response_format="wav",
        stream=True,
    )

    async def _run():
        ctx = await eng.prepare_stream(req)
        chunks = []
        async for piece in eng.synthesize_stream(req, ctx):
            chunks.append(piece)
        full = b"".join(chunks)
        assert full[:4] == b"RIFF"
        assert full[8:12] == b"WAVE"
        sr = struct.unpack_from("<I", full, 24)[0]
        assert sr == 24000
        assert len(full) > 44
        assert eng.is_busy is False

        # Mid-stream abort releases lock and calls reset_streaming_state
        ctx2 = await eng.prepare_stream(req)
        gen = eng.synthesize_stream(req, ctx2)
        first = await gen.__anext__()
        assert first[:4] == b"RIFF"
        second = await gen.__anext__()
        assert len(second) > 0
        await gen.aclose()
        assert eng.is_busy is False
        assert eng._lock.locked() is False

        breeze_model = fake_mlx_loader["models"]["mlx-community/Breeze-TTS-2-mlx-8bit"]
        assert breeze_model.audio_tokenizer.decoder.reset_calls >= 1

    asyncio.run(_run())


def test_streaming_cancel_inside_anyio_scope_resets_busy_and_waits(
    monkeypatch, temp_voices_dir
):
    import threading
    import time

    import anyio
    import numpy as np

    from tests.conftest import FakeResult, FakeTokenizer

    worker_finished = threading.Event()

    class _SlowStreamingModel:
        model_type = "breeze"
        sample_rate = 24000

        def __init__(self) -> None:
            self.audio_tokenizer = FakeTokenizer()

        def generate(self, **kwargs):
            chunk = np.zeros(2400, dtype=np.float32)
            try:
                for _ in range(5):
                    yield FakeResult(audio=chunk, sample_rate=24000)
                    time.sleep(0.08)
            finally:
                worker_finished.set()

    slow_model = _SlowStreamingModel()
    monkeypatch.setattr(engine_mod, "_load_mlx_model", lambda _r: slow_model)

    eng = TTSEngine(initial_model_id="breeze-tts-2-8bit")
    req = SynthesisRequest(
        text="模拟客户端断连时的 AnyIO 取消作用域。",
        instruct="温柔女声",
        response_format="pcm",
        stream=True,
    )

    async def _run():
        ctx = await eng.prepare_stream(req)
        gen = eng.synthesize_stream(req, ctx)
        with anyio.CancelScope() as scope:
            first = await gen.__anext__()
            assert len(first) > 0
            scope.cancel()
            try:
                await gen.__anext__()
            finally:
                await gen.aclose()

        assert worker_finished.is_set()
        assert eng.is_busy is False
        assert eng._lock.locked() is False
        assert slow_model.audio_tokenizer.decoder.reset_calls >= 1

    anyio.run(_run)
