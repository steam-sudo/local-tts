import asyncio
import gc
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

import numpy as np

from app.audio_post import (
    apply_fade_in,
    build_streaming_wav_header,
    concat_segments,
    encode_audio,
    float32_to_pcm16_bytes,
    silence_pcm16_bytes,
)
from app.config import settings
from app.models import (
    BaseTTSAdapter,
    ModelSpec,
    ResolvedVoice,
    SynthesisRequest,
    get_adapter,
    infer_family_from_identifier,
    resolve_model_spec,
)
from app.text_splitter import TextChunk, split_script
from app.voices import VoiceProfile

logger = logging.getLogger("local_tts.engine")

ANCHOR_MIN_SECONDS = 0.5
ANCHOR_MAX_SECONDS = 15.0


def _load_mlx_model(repo_id: str) -> Any:
    from mlx_audio.tts.utils import load_model

    return load_model(repo_id)


def _load_ref_audio_array(path: str, sample_rate: int) -> Any:
    from mlx_audio.utils import load_audio

    return load_audio(path, sample_rate=sample_rate)


def _clear_mlx_memory() -> None:
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
        mx.reset_peak_memory()
    except Exception:
        pass


def _to_mlx_or_numpy(arr: np.ndarray) -> Any:
    try:
        import mlx.core as mx

        return mx.array(arr)
    except Exception:
        return arr


async def _await_worker_shielded(worker: asyncio.Task[Any]) -> None:
    """Wait for the GPU producer thread even inside a cancelled AnyIO/asyncio scope."""
    cancelled = False
    try:
        import anyio

        with anyio.CancelScope(shield=True):
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    cancelled = True
    except ImportError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancelled = True
    if cancelled:
        raise asyncio.CancelledError


def _maybe_capture_anchor(
    pieces: list[np.ndarray], chunk_text: str, sample_rate: int
) -> tuple[Any, str] | None:
    if not pieces or sample_rate <= 0:
        return None
    combined = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    duration = len(combined) / float(sample_rate)
    if ANCHOR_MIN_SECONDS <= duration <= ANCHOR_MAX_SECONDS:
        logger.info(
            "Captured Voice Design anchor from chunk 1 (%.2fs, %d chars)",
            duration,
            len(chunk_text),
        )
        return (_to_mlx_or_numpy(combined), chunk_text)
    logger.warning(
        "Skipping Voice Design anchor: chunk 1 duration %.2fs outside [%.1fs, %.1fs]",
        duration,
        ANCHOR_MIN_SECONDS,
        ANCHOR_MAX_SECONDS,
    )
    return None


@dataclass
class StreamContext:
    spec: ModelSpec
    adapter: BaseTTSAdapter
    resolved: ResolvedVoice
    sample_rate: int
    chunks: list[TextChunk]
    streaming_mode: str


class TTSEngine:
    def __init__(self, initial_model_id: str | None = None) -> None:
        self._active_spec: ModelSpec = resolve_model_spec(
            initial_model_id if initial_model_id is not None else settings.model_id
        )
        self._adapter: BaseTTSAdapter = get_adapter(self._active_spec.family)
        self._model: Any = None
        self._sample_rate: int = self._adapter.capabilities().sample_rate
        self._lock = asyncio.Lock()
        self._busy: bool = False
        self._switching: bool = False
        self._last_load_seconds: float | None = None
        self._ref_audio_cache: dict[tuple[str, float, int], Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_busy(self) -> bool:
        return self._busy

    @property
    def is_switching(self) -> bool:
        return self._switching

    @property
    def active_spec(self) -> ModelSpec:
        return self._active_spec

    @property
    def active_adapter(self) -> BaseTTSAdapter:
        return self._adapter

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def active_model_info(self) -> dict[str, Any]:
        caps = self._adapter.capabilities(self._model)
        return {
            "alias": self._active_spec.alias,
            "aliases": list(self._active_spec.aliases),
            "repo_id": self._active_spec.repo_id,
            "family": self._active_spec.family,
            "display_name": self._active_spec.display_name,
            "quantization": self._active_spec.quantization,
            "size_hint": self._active_spec.size_hint,
            "license": self._active_spec.license,
            "sample_rate": self._sample_rate,
            "loaded": self.is_loaded,
            "last_load_seconds": self._last_load_seconds,
            "capabilities": caps.to_dict(),
        }

    def invalidate_ref_audio(self, voice_name: str | None = None) -> None:
        if voice_name is None:
            self._ref_audio_cache.clear()
            return
        self._ref_audio_cache = {
            k: v
            for k, v in self._ref_audio_cache.items()
            if not k[0].endswith(f"/{voice_name}/ref.wav")
        }

    def _unload_sync(self) -> None:
        if self._model is not None:
            logger.info("Unloading MLX TTS model: %s", self._active_spec.repo_id)
            self._model = None
        self._ref_audio_cache.clear()
        _clear_mlx_memory()

    def _load_spec_sync(self, target_spec: ModelSpec) -> float:
        if self._model is not None and self._active_spec.repo_id == target_spec.repo_id:
            return 0.0

        prev_spec = self._active_spec
        prev_adapter = self._adapter
        prev_sr = self._sample_rate

        if self._model is not None:
            self._unload_sync()

        self._switching = True
        t0 = time.perf_counter()
        try:
            logger.info(
                "Loading MLX TTS model: %s (alias=%s, family=%s)",
                target_spec.repo_id,
                target_spec.alias,
                target_spec.family,
            )
            model = _load_mlx_model(target_spec.repo_id)
            verified_family = infer_family_from_identifier(
                target_spec.repo_id, loaded_model=model
            )
            if verified_family != target_spec.family:
                target_spec = ModelSpec(
                    alias=target_spec.alias,
                    aliases=target_spec.aliases,
                    repo_id=target_spec.repo_id,
                    family=verified_family,
                    display_name=target_spec.display_name,
                    quantization=target_spec.quantization,
                    size_hint=target_spec.size_hint,
                    license=target_spec.license,
                    is_custom=target_spec.is_custom,
                )
            adapter = get_adapter(target_spec.family)
            sr = int(
                getattr(model, "sample_rate", adapter.capabilities(model).sample_rate)
            )
            elapsed = time.perf_counter() - t0
            self._model = model
            self._active_spec = target_spec
            self._adapter = adapter
            self._sample_rate = sr
            self._last_load_seconds = round(elapsed, 2)
            logger.info(
                "Loaded %s in %.2fs (sample_rate=%d)",
                target_spec.repo_id,
                elapsed,
                sr,
            )
            return elapsed
        except Exception:
            self._active_spec = prev_spec
            self._adapter = prev_adapter
            self._sample_rate = prev_sr
            self._model = None
            _clear_mlx_memory()
            raise
        finally:
            self._switching = False

    def load(self) -> None:
        self._load_spec_sync(self._active_spec)

    async def ensure_loaded(self, target_spec: ModelSpec | None = None) -> float:
        spec = target_spec or self._active_spec
        if self._model is not None and self._active_spec.repo_id == spec.repo_id:
            return 0.0
        async with self._lock:
            return await asyncio.to_thread(self._load_spec_sync, spec)

    async def switch_model(self, model_ref: str) -> dict[str, Any]:
        target_spec = resolve_model_spec(model_ref, active_spec=self._active_spec)
        load_seconds = await self.ensure_loaded(target_spec)
        return {**self.active_model_info(), "load_seconds": round(load_seconds, 2)}

    async def unload(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._unload_sync)

    def _load_ref_audio_cached(self, voice: VoiceProfile, sample_rate: int) -> Any:
        path = str(voice.ref_audio)
        mtime = voice.ref_audio.stat().st_mtime
        key = (path, mtime, sample_rate)
        cached = self._ref_audio_cache.get(key)
        if cached is not None:
            return cached
        arr = _load_ref_audio_array(path, sample_rate)
        self._ref_audio_cache = {
            k: v
            for k, v in self._ref_audio_cache.items()
            if not (k[0] == path and k[2] == sample_rate)
        }
        self._ref_audio_cache[key] = arr
        return arr

    def _split_for_request(
        self,
        req: SynthesisRequest,
        adapter: BaseTTSAdapter,
        resolved: ResolvedVoice,
    ) -> list[TextChunk]:
        max_chars = (
            req.max_chars_per_chunk
            or settings.max_chars_per_chunk
            or adapter.default_max_chars()
        )
        first_max = adapter.first_chunk_max_chars(req, resolved)
        chunks = split_script(
            req.text, max_chars=max_chars, first_chunk_max_chars=first_max
        )
        if not chunks:
            raise ValueError("输入文本为空")
        return chunks

    def _synthesize_sync(
        self,
        req: SynthesisRequest,
        target_spec: ModelSpec,
    ) -> tuple[bytes, str, dict[str, Any]]:
        self._load_spec_sync(target_spec)
        adapter = self._adapter
        resolved = adapter.resolve_voice(req, self._model)
        chunks = self._split_for_request(req, adapter, resolved)

        sentence_pause_ms = (
            settings.sentence_pause_ms
            if req.sentence_pause_ms is None
            else req.sentence_pause_ms
        )
        paragraph_pause_ms = (
            settings.paragraph_pause_ms
            if req.paragraph_pause_ms is None
            else req.paragraph_pause_ms
        )
        loudnorm = settings.loudnorm if req.loudnorm is None else req.loudnorm

        sr = self._sample_rate
        ref_audio_arr = (
            self._load_ref_audio_cached(resolved.voice_profile, sr)
            if resolved.voice_profile is not None
            else None
        )

        t0 = time.perf_counter()
        segments: list[tuple[np.ndarray, bool]] = []
        anchor: tuple[Any, str] | None = None

        for idx, chunk in enumerate(chunks):
            gen_kwargs = adapter.build_generate_kwargs(
                chunk.text,
                req,
                resolved,
                chunk_idx=idx,
                ref_audio_arr=ref_audio_arr,
                anchor=anchor,
                stream=False,
            )
            chunk_pieces: list[np.ndarray] = []
            for result in self._model.generate(**gen_kwargs):
                if getattr(result, "sample_rate", None):
                    sr = int(result.sample_rate)
                arr = np.asarray(result.audio, dtype=np.float32).reshape(-1)
                if arr.size > 0:
                    chunk_pieces.append(arr)

            if chunk_pieces:
                combined = (
                    np.concatenate(chunk_pieces)
                    if len(chunk_pieces) > 1
                    else chunk_pieces[0]
                )
                segments.append((combined, chunk.is_paragraph_end))
                if adapter.should_capture_anchor(idx, len(chunks), resolved):
                    anchor = _maybe_capture_anchor(chunk_pieces, chunk.text, sr)
            logger.info(
                "[%s:%s] Chunk %d/%d done (%d chars)",
                self._active_spec.alias,
                resolved.mode,
                idx + 1,
                len(chunks),
                len(chunk.text),
            )

        full_audio = concat_segments(
            segments,
            sample_rate=sr,
            sentence_pause_ms=sentence_pause_ms,
            paragraph_pause_ms=paragraph_pause_ms,
        )
        audio_bytes, mime = encode_audio(
            full_audio,
            sample_rate=sr,
            fmt=req.response_format,
            speed=req.speed,
            loudnorm=loudnorm,
        )
        elapsed = time.perf_counter() - t0
        audio_sec = len(full_audio) / float(sr) if sr > 0 else 0.0
        rtf = elapsed / audio_sec if audio_sec > 0 else 0.0
        meta = {
            "chunks": len(chunks),
            "audio_seconds": round(audio_sec, 2),
            "elapsed_seconds": round(elapsed, 2),
            "rtf": round(rtf, 3),
            "sample_rate": sr,
            "model_alias": self._active_spec.alias,
            "model_id": self._active_spec.repo_id,
            "mode": resolved.mode,
            "voice_label": resolved.label,
        }
        logger.info(
            "[%s] Synthesized %.2fs audio in %.2fs (RTF=%.3f)",
            self._active_spec.alias,
            audio_sec,
            elapsed,
            rtf,
        )
        return audio_bytes, mime, meta

    async def synthesize(
        self, req: SynthesisRequest
    ) -> tuple[bytes, str, dict[str, Any]]:
        target_spec = resolve_model_spec(req.model, active_spec=self._active_spec)
        target_adapter = get_adapter(target_spec.family)
        preview_model = (
            self._model if self._active_spec.repo_id == target_spec.repo_id else None
        )
        resolved = target_adapter.resolve_voice(req, preview_model)
        self._split_for_request(req, target_adapter, resolved)

        async with self._lock:
            self._busy = True
            try:
                return await asyncio.to_thread(self._synthesize_sync, req, target_spec)
            finally:
                self._busy = False

    async def prepare_stream(self, req: SynthesisRequest) -> StreamContext:
        fmt = req.response_format.lower().strip()
        if fmt not in {"wav", "pcm"}:
            raise ValueError(
                f"流式输出仅支持 wav 或 pcm 格式，不支持 '{req.response_format}'"
            )
        target_spec = resolve_model_spec(req.model, active_spec=self._active_spec)
        target_adapter = get_adapter(target_spec.family)
        preview_model = (
            self._model if self._active_spec.repo_id == target_spec.repo_id else None
        )
        resolved = target_adapter.resolve_voice(req, preview_model)
        self._split_for_request(req, target_adapter, resolved)

        await self.ensure_loaded(target_spec)

        adapter = self._adapter
        resolved = adapter.resolve_voice(req, self._model)
        chunks = self._split_for_request(req, adapter, resolved)
        caps = adapter.capabilities(self._model)
        return StreamContext(
            spec=self._active_spec,
            adapter=adapter,
            resolved=resolved,
            sample_rate=self._sample_rate,
            chunks=chunks,
            streaming_mode=caps.streaming_mode,
        )

    def _stream_producer_sync(
        self,
        req: SynthesisRequest,
        ctx: StreamContext,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[tuple[str, Any]],
        slots: threading.Semaphore,
        cancel_event: threading.Event,
    ) -> None:
        def emit_chunk(data: bytes) -> bool:
            if not data:
                return True
            while not cancel_event.is_set():
                if slots.acquire(timeout=0.05):
                    if cancel_event.is_set():
                        slots.release()
                        return False
                    loop.call_soon_threadsafe(queue.put_nowait, ("chunk", data))
                    return True
            return False

        try:
            if self._model is None or self._active_spec.repo_id != ctx.spec.repo_id:
                self._load_spec_sync(ctx.spec)

            adapter = self._adapter
            sr = self._sample_rate
            fmt = req.response_format.lower().strip()
            sentence_pause_ms = (
                settings.sentence_pause_ms
                if req.sentence_pause_ms is None
                else req.sentence_pause_ms
            )
            paragraph_pause_ms = (
                settings.paragraph_pause_ms
                if req.paragraph_pause_ms is None
                else req.paragraph_pause_ms
            )
            if req.streaming_interval is None:
                req = SynthesisRequest(
                    **{**req.__dict__, "streaming_interval": settings.streaming_interval}
                )

            if fmt == "wav":
                if not emit_chunk(build_streaming_wav_header(sr)):
                    return

            ref_audio_arr = (
                self._load_ref_audio_cached(ctx.resolved.voice_profile, sr)
                if ctx.resolved.voice_profile is not None
                else None
            )

            anchor: tuple[Any, str] | None = None
            t0 = time.perf_counter()
            ttfa_logged = False

            for idx, chunk in enumerate(ctx.chunks):
                if cancel_event.is_set():
                    break

                gen_kwargs = adapter.build_generate_kwargs(
                    chunk.text,
                    req,
                    ctx.resolved,
                    chunk_idx=idx,
                    ref_audio_arr=ref_audio_arr,
                    anchor=anchor,
                    stream=True,
                )
                capture_anchor = adapter.should_capture_anchor(
                    idx, len(ctx.chunks), ctx.resolved
                )
                anchor_pieces: list[np.ndarray] = []
                is_first_subchunk = True
                gen = self._model.generate(**gen_kwargs)
                aborted = False
                try:
                    for result in gen:
                        if cancel_event.is_set():
                            aborted = True
                            break
                        arr = np.asarray(result.audio, dtype=np.float32).reshape(-1)
                        if arr.size == 0:
                            continue
                        if capture_anchor:
                            anchor_pieces.append(arr)
                        out_arr = apply_fade_in(arr, sr) if is_first_subchunk else arr
                        is_first_subchunk = False
                        if not ttfa_logged:
                            logger.info(
                                "[%s] Stream TTFA: %.3fs",
                                self._active_spec.alias,
                                time.perf_counter() - t0,
                            )
                            ttfa_logged = True
                        if not emit_chunk(float32_to_pcm16_bytes(out_arr)):
                            aborted = True
                            break
                finally:
                    if hasattr(gen, "close"):
                        try:
                            gen.close()
                        except Exception:
                            pass
                    if aborted or cancel_event.is_set():
                        adapter.on_stream_abort(self._model)

                if aborted or cancel_event.is_set():
                    break

                if capture_anchor and anchor_pieces:
                    anchor = _maybe_capture_anchor(anchor_pieces, chunk.text, sr)

                if idx < len(ctx.chunks) - 1:
                    pause_ms = (
                        paragraph_pause_ms
                        if chunk.is_paragraph_end
                        else sentence_pause_ms
                    )
                    if not emit_chunk(silence_pcm16_bytes(sr, pause_ms)):
                        break
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    async def synthesize_stream(
        self, req: SynthesisRequest, ctx: StreamContext
    ) -> AsyncIterator[bytes]:
        # Acquire engine lock inside the generator so it remains held for the full stream lifetime.
        async with self._lock:
            self._busy = True
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            slots = threading.Semaphore(8)
            cancel_event = threading.Event()
            worker = asyncio.create_task(
                asyncio.to_thread(
                    self._stream_producer_sync,
                    req,
                    ctx,
                    loop,
                    queue,
                    slots,
                    cancel_event,
                )
            )
            try:
                while True:
                    kind, payload = await queue.get()
                    if kind == "chunk":
                        slots.release()
                        yield payload
                    elif kind == "error":
                        raise payload
                    elif kind == "done":
                        break
            finally:
                cancel_event.set()
                for _ in range(16):
                    slots.release()
                try:
                    await _await_worker_shielded(worker)
                finally:
                    self._busy = False


engine = TTSEngine()
