import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.engine import engine
from app.models import (
    SynthesisRequest,
    get_adapter,
    is_model_cached_locally,
    list_catalog_specs,
    resolve_model_spec,
)
from app.voices import (
    delete_voice,
    evaluate_voice_warnings,
    get_voice,
    list_voices,
    save_voice,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("local_tts.api")

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

EXPOSED_TTS_HEADERS = [
    "X-TTS-Audio-Seconds",
    "X-TTS-Elapsed-Seconds",
    "X-TTS-RTF",
    "X-TTS-Chunks",
    "X-TTS-Model",
    "X-TTS-Mode",
    "X-TTS-Sample-Rate",
    "X-TTS-Channels",
    "X-TTS-Sample-Format",
    "X-TTS-Streaming-Mode",
    "Content-Disposition",
]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.preload_model:
        logger.info("Preloading model %s...", engine.active_spec.repo_id)
        try:
            await engine.ensure_loaded()
        except Exception:
            logger.exception("Preload failed; server stays up for lazy load or model switch")
    try:
        yield
    finally:
        await engine.unload()


app = FastAPI(title="Local TTS Proxy", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=EXPOSED_TTS_HEADERS,
)


def verify_api_key(authorization: str | None = Header(default=None)) -> None:
    if not settings.api_key:
        return
    expected = f"Bearer {settings.api_key}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")


class ModelLoadRequest(BaseModel):
    model: str = Field(..., min_length=1, max_length=256)


class SpeechRequest(BaseModel):
    model: str | None = Field(default=None)
    input: str = Field(..., min_length=1, max_length=20000)
    voice: str | None = Field(default=None)
    response_format: Literal["wav", "mp3", "flac", "opus", "pcm"] = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    lang_code: str = Field(default="Chinese")
    emotion: Literal["高兴", "悲伤", "愤怒", "恐惧", "厌恶", "惊讶", "中性"] | None = Field(
        default=None
    )
    ming_speed: Literal["慢速", "中速", "快速"] | None = Field(default=None)
    pitch: Literal["低", "中", "高"] | None = Field(default=None)
    volume: Literal["低", "中", "高"] | None = Field(default=None)
    dialect: Literal["cantonese", "chuanyu dialect"] | None = Field(default=None)
    style: str | None = Field(default=None, max_length=1000)
    instruct: str | None = Field(default=None, max_length=1000)
    speaker_tag: str | None = Field(default=None, max_length=32)
    cfg_scale: float | None = Field(default=None, ge=0.5, le=10.0)
    ddpm_steps: int | None = Field(default=None, ge=4, le=30)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    sigma: float | None = Field(default=None, ge=0.0, le=1.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    repetition_penalty: float | None = Field(default=None, gt=0.0, le=3.0)
    max_tokens: int | None = Field(default=None, ge=50, le=2048)
    seed: int | None = Field(default=None, ge=0, le=4294967295)
    max_chars_per_chunk: int | None = Field(default=None, ge=20, le=400)
    sentence_pause_ms: int | None = Field(default=None, ge=0, le=2000)
    paragraph_pause_ms: int | None = Field(default=None, ge=0, le=3000)
    loudnorm: bool | None = Field(default=None)
    stream: bool = Field(default=False)
    streaming_interval: float | None = Field(default=None, ge=0.5, le=5.0)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/health")
async def health() -> dict:
    active = engine.active_model_info()
    return {
        "status": "ok",
        "model_id": active["repo_id"],
        "model_loaded": engine.is_loaded,
        "busy": engine.is_busy,
        "switching": engine.is_switching,
        "voices": [v.name for v in list_voices()],
        "auth_required": bool(settings.api_key),
        "active_model": active,
    }


@app.get("/v1/models", dependencies=[Depends(verify_api_key)])
async def list_models() -> dict:
    active_spec = engine.active_spec
    items = []
    for spec in list_catalog_specs(active_spec):
        is_active = spec.repo_id == active_spec.repo_id
        adapter = get_adapter(spec.family)
        caps = adapter.capabilities(engine._model if is_active else None)
        items.append(
            {
                "id": spec.alias,
                "aliases": list(spec.aliases),
                "object": "model",
                "owned_by": "local",
                "backend_model": spec.repo_id,
                "family": spec.family,
                "display_name": spec.display_name,
                "quantization": spec.quantization,
                "size_hint": spec.size_hint,
                "license": spec.license,
                "active": is_active,
                "loaded": is_active and engine.is_loaded,
                "cached": is_model_cached_locally(spec.repo_id),
                "capabilities": caps.to_dict(),
            }
        )
    return {
        "object": "list",
        "active_model": active_spec.alias,
        "data": items,
    }


@app.post("/v1/models/load", dependencies=[Depends(verify_api_key)])
async def load_model_endpoint(req: ModelLoadRequest) -> dict:
    try:
        info = await engine.switch_model(req.model)
        return {"status": "loaded", "model": info}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to load model %s", req.model)
        raise HTTPException(status_code=500, detail=f"加载模型失败: {exc}") from exc


@app.post("/v1/models/unload", dependencies=[Depends(verify_api_key)])
async def unload_model_endpoint() -> dict:
    await engine.unload()
    return {"status": "unloaded", "active_model": engine.active_spec.alias}


@app.get("/v1/voices", dependencies=[Depends(verify_api_key)])
async def api_list_voices(model: str | None = Query(default=None)) -> dict:
    try:
        spec = resolve_model_spec(model, active_spec=engine.active_spec)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    adapter = get_adapter(spec.family)
    caps = adapter.capabilities(
        engine._model if spec.repo_id == engine.active_spec.repo_id else None
    )
    voices = list_voices()
    return {
        "model": spec.alias,
        "voices": [
            {
                "name": v.name,
                "ref_text": v.ref_text,
                "duration_sec": v.duration_sec,
            }
            for v in voices
        ],
        "builtin_voices": [
            {"name": b.name, "desc": b.desc} for b in caps.builtin_voices
        ],
    }


@app.post("/v1/voices", dependencies=[Depends(verify_api_key)])
async def api_create_voice(
    name: str = Form(...),
    ref_text: str = Form(...),
    audio: UploadFile = File(...),
) -> dict:
    try:
        raw = await audio.read()
        if not raw:
            raise ValueError("上传的音频文件为空")
        profile = await asyncio.to_thread(
            save_voice, name, raw, audio.filename or "ref.wav", ref_text
        )
        engine.invalidate_ref_audio(profile.name)
        return {
            "name": profile.name,
            "ref_text": profile.ref_text,
            "duration_sec": profile.duration_sec,
            "warnings": evaluate_voice_warnings(profile.duration_sec),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to save voice")
        raise HTTPException(status_code=500, detail=f"处理参考音频失败: {exc}") from exc


@app.get("/v1/voices/{name}/audio", dependencies=[Depends(verify_api_key)])
async def api_get_voice_audio(name: str) -> FileResponse:
    try:
        profile = get_voice(name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(
        profile.ref_audio,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@app.delete("/v1/voices/{name}", dependencies=[Depends(verify_api_key)])
async def api_delete_voice(name: str) -> dict:
    try:
        deleted = delete_voice(name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"音色 '{name}' 不存在")
    engine.invalidate_ref_audio(name)
    return {"deleted": name}


def _to_synthesis_request(req: SpeechRequest) -> SynthesisRequest:
    return SynthesisRequest(
        text=req.input,
        model=req.model,
        voice_name=req.voice,
        response_format=req.response_format,
        speed=req.speed,
        lang_code=req.lang_code,
        instruct=req.instruct,
        style=req.style,
        speaker_tag=req.speaker_tag,
        emotion=req.emotion,
        ming_speed=req.ming_speed,
        pitch=req.pitch,
        volume=req.volume,
        dialect=req.dialect,
        cfg_scale=req.cfg_scale,
        ddpm_steps=req.ddpm_steps,
        temperature=req.temperature,
        sigma=req.sigma,
        top_p=req.top_p,
        top_k=req.top_k,
        repetition_penalty=req.repetition_penalty,
        max_tokens=req.max_tokens,
        seed=req.seed,
        max_chars_per_chunk=req.max_chars_per_chunk,
        sentence_pause_ms=req.sentence_pause_ms,
        paragraph_pause_ms=req.paragraph_pause_ms,
        loudnorm=req.loudnorm,
        stream=req.stream,
        streaming_interval=req.streaming_interval,
    )


@app.post("/v1/audio/speech", dependencies=[Depends(verify_api_key)])
async def create_speech(req: SpeechRequest) -> Response:
    synth_req = _to_synthesis_request(req)

    if req.stream:
        try:
            ctx = await engine.prepare_stream(synth_req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Stream preparation failed")
            raise HTTPException(status_code=500, detail=f"流式语音初始化失败: {exc}") from exc

        media_type = (
            "audio/wav"
            if req.response_format == "wav"
            else f"audio/pcm;rate={ctx.sample_rate}"
        )
        headers = {
            "X-TTS-Model": ctx.spec.alias,
            "X-TTS-Mode": ctx.resolved.mode,
            "X-TTS-Sample-Rate": str(ctx.sample_rate),
            "X-TTS-Channels": "1",
            "X-TTS-Sample-Format": "s16le",
            "X-TTS-Streaming-Mode": ctx.streaming_mode,
            "Cache-Control": "no-store",
            "Content-Disposition": (
                f"inline; filename*=UTF-8''tts_{quote(ctx.resolved.label)}.{req.response_format}"
            ),
        }
        return StreamingResponse(
            engine.synthesize_stream(synth_req, ctx),
            media_type=media_type,
            headers=headers,
        )

    try:
        audio_bytes, mime, meta = await engine.synthesize(synth_req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Synthesis failed")
        raise HTTPException(status_code=500, detail=f"语音合成失败: {exc}") from exc

    headers = {
        "X-TTS-Audio-Seconds": str(meta["audio_seconds"]),
        "X-TTS-Elapsed-Seconds": str(meta["elapsed_seconds"]),
        "X-TTS-RTF": str(meta["rtf"]),
        "X-TTS-Chunks": str(meta["chunks"]),
        "X-TTS-Model": str(meta["model_alias"]),
        "X-TTS-Mode": str(meta["mode"]),
        "X-TTS-Sample-Rate": str(meta["sample_rate"]),
        "Content-Disposition": (
            f"inline; filename*=UTF-8''tts_{quote(str(meta['voice_label']))}.{req.response_format}"
        ),
    }
    return Response(content=audio_bytes, media_type=mime, headers=headers)
