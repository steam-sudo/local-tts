import json
from pathlib import Path
from typing import Any

from app.models.base import BaseTTSAdapter, ModelFamily, ModelSpec
from app.models.breeze import BreezeTTSAdapter
from app.models.ming3 import Ming3Adapter
from app.models.qwen3 import Qwen3Adapter

MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        alias="breeze-tts-2-8bit",
        aliases=("breeze-tts-2", "breeze"),
        repo_id="mlx-community/Breeze-TTS-2-mlx-8bit",
        family="breeze",
        display_name="Breeze-TTS-2 (8-bit MLX)",
        quantization="mxfp8",
        size_hint="4.60 GB",
        license="BreezeBlue Research & Non-Commercial",
    ),
    ModelSpec(
        alias="breeze-tts-2-bf16",
        aliases=(),
        repo_id="mlx-community/Breeze-TTS-2-mlx",
        family="breeze",
        display_name="Breeze-TTS-2 (bf16 MLX)",
        quantization="bf16",
        size_hint="7.63 GB",
        license="BreezeBlue Research & Non-Commercial",
    ),
    ModelSpec(
        alias="breeze-tts-2-4bit",
        aliases=(),
        repo_id="mlx-community/Breeze-TTS-2-mlx-4bit",
        family="breeze",
        display_name="Breeze-TTS-2 (4-bit MLX)",
        quantization="mxfp4",
        size_hint="3.04 GB",
        license="BreezeBlue Research & Non-Commercial",
    ),
    ModelSpec(
        alias="ming3-tts",
        aliases=("ming3", "ming-3.0"),
        repo_id="mlx-community/Ming-3.0-tts-0.5B-bf16",
        family="ming3",
        display_name="Ming-3.0-tts-0.5B (bf16 MLX)",
        quantization="bf16",
        size_hint="3.00 GB",
        license="Apache-2.0 / Upstream",
    ),
    ModelSpec(
        alias="qwen3-tts",
        aliases=("qwen3", "qwen3-tts-8bit"),
        repo_id="mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
        family="qwen3",
        display_name="Qwen3-TTS-1.7B Base (8-bit MLX)",
        quantization="8bit",
        size_hint="3.10 GB",
        license="Apache-2.0",
    ),
)

DEFAULT_PASSTHROUGH_MODELS = {"default", "tts-1", "tts-1-hd"}

_ADAPTERS: dict[ModelFamily, BaseTTSAdapter] = {
    "breeze": BreezeTTSAdapter(),
    "ming3": Ming3Adapter(),
    "qwen3": Qwen3Adapter(),
}


def get_adapter(family: ModelFamily) -> BaseTTSAdapter:
    return _ADAPTERS[family]


def infer_family_from_identifier(
    identifier: str, loaded_model: Any | None = None
) -> ModelFamily:
    if loaded_model is not None:
        mtype = str(getattr(loaded_model, "model_type", "") or "").lower()
        if "breeze" in mtype:
            return "breeze"
        if "bailing" in mtype or "ming" in mtype:
            return "ming3"
        if "qwen3" in mtype:
            return "qwen3"

    local_path = Path(identifier).expanduser()
    if local_path.is_dir():
        cfg_file = local_path / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                mtype = str(cfg.get("model_type", "") or "").lower()
                if "breeze" in mtype:
                    return "breeze"
                if "bailing" in mtype or "ming" in mtype:
                    return "ming3"
                if "qwen3" in mtype:
                    return "qwen3"
            except Exception:
                pass

    lower = identifier.lower()
    if "breeze" in lower:
        return "breeze"
    if "ming" in lower or "bailing" in lower:
        return "ming3"
    if "qwen" in lower:
        return "qwen3"
    raise ValueError(
        f"无法从模型标识 '{identifier}' 识别受支持的模型家族（支持 Breeze-TTS-2 / Ming-3.0 / Qwen3-TTS）"
    )


def resolve_model_spec(
    model_ref: str | None, active_spec: ModelSpec | None = None
) -> ModelSpec:
    cleaned = (model_ref or "").strip()
    if not cleaned or cleaned.lower() in DEFAULT_PASSTHROUGH_MODELS:
        if active_spec is not None:
            return active_spec
        return MODEL_CATALOG[0]

    target = cleaned.lower()
    for spec in MODEL_CATALOG:
        if (
            target == spec.alias.lower()
            or target == spec.repo_id.lower()
            or any(target == a.lower() for a in spec.aliases)
        ):
            return spec

    local_path = Path(cleaned).expanduser()
    if "/" in cleaned or local_path.is_dir():
        family = infer_family_from_identifier(cleaned)
        short_name = local_path.name if local_path.is_dir() else cleaned.split("/")[-1]
        return ModelSpec(
            alias=short_name.lower(),
            aliases=(),
            repo_id=str(local_path) if local_path.is_dir() else cleaned,
            family=family,
            display_name=f"{short_name} (Custom)",
            quantization="custom",
            size_hint="custom",
            license="Upstream",
            is_custom=True,
        )

    valid_aliases = ", ".join(s.alias for s in MODEL_CATALOG)
    raise ValueError(
        f"未知模型 '{cleaned}'。可用预设别名：{valid_aliases}，或传入完整 Hugging Face 仓库 ID。"
    )


def list_catalog_specs(active_spec: ModelSpec | None = None) -> list[ModelSpec]:
    specs = list(MODEL_CATALOG)
    if active_spec is not None and all(s.repo_id != active_spec.repo_id for s in specs):
        specs.append(active_spec)
    return specs


def is_model_cached_locally(repo_id: str) -> bool:
    local_path = Path(repo_id).expanduser()
    if local_path.is_dir():
        return (local_path / "config.json").is_file()
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id, "config.json")
        return isinstance(cached, str) and Path(cached).is_file()
    except Exception:
        return False
