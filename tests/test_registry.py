import pytest

from app.models.registry import (
    MODEL_CATALOG,
    infer_family_from_identifier,
    list_catalog_specs,
    resolve_model_spec,
)


def test_default_and_openai_aliases_keep_active_spec():
    ming_spec = resolve_model_spec("ming3-tts")
    assert ming_spec.family == "ming3"
    for alias in (None, "", "default", "tts-1", "tts-1-hd"):
        resolved = resolve_model_spec(alias, active_spec=ming_spec)
        assert resolved.repo_id == ming_spec.repo_id


def test_breeze_presets_and_aliases():
    s1 = resolve_model_spec("breeze-tts-2")
    s2 = resolve_model_spec("breeze")
    s3 = resolve_model_spec("breeze-tts-2-8bit")
    assert s1.repo_id == s2.repo_id == s3.repo_id == "mlx-community/Breeze-TTS-2-mlx-8bit"
    assert s1.family == "breeze"

    bf16 = resolve_model_spec("breeze-tts-2-bf16")
    assert bf16.repo_id == "mlx-community/Breeze-TTS-2-mlx"
    assert bf16.quantization == "bf16"

    q4 = resolve_model_spec("breeze-tts-2-4bit")
    assert q4.repo_id == "mlx-community/Breeze-TTS-2-mlx-4bit"
    assert q4.quantization == "mxfp4"


def test_custom_hf_repo_resolution():
    spec = resolve_model_spec("Shoof/Gust-Breeze-TTS-2-MLX-Realtime")
    assert spec.is_custom is True
    assert spec.family == "breeze"
    assert spec.repo_id == "Shoof/Gust-Breeze-TTS-2-MLX-Realtime"

    catalog = list_catalog_specs(spec)
    assert len(catalog) == len(MODEL_CATALOG) + 1


def test_unknown_bare_alias_rejected():
    with pytest.raises(ValueError, match="未知模型"):
        resolve_model_spec("nonexistent-model-xyz")


def test_infer_family_from_loaded_model():
    class _Stub:
        model_type = "breeze"

    assert infer_family_from_identifier("custom/my-checkpoint", loaded_model=_Stub()) == "breeze"
