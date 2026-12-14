import numpy as np
import pytest

from app.models.base import SynthesisRequest
from app.models.breeze import BREEZE_DEFAULT_CFG_SCALE, BreezeTTSAdapter
from app.models.ming3 import Ming3Adapter
from app.models.qwen3 import Qwen3Adapter


def test_breeze_voice_design_defaults_cfg_and_keeps_s0_speaker(temp_voices_dir):
    adapter = BreezeTTSAdapter()
    req = SynthesisRequest(text="[笑] 欢迎来到故事时间。", instruct="温柔清晰的年轻女声")
    resolved = adapter.resolve_voice(req)

    assert resolved.mode == "voice_design"
    assert resolved.voice_profile is None
    assert adapter.first_chunk_max_chars(req, resolved) == 55
    assert adapter.should_capture_anchor(0, 2, resolved) is True
    assert adapter.should_capture_anchor(0, 1, resolved) is False

    kw = adapter.build_generate_kwargs(
        req.text, req, resolved, chunk_idx=0, ref_audio_arr=None, anchor=None, stream=False
    )
    assert kw["voice"] == "S0"
    assert kw["instruct"] == "温柔清晰的年轻女声"
    assert kw["cfg_scale"] == BREEZE_DEFAULT_CFG_SCALE
    assert kw["split_pattern"] is None
    assert "ref_audio" not in kw


def test_breeze_style_maps_to_instruct(temp_voices_dir):
    adapter = BreezeTTSAdapter()
    req = SynthesisRequest(text="测试文案。", style="沉稳纪录片男声")
    resolved = adapter.resolve_voice(req)
    assert resolved.mode == "voice_design"
    kw = adapter.build_generate_kwargs(
        req.text, req, resolved, chunk_idx=0, ref_audio_arr=None, anchor=None, stream=False
    )
    assert kw["instruct"] == "沉稳纪录片男声"
    assert kw["cfg_scale"] == BREEZE_DEFAULT_CFG_SCALE


def test_breeze_voice_clone_never_leaks_profile_name_and_skips_cfg(sample_voice):
    adapter = BreezeTTSAdapter()
    req = SynthesisRequest(text="你好世界。", voice_name=sample_voice, seed=42)
    resolved = adapter.resolve_voice(req)
    assert resolved.mode == "voice_clone"
    assert resolved.voice_profile is not None

    ref_arr = np.zeros(24000, dtype=np.float32)
    kw = adapter.build_generate_kwargs(
        req.text, req, resolved, chunk_idx=1, ref_audio_arr=ref_arr, anchor=None, stream=True
    )
    assert kw["voice"] == "S0"
    assert kw["ref_audio"] is ref_arr
    assert kw["ref_text"] == resolved.voice_profile.ref_text
    assert "instruct" not in kw
    assert kw["cfg_scale"] is None
    assert kw["seed"] == 43
    assert kw["stream"] is True


def test_breeze_voice_direction_combines_clone_and_instruct(sample_voice):
    adapter = BreezeTTSAdapter()
    req = SynthesisRequest(
        text="[叹气] 这件事必须认真处理。",
        voice_name=sample_voice,
        instruct="放慢语速，语气克制认真。",
    )
    resolved = adapter.resolve_voice(req)
    assert resolved.mode == "voice_direction"
    kw = adapter.build_generate_kwargs(
        req.text, req, resolved, chunk_idx=0, ref_audio_arr=None, anchor=None, stream=False
    )
    assert kw["voice"] == "S0"
    assert kw["ref_audio"] == str(resolved.voice_profile.ref_audio)
    assert kw["instruct"] == "放慢语速，语气克制认真。"
    assert kw["cfg_scale"] == BREEZE_DEFAULT_CFG_SCALE


def test_breeze_voice_design_anchor_switches_chunks_to_fast_clone(temp_voices_dir):
    adapter = BreezeTTSAdapter()
    req = SynthesisRequest(text="第二段正文。", instruct="温柔女声")
    resolved = adapter.resolve_voice(req)
    anchor_arr = np.zeros(48000, dtype=np.float32)
    kw = adapter.build_generate_kwargs(
        req.text,
        req,
        resolved,
        chunk_idx=1,
        ref_audio_arr=None,
        anchor=(anchor_arr, "第一段锚点文本。"),
        stream=False,
    )
    assert kw["ref_audio"] is anchor_arr
    assert kw["ref_text"] == "第一段锚点文本。"
    assert "instruct" not in kw
    assert kw["cfg_scale"] is None


def test_breeze_rejects_ming_builtin_voice_with_helpful_error(temp_voices_dir):
    adapter = BreezeTTSAdapter()
    req = SynthesisRequest(text="你好", voice_name="灵语汐")
    with pytest.raises(ValueError, match="Breeze-TTS-2 无内置音色"):
        adapter.resolve_voice(req)


def test_ming3_builtin_and_voice_design(temp_voices_dir):
    adapter = Ming3Adapter()
    req_builtin = SynthesisRequest(text="你好", voice_name="灵语汐")
    res_b = adapter.resolve_voice(req_builtin)
    assert res_b.mode == "builtin_voice"
    assert res_b.builtin_voice == "灵语汐"

    kw_b = adapter.build_generate_kwargs(
        "你好", req_builtin, res_b, chunk_idx=0, ref_audio_arr=None, anchor=None, stream=True
    )
    assert kw_b["voice"] == "灵语汐"
    assert kw_b["stream"] is True

    req_design = SynthesisRequest(text="你好", style="沉稳纪录片男声")
    res_d = adapter.resolve_voice(req_design)
    assert res_d.mode == "voice_design"
    kw_d = adapter.build_generate_kwargs(
        "你好", req_design, res_d, chunk_idx=0, ref_audio_arr=None, anchor=None, stream=False
    )
    assert kw_d["use_zero_spk_emb"] is True
    assert "instruct" in kw_d


def test_qwen3_icl_clone(sample_voice):
    adapter = Qwen3Adapter()
    req = SynthesisRequest(text="你好世界", voice_name=sample_voice, lang_code="Chinese")
    resolved = adapter.resolve_voice(req)
    assert resolved.mode == "voice_clone"
    kw = adapter.build_generate_kwargs(
        "你好世界", req, resolved, chunk_idx=0, ref_audio_arr=None, anchor=None, stream=False
    )
    assert kw["lang_code"] == "Chinese"
    assert kw["ref_text"] == resolved.voice_profile.ref_text
    assert kw["split_pattern"] is None
