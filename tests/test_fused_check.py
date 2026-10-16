from tools.fused_check import compare, run


def test_compare_needs_both_rows_and_reports_identity_speed_and_peak():
    off = {"fused": False, "tokens": [1, 2], "tok_s": 4.0, "peak_gb": 11.0}
    assert compare([off]) is None
    on = {"fused": True, "tokens": [1, 2], "tok_s": 6.0, "peak_gb": 11.5}
    assert compare([off, on]) == {"same_tokens": True, "speedup": 1.5, "peak_delta_gb": 0.5}
    assert compare([off, {**on, "tokens": [1, 3]}])["same_tokens"] is False


def test_run_prefills_and_decodes_greedily(tmp_path):
    from moestream.load import load
    from scripts.pack_experts import pack
    from tests.tiny import quantized_model_dir

    d, _ = quantized_model_dir(tmp_path)
    pack(d, tmp_path / "packed")
    model, _ = load(tmp_path / "packed", slots=4)
    ids = list(range(3, 40))
    a, b = run(model, ids, 5), run(model, ids, 5)
    assert len(a["tokens"]) == 5 and a["tokens"] == b["tokens"]
    assert a["ctx"] == 37 and a["tok_s"] > 0 and a["peak_gb"] > 0
