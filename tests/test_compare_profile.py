import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import compare_profile  # noqa: E402

REF = os.path.join(os.path.dirname(__file__), "..", "ttft_8b_13955170.txt")


def _write(tmp_path, scale_cold=1.0, add_hot_ms=0.0, hot_cached=1):
    lines = ["noise line from nvidia-smi", "n i tokens cold_ms cold_cached hot_ms hot_cached"]
    for n, rows in compare_profile.load(REF).items():
        for i, (c, cc, h, hc) in enumerate(rows):
            lines.append(f"{n} {i} {n} {c * scale_cold:.1f} 0 {h + add_hot_ms:.1f} {int(hc) if hot_cached else 0}")
    p = tmp_path / "new.txt"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def test_identical_profile_passes(tmp_path):
    assert compare_profile.main([REF, _write(tmp_path)]) == 0


def test_cold_8pct_slower_fails(tmp_path):
    assert compare_profile.main([REF, _write(tmp_path, scale_cold=1.08)]) == 1


def test_hot_within_3ms_passes(tmp_path):
    assert compare_profile.main([REF, _write(tmp_path, add_hot_ms=2.5)]) == 0


def test_hot_cached_zero_fails(tmp_path):
    assert compare_profile.main([REF, _write(tmp_path, hot_cached=0)]) == 1


def test_reference_has_five_lengths():
    assert sorted(compare_profile.load(REF)) == [1024, 2048, 4096, 8192, 16384]
