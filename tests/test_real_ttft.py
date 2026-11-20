"""Tests for real_ttft.py (plan 04 A15, A16) against tests/loadgen_stub.py."""
import asyncio
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import real_ttft  # noqa: E402
from loadgen_stub import StubServer  # noqa: E402


def test_legacy_output_format(capsys):
    ref = open(os.path.join(ROOT, "ttft_8b_13955170.txt")).read().splitlines()
    with StubServer("ok") as srv:
        asyncio.run(real_ttft.main(["--url", srv.url, "--lengths", "512,1024", "--repeats", "2"]))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ref[0] == "n i tokens cold_ms cold_cached hot_ms hot_cached"
    assert len(lines) == 1 + 2 * 2
    for line, (n, i) in zip(lines[1:], [(512, 0), (512, 1), (1024, 0), (1024, 1)]):
        f = line.split()
        assert len(f) == len(ref[1].split()) == 7
        assert (int(f[0]), int(f[1]), int(f[2])) == (n, i, n)
        assert int(f[4]) == 0 and int(f[6]) == n - 16            # same pattern as the CARC profile
        float(f[3]), float(f[5])


def test_default_args_are_legacy():
    a = real_ttft.parse_args([])
    assert a.legacy and a.lengths == [1024, 2048, 4096, 8192, 16384] and a.repeats == 5
    assert a.url == "http://localhost:8001/v1/completions" and a.q_len == 0 and a.gap_s == 0.0


def test_concurrency_profile_csv(tmp_path):
    out = tmp_path / "p.csv"
    with StubServer("ok") as srv:
        asyncio.run(real_ttft.main(["--url", srv.url, "--concurrency", "1,2,4", "--modes", "cold,hot,mixed",
                                    "--q-len", "256", "--lengths", "512", "--repeats", "2", "--gap-s", "0",
                                    "--out", str(out)]))
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0].keys()) == real_ttft.CSV_COLS.split(",")
    assert len(rows) == 40                                        # 2 x [(1+1) + (2+2+2) + (4+4+4)]
    for r in rows:
        assert int(r["prompt_tokens"]) == 512 + 256
        if r["mode"] == "cold":
            assert int(r["cached_tokens"]) == 0
        if r["mode"] == "hot":
            assert int(r["cached_tokens"]) >= 512 - 16
        if r["mode"] == "mixed":
            assert (int(r["cached_tokens"]) == 0) == (r["slot"] == "0")
    bursts = {}
    for r in rows:
        bursts.setdefault((r["conc"], r["mode"], r["rep"]), []).append(float(r["send_off_ms"]))
    assert max(max(v) for v in bursts.values()) < 50              # all requests of a burst go out together
    assert {len(v) for k, v in bursts.items() if k[0] == "4"} == {4}
