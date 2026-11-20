"""Compare a serial cold/hot TTFT profile against the reference L40S profile (step 0.4 / batch B0).

Both files use real_ttft.py's serial format:
    n i tokens cold_ms cold_cached hot_ms hot_cached
Lines that do not parse (nvidia-smi output, metrics, headers) are ignored.

Pass rule (MASTER_PLAN B0): per prefix length, the median cold TTFT is within --cold-tol (default 5%) of the
reference, and the median hot TTFT is within max(--hot-tol %, --hot-abs-ms) of the reference
(hot TTFTs are only 30-57 ms, so 5% is about the size of ordinary jitter).

Exit code 0 = all lengths pass, 1 = at least one fails, 2 = input problem.

    python tools/compare_profile.py ttft_8b_13955170.txt results/stage0/G1/profile_indus.txt
"""
import argparse
import statistics
import sys


def load(path):
    rows = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 7:
                continue
            try:
                n, _i, _tok, cold, cold_c, hot, hot_c = (float(x) for x in parts)
            except ValueError:
                continue
            rows.setdefault(int(n), []).append((cold, cold_c, hot, hot_c))
    return rows


def compare(ref, new, cold_tol=5.0, hot_tol=5.0, hot_abs_ms=3.0):
    """Return (table rows, all_pass). Each row: n, ref_cold, new_cold, cold_dev%, ref_hot, new_hot, hot_dev%, ok."""
    out, all_ok = [], True
    for n in sorted(set(ref) & set(new)):
        rc = statistics.median(r[0] for r in ref[n])
        nc = statistics.median(r[0] for r in new[n])
        rh = statistics.median(r[2] for r in ref[n])
        nh = statistics.median(r[2] for r in new[n])
        cdev = 100.0 * (nc - rc) / rc
        hdev = 100.0 * (nh - rh) / rh
        cold_ok = abs(cdev) <= cold_tol
        hot_ok = abs(nh - rh) <= max(hot_tol / 100.0 * rh, hot_abs_ms)
        hot_cached_ok = all(r[3] > 0 for r in new[n])
        ok = cold_ok and hot_ok and hot_cached_ok
        all_ok &= ok
        out.append((n, rc, nc, cdev, rh, nh, hdev, ok, hot_cached_ok))
    return out, all_ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference")
    p.add_argument("new")
    p.add_argument("--cold-tol", type=float, default=5.0, help="percent")
    p.add_argument("--hot-tol", type=float, default=5.0, help="percent")
    p.add_argument("--hot-abs-ms", type=float, default=3.0)
    a = p.parse_args(argv)
    ref, new = load(a.reference), load(a.new)
    if not ref or not new:
        print("error: no profile rows found in " + (a.reference if not ref else a.new), file=sys.stderr)
        return 2
    missing = sorted(set(ref) - set(new))
    rows, all_ok = compare(ref, new, a.cold_tol, a.hot_tol, a.hot_abs_ms)
    print("| n | ref cold (ms) | new cold (ms) | cold dev | ref hot (ms) | new hot (ms) | hot dev | hot cached>0 | pass |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n, rc, nc, cdev, rh, nh, hdev, ok, hc in rows:
        print(f"| {n} | {rc:.1f} | {nc:.1f} | {cdev:+.1f}% | {rh:.1f} | {nh:.1f} | {hdev:+.1f}% | {'yes' if hc else 'NO'} | {'PASS' if ok else 'FAIL'} |")
    if missing:
        print(f"missing lengths in new profile: {missing}")
        all_ok = False
    print("overall:", "PASS -> keep cost_model_v0" if all_ok else
          "FAIL -> refit on indus data (cost_model_indus_v1.yaml), keep v0 as well")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
