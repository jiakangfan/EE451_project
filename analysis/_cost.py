"""Cost-model adapter: the only place the analysis knows how prefill_ms is computed.

Reads the coefficient YAML directly (format of plan 02 T3, ``form: piecewise_max_v1``) instead of
importing ``cost_model.py``, so the analysis does not depend on router-side code being importable.
If the file is missing, falls back to the v0 literal coefficients (contract section 1) and records a
warning; v0 is also the fixed "work ruler" used for imbalance and cold-start time (plan 06 T3.3).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WORK_MODEL = "configs/cost_model_v0.yaml"
V0_COEF = {
    "floor_base": 28.0,
    "floor_per_tok": 0.0018,
    "compute_base": 5.0,
    "per_new_tok": 0.067,
    "attn": 0.0000036,
}


@dataclass
class PrefillModel:
    coef: dict
    name: str = "v0"
    source: str = "builtin-v0"
    warnings: list = field(default_factory=list)

    def __call__(self, n, c):
        """prefill_ms(n, c); works on scalars or numpy arrays."""
        k = self.coef
        n = np.asarray(n, dtype=float)
        c = np.asarray(c, dtype=float)
        m = n - c
        floor = k["floor_base"] + k["floor_per_tok"] * n
        compute = k["compute_base"] + k["per_new_tok"] * m + k["attn"] * (m * c + m * m / 2.0)
        out = np.maximum(floor, compute)
        return float(out) if out.ndim == 0 else out


def resolve_path(path: str | None) -> str | None:
    if not path:
        return None
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def load_model(path: str | None = None) -> PrefillModel:
    p = resolve_path(path or DEFAULT_WORK_MODEL)
    if p and os.path.exists(p):
        with open(p) as f:
            d = yaml.safe_load(f) or {}
        form = d.get("form", "piecewise_max_v1")
        coef = d.get("coef") or {}
        # piecewise_max_q1 = v1 prefill + a router-side queue term; the analysis only needs prefill_ms
        q1_extra = {"q_per_new_tok", "q_per_req"}
        ok = (form == "piecewise_max_v1" and set(coef) == set(V0_COEF)) or \
             (form == "piecewise_max_q1" and set(coef) == set(V0_COEF) | q1_extra)
        if not ok:
            raise ValueError(f"unsupported cost model file {p}: form={form} coef keys={sorted(coef)}")
        coef = {k: float(v) for k, v in coef.items() if k in V0_COEF}
        return PrefillModel(coef=coef, name=str(d.get("name", os.path.basename(p))), source=p)
    m = PrefillModel(coef=dict(V0_COEF))
    m.warnings.append(f"cost_model_file_missing:{path or DEFAULT_WORK_MODEL} (using builtin v0 coefficients)")
    return m
