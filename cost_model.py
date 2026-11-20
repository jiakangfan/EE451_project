"""Prefill cost model (plan 02 T3).

Coefficients live in a YAML file (default ``configs/cost_model_v0.yaml``, overridable via
``COST_MODEL``).  There are no hard-coded fallback coefficients: a missing or malformed file
makes the router fail at startup.

``prefill_ms(n, c, conc=0)``: n = prompt tokens, c = cached tokens, conc = number of requests
already dispatched to that worker and not finished (excluding this one).  v0 ignores ``conc``;
it exists so a refitted model with a concurrency term can be plugged in via a new ``form``
without touching State / policies / router.
"""
from __future__ import annotations

import hashlib
import os

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = "configs/cost_model_v0.yaml"


class CostModel:
    REQUIRED: tuple[str, ...] = ()

    def __init__(self, name: str, form: str, path: str, coef: dict, sha256: str = ""):
        missing = [k for k in self.REQUIRED if k not in coef]
        extra = [k for k in coef if k not in self.REQUIRED]
        if missing or extra:
            raise ValueError(f"cost model {path}: missing coef {missing}, unexpected coef {extra}")
        for k, v in coef.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"cost model {path}: coef {k!r} must be a number, got {v!r}")
        self.name, self.form, self.path, self.coef, self.sha256 = name, form, path, dict(coef), sha256

    def prefill_ms(self, n: int, c: int, conc: int = 0) -> float:  # pragma: no cover
        raise NotImplementedError

    def queue_ms(self, pending_ms: float, pending_new_tok: int, pending_cnt: int) -> float:
        """Wait in front of a new request on one worker.  Default (v0 / v1): the FIFO sum of the
        queued requests' own prefill_ms, i.e. State.pending_ms unchanged."""
        return pending_ms

    def describe(self) -> dict:
        return {"name": self.name, "form": self.form, "path": self.path,
                "coef": self.coef, "sha256": self.sha256}


class PiecewiseMaxV1(CostModel):
    """max(floor, compute); same expression and operation order as the legacy router.py."""
    REQUIRED = ("floor_base", "floor_per_tok", "compute_base", "per_new_tok", "attn")

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        c = self.coef
        self._fb, self._fp = c["floor_base"], c["floor_per_tok"]
        self._cb, self._pn, self._at = c["compute_base"], c["per_new_tok"], c["attn"]

    def prefill_ms(self, n: int, c: int, conc: int = 0) -> float:
        c = min(max(c, 0), n)
        m = n - c
        floor = self._fb + self._fp * n
        compute = self._cb + self._pn * m + self._at * (m * c + m * m / 2)
        return max(floor, compute)


class PiecewiseMaxQ1(PiecewiseMaxV1):
    """piecewise_max_v1 for the request's own prefill, plus a batching-aware queue term.

    vLLM batches queued prefills (chunked prefill, 2048 tokens per step), so a request does not
    wait for the full serial cost of everything ahead of it.  Queue wait is modelled as
        q_per_new_tok * (uncached tokens still to prefill ahead) + q_per_req * (requests ahead).
    Fitted on router logs (see the model YAML's fit section)."""
    REQUIRED = PiecewiseMaxV1.REQUIRED + ("q_per_new_tok", "q_per_req")

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._qt, self._qr = self.coef["q_per_new_tok"], self.coef["q_per_req"]

    def queue_ms(self, pending_ms: float, pending_new_tok: int, pending_cnt: int) -> float:
        if pending_cnt <= 0:
            return 0.0
        return self._qt * max(pending_new_tok, 0) + self._qr * pending_cnt


FORMS: dict[str, type[CostModel]] = {"piecewise_max_v1": PiecewiseMaxV1,
                                     "piecewise_max_q1": PiecewiseMaxQ1}


def _resolve(path: str) -> str:
    if os.path.isabs(path) or os.path.exists(path):
        return path
    alt = os.path.join(_HERE, path)
    return alt if os.path.exists(alt) else path


def load_cost_model(path: str | None = None) -> CostModel:
    if path is None:
        path = os.environ.get("COST_MODEL") or DEFAULT_PATH
    real = _resolve(path)
    if not os.path.exists(real):
        raise FileNotFoundError(f"COST_MODEL file not found: {path}")
    with open(real, "rb") as f:
        raw = f.read()
    doc = yaml.safe_load(raw)
    if not isinstance(doc, dict):
        raise ValueError(f"cost model {path}: top level must be a mapping")
    form = doc.get("form")
    if form not in FORMS:
        raise ValueError(f"cost model {path}: unknown form {form!r}; known: {sorted(FORMS)}")
    coef = doc.get("coef")
    if not isinstance(coef, dict):
        raise ValueError(f"cost model {path}: 'coef' must be a mapping")
    return FORMS[form](str(doc.get("name", form)), form, real, coef,
                       hashlib.sha256(raw).hexdigest())
