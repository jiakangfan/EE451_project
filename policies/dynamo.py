"""P5 Dynamo-style KV routing (plan 02 T11).

cost[i] = overlap_score_weight * prefill_blocks[i] + active_blocks[i]; pick argmin.
  prefill_blocks = (queued_prefill_tok[i] + n - overlap_tok[i]) / block_size   (float)
      queued_prefill_tok = state.pending_prefill_tok[i] if prefill_scope == "potential" else 0
      overlap_tok = matched rounded down to block_size
  active_blocks  = ceil((active_tok[i] + this request's new tokens) / block_size)
      with active_dedup the key's shared prefix counts once per worker.
Ties -> unified tie-break (no softmax sampling: temperature = 0).

Source split: formula, w = 1.0 and block = 16 come from the team's baseline table / contract §3.
TODO(verify against NVIDIA Dynamo 1.6.x KV router docs / worker selector source; docs pages were
not reachable on 2026-11-19, so these remain unverified):
  1. both terms are "potential" values including this request; prefill term includes the
     worker's queued (not yet prefilled) tokens  -> prefill_scope = "potential"
  2. default overlap_score_weight = 1.0; block size taken from the engine (vLLM 16)
  3. active blocks de-duplicated across concurrent requests sharing a prefix -> active_dedup
  4. prefill term float tokens/block_size vs integer blocks
  5. tie handling at router_temperature = 0 (believed random)
  6. any extra terms in 1.6 (e.g. output-length estimates, queue thresholds)
Our simplifications: overlap comes from the shared estimator (Dynamo uses worker KV events);
block-hash dedup is approximated by (key, prefix_len).
"""
from __future__ import annotations

import math

from .base import Policy, argmin_set, register


@register("dynamo")
class Dynamo(Policy):
    PARAMS = {
        "overlap_score_weight": 1.0,
        "block_size": 16,
        "prefill_scope": "potential",
        "active_dedup": True,
    }

    def __init__(self, ctx):
        super().__init__(ctx)
        p = self.params
        self.w = float(p["overlap_score_weight"])
        self.B = int(p["block_size"])
        self.scope = p["prefill_scope"]
        self.dedup = bool(p["active_dedup"])
        if self.scope not in ("potential", "request"):
            raise ValueError(f"prefill_scope must be 'potential' or 'request', got {self.scope!r}")
        if self.B < 1:
            raise ValueError("block_size must be >= 1")

    def costs(self, req, state) -> list[float]:
        B, w = self.B, self.w
        out = []
        for i in range(state.n_workers):
            overlap = (state.matched(req, i) // B) * B
            queued = state.pending_prefill_tok[i] if self.scope == "potential" else 0
            prefill_blocks = (queued + req.n - overlap) / B
            if self.dedup:
                add = (req.n - req.prefix_len) + (0 if state.key_active(i, req.key) else req.prefix_len)
                active_blocks = math.ceil((state.active_tok(i) + add) / B)
            else:
                active_blocks = math.ceil((state.in_flight_tok[i] + req.n) / B)
            out.append(w * prefill_blocks + active_blocks)
        return out

    def pick(self, req, state, now):
        return self.ctx.choose(argmin_set(self.costs(req, state)))
