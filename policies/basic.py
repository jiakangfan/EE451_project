"""P1 rr, P2 ll, P3 cache, P6 ours, and the out-of-matrix lt / p2c / hash (plan 02 T9).

Each policy computes its set of equally-best candidates and calls ``ctx.choose`` (D2).
With tie_break = "first" every rule equals the legacy router.py function.
"""
from __future__ import annotations

import zlib

from .base import Policy, argmax_set, argmin_set, register


@register("rr")
class RoundRobin(Policy):
    def __init__(self, ctx):
        super().__init__(ctx)
        self._next = 0

    def pick(self, req, state, now):
        i = self._next
        self._next = (self._next + 1) % state.n_workers
        return i


@register("ll")
class LeastLoaded(Policy):
    def pick(self, req, state, now):
        return self.ctx.choose(argmin_set(state.in_flight))


@register("cache")
class CacheOnly(Policy):
    """Longest estimated match; ties -> fewest in_flight; then unified tie-break."""

    def pick(self, req, state, now):
        m = state.matched_vec(req)
        best = argmax_set(m)
        loads = [state.in_flight[i] for i in best]
        mn = min(loads)
        return self.ctx.choose([i for i in best if state.in_flight[i] == mn])


@register("ours")
class Ours(Policy):
    """Ours-v0: argmin_i pending_ms[i] + prefill_ms(n, matched(i))."""

    def pick(self, req, state, now):
        return self.ctx.choose(argmin_set(state.est_vec(req)))


@register("lt")
class LeastTokens(Policy):
    def pick(self, req, state, now):
        return self.ctx.choose(argmin_set(state.pending_tok))


@register("p2c")
class PowerOfTwo(Policy):
    def pick(self, req, state, now):
        if state.n_workers == 1:
            return 0
        a, b = self.ctx.rng.sample(range(state.n_workers), 2)
        return a if state.in_flight[a] <= state.in_flight[b] else b


def _hash_prompt(prompt) -> int:
    head = prompt[:1024]
    data = head.encode() if isinstance(head, str) else repr(tuple(head)).encode()
    return zlib.crc32(data)


@register("hash")
class HashPrompt(Policy):
    def pick(self, req, state, now):
        return _hash_prompt(req.prompt) % state.n_workers
