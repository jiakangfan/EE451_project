"""Routing policies.

Every module in this package (except ``base`` / ``cache_est`` / names starting with ``_``) is
imported automatically, so a new policy module only needs ``@register("name")`` on its class;
no edits to this file are required.  A module that fails to import is recorded in
``IMPORT_ERRORS`` (and printed); asking for one of its policies then raises with that error,
while unrelated policies keep working.
"""
from __future__ import annotations

import importlib
import pkgutil
import sys
import traceback

from .base import (IMPORT_ERRORS, REGISTRY, ROUTER_PARAM_DEFAULTS, Policy, PolicyContext,  # noqa: F401
                   Req, State, Ticket, argmax_set, argmin_set, make_policy, make_state,
                   overrides_on_tick, parse_q_cap, register, route_once, split_params)

_SKIP = {"base", "cache_est"}
_loaded = False


def load_all() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    for mi in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if mi.name in _SKIP or mi.name.startswith("_"):
            continue
        modname = f"{__name__}.{mi.name}"
        try:
            importlib.import_module(modname)
        except Exception:  # noqa: BLE001 - recorded and surfaced by make_policy
            IMPORT_ERRORS[mi.name] = traceback.format_exc(limit=3)
            print(f"[router] warning: policy module {modname} failed to import:\n"
                  f"{IMPORT_ERRORS[mi.name]}", file=sys.stderr)


load_all()
