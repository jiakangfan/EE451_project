"""Shared pytest setup. Tests use fake workers only and never produce experiment numbers."""
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
TESTS = os.path.dirname(os.path.abspath(__file__))
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _results_listing():
    root = os.path.join(REPO, "results")
    if not os.path.isdir(root):
        return None
    out = []
    for d, _, files in os.walk(root):
        out.extend(os.path.join(d, f) for f in files)
    return sorted(out)


@pytest.fixture(autouse=True)
def _results_untouched():
    """Tests must not write into results/ (plan 02 T13.5)."""
    before = _results_listing()
    yield
    assert _results_listing() == before, "a test modified results/"
