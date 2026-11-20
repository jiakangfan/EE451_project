SYNTHETIC TEST FIXTURES for tests/test_analyze.py (plan 06 T11).
Hand-written test data with hand-computed expected values. Every meta.json carries
"synthetic": true and "backend": "fake"; analysis/analyze.py refuses them unless
--allow-synthetic, and then never writes into results/. Never copy into results/ or report.
