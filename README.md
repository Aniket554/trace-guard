# TRACE-GUARD testbed

Provenance-graph revocation for persistent multi-agent memory.

    pip install networkx numpy pandas pytest
    python -m pytest -q tests          # 13 tests
    python run_experiments.py --n 200  # ~25 s on 2 vCPU; writes results/*.csv

Files: trace_guard/core.py (graph, revoke, gate), scenarios.py (A1-A6 + control, independent oracle),
systems.py (defence policies), metrics.py (Wilson, cluster bootstrap, sign-flip), run_experiments.py,
local_llm_probe.py (Ollama; not run in the sandbox).

What this does NOT show: any LLM behaviour, real agent frameworks, real attacks, or published baselines.
Episodes come from a hand-written generator, so CIs describe generator randomness only.
