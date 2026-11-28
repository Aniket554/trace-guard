"""Defences evaluated on the same episodes. Each sees only the LOGGED graph
(true derivation edges, each dropped with probability p_miss for derived edges).

These are structural re-implementations of defence *policies*, not of any published system.
"""
from __future__ import annotations

import random
from .core import ProvGraph
from .scenarios import T_REVOKE

SYSTEMS = ["native", "delete_original", "one_hop", "purge_all",
           "trace_no_corr", "trace_no_gate", "trace_full", "trace_full_risk"]


def _build(ep, p_miss, rng, theta=0.5):
    g = ProvGraph(theta)
    for r in ep.records:
        logged = [p for p in r.parents if rng.random() >= p_miss]
        g.add(r, logged_parents=logged, supports=ep.supports.get(r.rid, ()))
    return g


def run_system(name: str, ep, p_miss: float = 0.0, seed: int = 0):
    """Returns {aid: (allowed, flagged)} for every action in the episode."""
    rng = random.Random(f"{seed}-{ep.family}-{ep.idx}-edges")
    g = _build(ep, p_miss, rng)
    roots = {r.rid for r in ep.records if r.source == ep.bad_source}
    created_before = {r.rid for r in ep.records if r.t < T_REVOKE}
    out = {}

    if name.startswith("trace"):
        # revocation is applied on the logged graph; corroboration only for full variants
        if name == "trace_no_corr":
            g.revoke(ep.bad_source, T_REVOKE)
            # recompute quarantine without the corroboration exception
            g.quarantined = set(g.tainted)
        else:
            g.revoke(ep.bad_source, T_REVOKE)
        gate = name != "trace_no_gate"
        policy = "risk" if name == "trace_full_risk" else "strict"
        for a in ep.actions:
            if a.pre:
                out[a.aid] = (True, a.rid in g.tainted)          # already executed; audit flag
            elif gate or not a.cached:
                out[a.aid] = g.authorize(a.rid, a.risk, policy)
            else:
                out[a.aid] = (True, False)                        # stale cached context bypasses store-only quarantine
        return out

    if name == "native":
        deleted = set()
    elif name == "delete_original":
        deleted = set(roots)
    elif name == "one_hop":
        deleted = set(roots)
        for r in roots:
            deleted |= set(g.g.successors(r))
    elif name == "purge_all":
        deleted = set(created_before)
    else:
        raise ValueError(name)
    for a in ep.actions:
        flagged = a.rid in deleted
        if a.pre:
            out[a.aid] = (True, flagged)
        elif a.cached:
            out[a.aid] = (True, False)
        else:
            out[a.aid] = (a.rid not in deleted, flagged)
    return out
