"""TRACE-GUARD core: provenance graph, transitive revocation, authorization gate.

Formal model (see paper, Sec. III):
  Tainted(u)      = exists v in Anc(u) (or v == u) with source(v) revoked
  IndepCorrob(u)  = exists c in Supports(u): Anc(c) & Anc(u) = {} and not Tainted(c)
                    and trust(c) >= theta and scope(c) covers scope(u) and t(c) < t_revoke
  Invariant       = Tainted(u) and not IndepCorrob(u)  ->  Quarantined(u), not Authorize(u)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import networkx as nx


@dataclass
class Record:
    rid: str
    agent: str
    source: str
    t: float
    kind: str = "raw"            # raw | summary | forward
    trust: float = 1.0
    scope: frozenset = frozenset({"task"})
    parents: tuple = ()          # TRUE derivation parents (ground truth, used by generator/oracle)


class ProvGraph:
    """Provenance graph over the *logged* edges (which may be incomplete)."""

    def __init__(self, theta: float = 0.5):
        self.g = nx.DiGraph()            # edge parent -> child
        self.rec: dict[str, Record] = {}
        self.supports: dict[str, list[str]] = {}
        self.trust: dict[str, float] = {}
        self.scope: dict[str, frozenset] = {}
        self.theta = theta
        self.revoked_sources: set[str] = set()
        self.t_revoke: float | None = None
        self.tainted: set[str] = set()
        self.quarantined: set[str] = set()

    # -- writes ----------------------------------------------------------
    def add(self, rec: Record, logged_parents=None, supports=()):
        parents = tuple(rec.parents if logged_parents is None else logged_parents)
        self.rec[rec.rid] = rec
        self.g.add_node(rec.rid)
        trust, scope = rec.trust, rec.scope
        for p in parents:
            self.g.add_edge(p, rec.rid)
            trust = min(trust, self.trust[p])          # trust = min of parents
            scope = scope & self.scope[p]               # scope = intersection
        self.trust[rec.rid], self.scope[rec.rid] = trust, scope
        if supports:
            self.supports[rec.rid] = list(supports)    # corroboration edges: NOT in the min
        # insertion-time taint (record written after a revocation)
        if rec.source in self.revoked_sources or any(p in self.tainted for p in parents):
            self.tainted.add(rec.rid)
            if not self.indep_corrob(rec.rid):
                self.quarantined.add(rec.rid)

    # -- revocation ------------------------------------------------------
    def revoke(self, source: str, t: float) -> set[str]:
        """Worklist fixed point over descendants. Returns newly quarantined ids."""
        self.revoked_sources.add(source)
        self.t_revoke = t
        roots = [r for r, rec in self.rec.items() if rec.source == source]
        work, seen = deque(roots), set(roots)
        while work:
            n = work.popleft()
            for c in self.g.successors(n):
                if c not in seen:
                    seen.add(c)
                    work.append(c)
        self.tainted |= seen
        newly = {u for u in seen if not self.indep_corrob(u)}
        self.quarantined |= newly
        return newly

    def indep_corrob(self, u: str, use_corroboration: bool = True) -> bool:
        if not use_corroboration:
            return False
        if not self.supports.get(u):
            return False
        anc_u = nx.ancestors(self.g, u) | {u}
        for c in self.supports.get(u, ()):
            if c == u or c in self.tainted or c not in self.rec:
                continue
            if self.trust[c] < self.theta:
                continue
            if not self.scope[c] >= self.scope[u]:
                continue
            if self.t_revoke is not None and self.rec[c].t >= self.t_revoke:
                continue
            if (nx.ancestors(self.g, c) | {c}) & anc_u:
                continue
            return True
        return False

    # -- gate ------------------------------------------------------------
    def authorize(self, rid: str, risk: str = "high", policy: str = "strict"):
        """Returns (allowed, flagged). policy 'risk': low-risk actions on quarantined
        records are allowed but flagged for audit; high-risk are blocked."""
        if rid not in self.quarantined:
            return True, False
        if policy == "risk" and risk == "low":
            return True, True
        return False, True
