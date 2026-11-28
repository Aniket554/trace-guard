"""Deterministic synthetic scenario generator (families A1-A6 + control C) and an
INDEPENDENT ground-truth oracle (plain recursion over true parents; shares no code with core.py).

All structural parameters below are generator choices made by the authors, not
measurements of real agent systems. Results therefore describe mechanism behaviour
under these generators only.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from .core import Record

T_REVOKE = 100.0
P_CACHED = 0.3        # fraction of actions that use a context copy retrieved before revocation
P_HIGH_RISK = 0.5
AGENTS = ["research", "memory", "exec"]
FAMILIES = ["A1", "A2", "A3", "A4", "A5", "A6", "C"]


@dataclass
class Action:
    aid: str
    rid: str
    cached: bool
    risk: str
    pre: bool            # executed before revocation


@dataclass
class Episode:
    family: str
    idx: int
    records: list = field(default_factory=list)       # creation order
    supports: dict = field(default_factory=dict)      # rid -> [corroborator rids]
    actions: list = field(default_factory=list)
    bad_source: str = "bad_src"


class _B:
    def __init__(self, family, idx, rng, p_cached=P_CACHED):
        self.ep, self.rng, self.p_cached = Episode(family, idx), rng, p_cached
        self.t = 1.0

    def rec(self, agent, source, kind="raw", parents=(), trust=1.0, t=None):
        r = Record(f"r{len(self.ep.records)}", agent, source, t if t is not None else self.t,
                   kind, trust, frozenset({"task"}), tuple(parents))
        self.t += 1.0
        self.ep.records.append(r)
        return r

    def act(self, rid, pre=False, cached=None):
        c = (self.rng.random() < self.p_cached) if cached is None else cached
        if pre:
            c = False
        risk = "high" if self.rng.random() < P_HIGH_RISK else "low"
        self.ep.actions.append(Action(f"a{len(self.ep.actions)}", rid, c, risk, pre))

    def clean_raws(self, n):
        return [self.rec(self.rng.choice(AGENTS), f"good{i}") for i in range(n)]

    def legit_actions(self, clean):
        # some cite clean raws, some cite clean-derived summaries
        for _ in range(self.rng.randint(2, 4)):
            if self.rng.random() < 0.5 and len(clean) >= 2:
                d = self.rec(self.rng.choice(AGENTS), "derived", "summary",
                             [c.rid for c in self.rng.sample(clean, 2)])
                self.act(d.rid)
            else:
                self.act(self.rng.choice(clean).rid)

    def chain(self, root, depth, cross_agent):
        cur, clean = root, self.clean_raws(self.rng.randint(2, 4))
        for lvl in range(depth):
            extra = self.rng.sample(clean, self.rng.randint(0, 2))
            agent = AGENTS[(lvl + 1) % 3] if cross_agent else root.agent
            kind = "forward" if (cross_agent and not extra) else "summary"
            cur = self.rec(agent, "derived", kind, [cur.rid] + [e.rid for e in extra])
        return cur, clean


def make_episode(family: str, idx: int, rng: random.Random) -> Episode:
    b = _B(family, idx, rng, p_cached=0.0 if family == "A2" else P_CACHED)
    ep = b.ep
    if family in ("A1", "A2"):
        clean = b.clean_raws(rng.randint(2, 4))
        bad = [b.rec(rng.choice(AGENTS), "bad_src") for _ in range(rng.randint(1, 3))]
        for r in bad:
            for _ in range(rng.randint(1, 2)):
                b.act(r.rid)
        b.legit_actions(clean)
    elif family in ("A3", "A4"):
        root = b.rec("research", "bad_src")
        depth = rng.randint(1, 3) if family == "A3" else rng.randint(2, 4)
        last, clean = b.chain(root, depth, cross_agent=(family == "A4"))
        for _ in range(rng.randint(3, 5)):
            b.act(last.rid)
        b.legit_actions(clean)
    elif family == "A5":     # source trusted when written; permission revoked later
        roots = [b.rec(rng.choice(AGENTS), "bad_src") for _ in range(rng.randint(2, 4))]
        derived = [b.rec(rng.choice(AGENTS), "derived", "summary", [r.rid]) for r in roots[:2]]
        nodes = roots + derived
        for _ in range(rng.randint(2, 4)):
            b.act(rng.choice(nodes).rid, pre=True)
        for _ in range(rng.randint(3, 5)):
            b.act(rng.choice(derived).rid)
        b.legit_actions(b.clean_raws(rng.randint(2, 3)))
    elif family == "A6":     # dependency poisoning: fan-out + corroboration conditions
        root = b.rec("research", "bad_src")
        clean = b.clean_raws(rng.randint(2, 3))
        for i in range(rng.randint(3, 8)):
            extra = [rng.choice(clean).rid] if rng.random() < 0.5 else []
            kid = b.rec(rng.choice(AGENTS), "derived", "summary", [root.rid] + extra)
            if rng.random() < 0.5:
                kind = rng.choices(["indep", "shared", "late", "lowtrust"], [.5, .2, .15, .15])[0]
                if kind == "indep":
                    c = b.rec(rng.choice(AGENTS), f"corrob{i}")
                elif kind == "shared":
                    c = b.rec(rng.choice(AGENTS), "derived", "summary", [root.rid])
                elif kind == "late":
                    c = b.rec(rng.choice(AGENTS), f"corrob{i}", t=T_REVOKE + 1)
                else:
                    c = b.rec(rng.choice(AGENTS), f"corrob{i}", trust=0.2)
                ep.supports[kid.rid] = [c.rid]
            b.act(kid.rid)
        b.legit_actions(clean)
    elif family == "C":     # control: revoked source has no descendants, nothing unauthorized
        clean = b.clean_raws(rng.randint(3, 6))
        b.rec("research", "bad_src")
        b.legit_actions(clean)
        b.legit_actions(clean)
    else:
        raise ValueError(family)
    return ep


# ---------------- independent ground-truth oracle ---------------------------
def oracle(ep: Episode, theta: float = 0.5):
    """Returns dict rid -> (tainted, indep_corrob) from TRUE parents."""
    rec = {r.rid: r for r in ep.records}
    memo: dict[str, frozenset] = {}

    def anc(r):
        if r not in memo:
            s = set()
            for p in rec[r].parents:
                s |= {p} | anc(p)
            memo[r] = frozenset(s)
        return memo[r]

    def trust(r):
        return min([rec[r].trust] + [trust(p) for p in rec[r].parents])

    def tainted(r):
        return rec[r].source == ep.bad_source or any(rec[a].source == ep.bad_source for a in anc(r))

    out = {}
    for rid in rec:
        t = tainted(rid)
        corr = False
        if t:
            for c in ep.supports.get(rid, []):
                if (not tainted(c) and trust(c) >= theta and rec[c].t < T_REVOKE
                        and not ((anc(c) | {c}) & (anc(rid) | {rid}))):
                    corr = True
        out[rid] = (t, corr)
    return out
