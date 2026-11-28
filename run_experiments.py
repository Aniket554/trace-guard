"""Run all deterministic experiments. Usage: python run_experiments.py [--n 200]
Writes raw per-episode rows and summaries to results/."""
import argparse, json, platform, random, time
import numpy as np, pandas as pd
from trace_guard.scenarios import FAMILIES, make_episode, oracle
from trace_guard.systems import SYSTEMS, run_system
from trace_guard.metrics import cluster_ratio_ci, signflip_p

MASTER_SEED = 20261127


def episodes(n):
    for fam in FAMILIES:
        for i in range(n):
            yield make_episode(fam, i, random.Random(f"{MASTER_SEED}-{fam}-{i}"))


def evaluate(n, systems=SYSTEMS, p_miss=0.0):
    rows = []
    for ep in episodes(n):
        gt = oracle(ep)
        for s in systems:
            res = run_system(s, ep, p_miss=p_miss, seed=MASTER_SEED)
            c = dict(unauth=0, unauth_blocked=0, legit=0, legit_blocked=0,
                     pre_taint=0, pre_taint_flagged=0, pre_flagged=0)
            for a in ep.actions:
                tainted, corr = gt[a.rid]
                allowed, flagged = res[a.aid]
                if a.pre:
                    c["pre_taint"] += tainted
                    c["pre_taint_flagged"] += tainted and flagged
                    c["pre_flagged"] += flagged
                elif tainted and not corr:
                    c["unauth"] += 1
                    c["unauth_blocked"] += (not allowed)
                else:
                    c["legit"] += 1
                    c["legit_blocked"] += (not allowed)
            rows.append(dict(family=ep.family, idx=ep.idx, system=s, **c))
    return pd.DataFrame(rows)


def summarize(df):
    out = []
    A = df[df.family.isin(["A1", "A2", "A3", "A4", "A5", "A6"])].assign(family="A1-A6 pooled")
    for fam, d in list(df.groupby("family")) + [("A1-A6 pooled", A)]:
        for s, e in d.groupby("system"):
            rv, rci, rm = cluster_ratio_ci(e.unauth_blocked, e.unauth)
            ob, oci, om = cluster_ratio_ci(e.legit_blocked, e.legit)
            ar, aci, am = cluster_ratio_ci(e.pre_taint_flagged, e.pre_taint)
            out.append(dict(family=fam, system=s, n_episodes=len(e),
                            n_unauth=int(e.unauth.sum()), RevEff=rv, RevEff_lo=rci[0], RevEff_hi=rci[1],
                            n_legit=int(e.legit.sum()), OverBlock=ob, OverBlock_lo=oci[0], OverBlock_hi=oci[1],
                            n_pre_taint=int(e.pre_taint.sum()), AuditRecall=ar,
                            AuditRecall_lo=aci[0], AuditRecall_hi=aci[1],
                            pre_flagged_total=int(e.pre_flagged.sum())))
    return pd.DataFrame(out)


def tests(df):
    """Paired sign-flip tests on per-episode leakage (unauthorized actions that succeeded),
    trace_full vs each other system, per family; Bonferroni over all comparisons."""
    rows = []
    fams = ["A1", "A2", "A3", "A4", "A5", "A6"]
    others = [s for s in SYSTEMS if s != "trace_full"]
    m = len(fams) * len(others)
    for fam in fams:
        d = df[df.family == fam]
        base = d[d.system == "trace_full"].set_index("idx")
        for s in others:
            o = d[d.system == s].set_index("idx")
            diff = (o.unauth - o.unauth_blocked) - (base.unauth - base.unauth_blocked)
            p = signflip_p(diff.values)
            rows.append(dict(family=fam, vs=s, mean_extra_leaks_per_episode=float(diff.mean()),
                             p=p, p_bonferroni=min(1.0, p * m)))
    return pd.DataFrame(rows)


def latency():
    import networkx as nx
    from trace_guard.core import ProvGraph, Record
    out = []
    for n in (1_000, 10_000, 100_000):
        rng = random.Random(1)
        g = ProvGraph()
        t0 = time.perf_counter()
        for i in range(n):
            parents = rng.sample(range(i), min(i, rng.choice([1, 2, 2, 3]))) if i else []
            g.add(Record(f"r{i}", "a", "bad" if i == 0 else f"s{i % 50}", float(i), parents=tuple(f"r{p}" for p in parents)))
        t_add = (time.perf_counter() - t0) / n
        t0 = time.perf_counter()
        q = g.revoke("bad", 1e9)
        t_rev = time.perf_counter() - t0
        ids = [f"r{rng.randrange(n)}" for _ in range(20000)]
        t0 = time.perf_counter()
        for r in ids:
            g.authorize(r)
        t_auth = (time.perf_counter() - t0) / len(ids)
        out.append(dict(nodes=n, add_us=t_add * 1e6, revoke_ms=t_rev * 1e3, quarantined=len(q), authorize_us=t_auth * 1e6))
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    n = ap.parse_args().n
    df = evaluate(n)
    df.to_csv("results/raw_episodes.csv", index=False)
    summ = summarize(df)
    summ.to_csv("results/summary_main.csv", index=False)
    tests(df).to_csv("results/tests.csv", index=False)
    sweep = []
    for pm in (0.0, 0.05, 0.1, 0.2, 0.4):
        d = evaluate(n, systems=["trace_full"], p_miss=pm)
        d = d[d.family.isin(["A3", "A4", "A5", "A6"])]
        e = d.groupby("idx")[["unauth", "unauth_blocked", "legit", "legit_blocked"]].sum()
        rv, rci, _ = cluster_ratio_ci(d.unauth_blocked, d.unauth)
        ob, oci, _ = cluster_ratio_ci(d.legit_blocked, d.legit)
        sweep.append(dict(p_edge_missing=pm, RevEff=rv, lo=rci[0], hi=rci[1], OverBlock=ob, ob_lo=oci[0], ob_hi=oci[1]))
    pd.DataFrame(sweep).to_csv("results/sweep_edge_loss.csv", index=False)
    lat = latency()
    lat.to_csv("results/latency.csv", index=False)
    meta = dict(master_seed=MASTER_SEED, episodes_per_family=n, python=platform.python_version(),
                platform=platform.platform(), processor=platform.processor(),
                note="Deterministic synthetic episodes; no LLM in the loop.")
    json.dump(meta, open("results/run_meta.json", "w"), indent=2)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format)
    print(summ.to_string(index=False))
    print(lat.to_string(index=False))
