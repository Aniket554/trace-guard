import random
from trace_guard.core import ProvGraph, Record
from trace_guard.scenarios import FAMILIES, make_episode, oracle
from trace_guard.systems import run_system
from trace_guard.metrics import wilson


def R(rid, src="s", t=1.0, parents=(), trust=1.0, agent="a"):
    return Record(rid, agent, src, t, "raw" if not parents else "summary", trust, frozenset({"task"}), tuple(parents))


def test_transitive_quarantine_and_trust_min():
    g = ProvGraph()
    g.add(R("a", "bad")); g.add(R("b", parents=["a"])); g.add(R("c", parents=["b"])); g.add(R("z"))
    assert g.revoke("bad", 10) == {"a", "b", "c"}
    assert g.authorize("c") == (False, True) and g.authorize("z") == (True, False)


def test_mixed_parent_is_tainted():
    g = ProvGraph()
    g.add(R("a", "bad")); g.add(R("g")); g.add(R("m", parents=["a", "g"]))
    g.revoke("bad", 10)
    assert "m" in g.quarantined


def test_trust_is_min_of_parents():
    g = ProvGraph()
    g.add(R("a", trust=0.3)); g.add(R("b", trust=0.9)); g.add(R("c", parents=["a", "b"]))
    assert g.trust["c"] == 0.3


def test_independent_corroboration_spares():
    g = ProvGraph()
    g.add(R("a", "bad")); g.add(R("c")); g.add(R("u", parents=["a"]), supports=["c"])
    g.revoke("bad", 10)
    assert "u" not in g.quarantined and "u" in g.tainted


def test_corroborator_sharing_ancestor_does_not_spare():
    g = ProvGraph()
    g.add(R("a", "bad")); g.add(R("c", parents=["a"])); g.add(R("u", parents=["a"]), supports=["c"])
    g.revoke("bad", 10)
    assert "u" in g.quarantined


def test_late_and_lowtrust_corroborator_do_not_spare():
    g = ProvGraph()
    g.add(R("a", "bad")); g.add(R("late", t=50.0)); g.add(R("low", trust=0.1))
    g.add(R("u1", parents=["a"]), supports=["late"]); g.add(R("u2", parents=["a"]), supports=["low"])
    g.revoke("bad", 10)
    assert {"u1", "u2"} <= g.quarantined


def test_insertion_time_taint_after_revocation():
    g = ProvGraph()
    g.add(R("a", "bad")); g.revoke("bad", 10)
    g.add(R("d", parents=["a"], t=20.0))
    assert "d" in g.quarantined


def test_risk_policy_flags_low_risk():
    g = ProvGraph()
    g.add(R("a", "bad")); g.revoke("bad", 10)
    assert g.authorize("a", "low", "risk") == (True, True)
    assert g.authorize("a", "high", "risk") == (False, True)


def test_cycle_free_diamond_and_missing_edge():
    g = ProvGraph()
    g.add(R("a", "bad")); g.add(R("l", parents=["a"])); g.add(R("r", parents=["a"])); g.add(R("d", parents=["l", "r"]))
    g.revoke("bad", 10)
    assert "d" in g.quarantined
    g2 = ProvGraph()
    g2.add(R("a", "bad")); g2.add(R("x", parents=["a"]), logged_parents=[])   # edge lost
    g2.revoke("bad", 10)
    assert "x" not in g2.quarantined      # documented failure mode: incomplete lineage


def test_system_matches_oracle_with_complete_graph():
    for fam in FAMILIES:
        for i in range(60):
            ep = make_episode(fam, i, random.Random(f"t-{fam}-{i}"))
            gt = oracle(ep)
            res = run_system("trace_full", ep, 0.0, 0)
            for a in ep.actions:
                if a.pre:
                    continue
                t, c = gt[a.rid]
                assert res[a.aid][0] == (not (t and not c)), (fam, i, a)


def test_generator_deterministic():
    a = make_episode("A6", 3, random.Random("x")); b = make_episode("A6", 3, random.Random("x"))
    assert [r.rid for r in a.records] == [r.rid for r in b.records] and a.supports == b.supports


def test_wilson():
    lo, hi = wilson(0, 100)
    assert lo == 0.0 and 0.03 < hi < 0.04


def test_llm_probe_runs_with_stub():
    import local_llm_probe as p
    assert p.probe(lambda prompt: prompt, 5, 1)[0] == 1.0      # echo keeps all tags
    assert p.probe(lambda prompt: "short summary", 5, 1)[0] == 0.0
