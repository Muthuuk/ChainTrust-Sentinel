"""Tests for ChainTrust Sentinel: data, detectors, trust model, agent, ROI, app."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chaintrust import data, pipeline, roi, trust            # noqa: E402
from chaintrust.explain import explain, template_note       # noqa: E402


def test_data_is_repeatable_and_labelled():
    a1, t1 = data.generate(seed=3)
    a2, t2 = data.generate(seed=3)
    assert a1.equals(a2) and t1.equals(t2)
    assert 0.02 < a1["label"].mean() < 0.12
    assert (a1.loc[a1.label == 1, "typology"] != "none").all()


def test_gate_rules():
    ev = {"worst_pr_auc": 0.7, "split_drop": 0.05, "fpr_ratio": 1.0,
          "evasion_drop": 0.05, "faithfulness": 3.5, "drift_drop": 0.05}
    all_yes = {q[0]: 1 for q in trust.CHECKLIST}
    assert trust.assess(ev, all_yes)["gate"] == "Deploy"
    assert trust.assess(ev, {})["gate"] == "Do not deploy"   # no paperwork


def test_lookup_fails_honest_validation():
    r = pipeline.assess_all()
    assert r["lookup"]["trust"]["dimensions"]["Validation"] < 1
    assert r["lookup"]["worst_pr_auc"] < r["sgc"]["worst_pr_auc"]


def test_remediation_improves_fairness():
    before = pipeline.collect_evidence()["evidence"]["sgc"]["fpr_ratio"]
    after = pipeline.remediate("sgc")
    assert after["fpr_ratio"] < before
    assert after["trust"]["trust_index"] > pipeline.assess_all()["sgc"]["trust"]["trust_index"]


def test_explainer_uses_only_facts():
    b = pipeline.collect_evidence()
    acc = int(b["res"]["store"][("random", "sgc")]["test"][0])
    e = explain(acc, b)
    assert e["writer"] in ("offline template", "LLM (facts-only)")
    assert len(e["facts"]["reasons"]) == 3
    assert "human" in template_note(e["facts"]).lower() or "analyst" in template_note(e["facts"]).lower()


def test_roi_payback_positive_with_defaults():
    r = roi.compute()
    assert r["net_yearly"] > 0 and r["payback_months"] > 0


def test_app_pages_load():
    import app as web
    c = web.app.test_client()
    for path in ["/", "/detect", "/trust", "/trust/fixed", "/explain", "/roi", "/guide", "/feedback", "/healthz"]:
        assert c.get(path).status_code == 200, path
    assert c.post("/api/assess", json={"model": "sgc"}).status_code == 200


def test_home_page_has_tour_video():
    import app as web
    html = web.app.test_client().get("/").get_data(as_text=True)
    assert "tour.mp4" in html and "<video" in html
