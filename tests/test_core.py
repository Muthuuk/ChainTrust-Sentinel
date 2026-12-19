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


# ---- open datasets and prediction (v1.2.0) --------------------------------
SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "samples")


def _sample(name):
    with open(os.path.join(SAMPLES, name), "rb") as fh:
        return fh.read()


def test_open_wallet_table_compares_assesses_and_predicts():
    from chaintrust import opendata
    ds = opendata.load_any(_sample("sample_wallets_ethereum_layout.csv"), group_col="region")
    assert "Unique Received From Addresses" in ds["features"]      # not mistaken for an ID
    assert "Address" not in ds["features"]
    new = opendata.load_new(_sample("sample_new_wallets_to_score.csv"), ds)
    r = opendata.analyse(ds, new=new)
    assert r["predictions"]["source"] == "new file" and r["predictions"]["check"]["pr_auc"] > 0.15
    assert "fpr_ratio" in r["evidence"][r["best"]]                  # fairness ran on the group column
    assert any("Drift" in m for m in r["missing_evidence"])         # no time column -> reported, not guessed


def test_open_payments_build_graph_and_honest_splits():
    from chaintrust import opendata
    r = opendata.analyse(opendata.load_any(_sample("sample_payments_ibm_layout.csv")))
    assert r["profile"]["has_graph"] and "graph" in r["models"]
    assert {"random", "later time"} <= set(r["splits"])
    assert r["predictions"]["top"][0]["score"] >= r["predictions"]["top"][-1]["score"]


def test_missing_trust_evidence_is_left_out():
    ev = {"worst_pr_auc": 0.7, "split_drop": 0.05}
    a = trust.auto_scores(ev)
    assert a["fairness"] is None and a["validation"] == 4
    assert trust.assess(ev, {})["gate"] == "Do not deploy"


def test_predict_new_network_beats_chance():
    p = pipeline.predict_new()
    assert p["pr_auc"] > 3 * p["illicit"] / p["wallets"]


def test_dataset_pages():
    from app import app
    c = app.test_client()
    assert c.get("/datasets").status_code == 200
    r = c.post("/datasets/run", data={"sample": "payments"})
    assert r.status_code == 302 and "/datasets/result/" in r.location
    page = c.get(r.location)
    assert page.status_code == 200 and b"Predictions for new cases" in page.data
    assert c.get(r.location + ".csv").data.startswith(b"rank,id,risk_score")
    js = c.get(r.location + ".json").data
    import io
    back = c.post("/datasets/import", data={"results": (io.BytesIO(js), "r.json")})
    assert c.get(back.location).status_code == 200
    assert c.get("/predict").status_code == 200


# ---- live public-chain data (v1.3.0) -----------------------------------------
OFAC_SNIPPET = """0x098B716B8Aaf21512996dC57EB0615e2383E2f96
0x8589427373D6D84E98730D7795D8f6f8731FDA16
not-an-address
0x722122dF12D4e14e13Ac3b6895a86e84145b6967"""


def test_sanctions_list_parsing_and_sql():
    from chaintrust import livechain as lc
    eth = lc.ofac_addresses("ethereum", OFAC_SNIPPET)
    assert len(eth) == 3 and all(a == a.lower() for a in eth)
    q = lc.build_sql("ethereum", eth, "2022-08-01", "2022-08-31")
    assert "crypto_ethereum.transactions" in q and eth[0] in q
    import pytest
    with pytest.raises(ValueError):
        lc.build_sql("ethereum", eth, "2022-08-01'; --", "2022-08-31")


def test_live_payments_are_labelled_and_predicted():
    import numpy as np, pandas as pd
    from chaintrust import data, livechain as lc, opendata
    acc, tx = data.generate(seed=21)
    rng = np.random.default_rng(5)
    addr = np.array([f"0x{i:040x}" for i in range(len(acc))])
    listed = list(addr[rng.choice(np.where(acc.label == 1)[0], 40, replace=False)])
    raw = pd.DataFrame({"src": addr[tx.src], "dst": addr[tx.dst], "amount": tx.amount / 2500,
                        "timestamp": pd.Timestamp("2022-08-01", tz="UTC") + pd.to_timedelta(tx.t, unit="D")})
    pay = lc.to_payments(raw, listed, "ethereum")
    s = lc.summary(pay)
    assert s["listed_wallets_active"] == 40 and s["wallets_near_listed (to predict)"] > 0
    r = opendata.analyse(opendata.load_any(pay.to_csv(index=False).encode()))
    assert r["profile"]["illicit"] == 40
    assert r["predictions"]["source"] == "unlabelled rows"
    assert r["predictions"]["count"] == s["wallets_near_listed (to predict)"]


def test_expired_result_link_explains_itself():
    from app import app
    r = app.test_client().get("/datasets/result/doesnotexist")
    assert r.status_code == 302 and "expired" in r.location
