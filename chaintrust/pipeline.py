"""Run detectors, collect trust evidence and assess each detector.

This is the bridge between the detectors (model.py) and the trust model
(trust.py). For every detector it measures five kinds of evidence:
honest-split accuracy, drift, fairness gap, evasion (camouflage) and
explanation faithfulness, then passes them to trust.assess().
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import data, model, trust

# A typical exchange pilot: most paperwork done, monitoring and
# remittance-user review not yet in place. Used for the demo and paper.
SCENARIO = {"g1": 1, "g2": 1, "g3": 1, "r1": 1, "r2": 0, "c1": 1, "c2": 0,
            "c3": 1, "p1": 1, "p2": 1, "p3": 0, "e1": 0, "s1": 1}

MODEL_LABELS = {"lookup": "Sender lookup (no AI)", "tabular": "Gradient boosting (own behaviour)",
                "sgc": "SGC graph network", "sgc_gb": "SGC features + boosting"}


def _camouflage(acc, tx, targets, seed=1, k=6):
    """Evasion test: each target wallet adds k ordinary-looking payments."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in targets:
        for _ in range(k):
            other = int(rng.integers(0, len(acc)))
            amt = float(np.round(rng.lognormal(6.0, 1.6), 2))
            t = int(rng.integers(1, data.T_MAX + 1))
            rows.append((other, int(a), t, amt, 0) if rng.random() < 0.5 else (int(a), other, t, amt, 0))
    return pd.concat([tx, pd.DataFrame(rows, columns=tx.columns)], ignore_index=True)


def _feature_groups(n_base: int, width: int) -> list[list[int]]:
    """Columns belonging to each base feature (one per propagation hop)."""
    return [[j for j in range(width) if j % n_base == i] for i in range(n_base)]


def _faithfulness(name, mdl, feats, tr, te, flagged, y_te, rng, y_all):
    """Score drop when cited reasons are removed vs random features removed."""
    nb = len(model.FEATURES)
    groups = _feature_groups(nb, feats.shape[1])
    mu = feats[tr].mean(0)
    rows = te[flagged & (y_te == 1)]
    if len(rows) == 0:
        return 1.0
    base = mdl.predict_proba(feats[rows])[:, 1]
    if name == "sgc":   # per-account reasons from the linear model
        sc, lr = mdl.named_steps["standardscaler"], mdl.named_steps["logisticregression"]
        contrib = sc.transform(feats[rows]) * lr.coef_[0]
        g_contrib = np.stack([contrib[:, g].sum(1) for g in groups], 1)
        top = np.argsort(-g_contrib, 1)[:, :3]
    else:               # global reasons from permutation importance
        sub = np.random.default_rng(0).choice(tr, min(3000, len(tr)), replace=False)
        imp = permutation_importance(mdl, feats[sub], y_all[sub], n_repeats=3,
                                     random_state=0, scoring="average_precision").importances_mean
        g_imp = np.array([imp[g].sum() for g in groups])
        top = np.tile(np.argsort(-g_imp)[:3], (len(rows), 1))

    def drop(choice):
        x = feats[rows].copy()
        for i, gs in enumerate(choice):
            for g in gs:
                x[i, groups[g]] = mu[groups[g]]
        return np.mean(base - mdl.predict_proba(x)[:, 1])

    rand = np.stack([rng.choice(nb, 3, replace=False) for _ in rows])
    return float(drop(top) / max(1e-6, drop(rand)))


@lru_cache(maxsize=2)
def collect_evidence(seed: int = 7) -> dict:
    """Evidence for every detector. Cached because it takes a few seconds."""
    acc, tx = data.generate(seed=seed)
    res = model.evaluate(acc, tx)
    tab, store, y = res["table"], res["store"], res["y"]
    region = acc["region"].to_numpy()
    rng = np.random.default_rng(0)
    out = {}
    for name in ["lookup", "tabular", "sgc", "sgc_gb"]:
        m = tab[tab.model == name].set_index("split")
        r_pr, r_rec = m.at["random", "pr_auc"], m.at["random", "recall_at_budget"]
        worst = min(m.at["sender", "pr_auc"], m.at["temporal", "pr_auc"])
        st = store[("random", name)]
        te, flagged = st["test"], st["flagged"]
        y_te = y[te]
        # fairness: false-positive rate in remittance region vs the rest
        neg = y_te == 0
        r2 = region[te] == 2
        fpr2 = flagged[neg & r2].mean() if (neg & r2).any() else 0
        fpr0 = flagged[neg & ~r2].mean() if (neg & ~r2).any() else 1e-6
        # evasion: camouflage the caught launderers, re-score them
        caught = te[flagged & (y_te == 1)]
        if name == "lookup":
            evasion_drop = 1.0      # a fresh funding wallet defeats a lookup
            faith = 4.0             # its one reason (the funder) is faithful
        else:
            tx2 = _camouflage(acc, tx, caught)
            X2 = model.account_features(acc, tx2).to_numpy()
            feats2 = X2 if name == "tabular" else model.propagate(X2, tx2, len(acc))
            feats = res["X"] if name == "tabular" else res["Xg"]
            thresh = np.sort(st["scores"])[-max(1, int(len(te) * 0.10))]
            still = (st["model"].predict_proba(feats2[caught])[:, 1] >= thresh).mean()
            evasion_drop = float(1 - still)
            tr = model.splits(acc, res["sender"])["random"][0]
            faith = _faithfulness(name, st["model"], feats, tr, te, flagged, y_te, rng, y)
        out[name] = {
            "label": MODEL_LABELS[name],
            "metrics": m.reset_index().to_dict("records"),
            "random_pr_auc": float(r_pr), "worst_pr_auc": float(worst),
            "split_drop": float(max(0.0, (r_pr - worst) / r_pr)),
            "drift_drop": float(max(0.0, (r_rec - m.at["temporal", "recall_at_budget"]) / max(r_rec, 1e-6))),
            "fpr_ratio": float(fpr2 / max(fpr0, 1e-6)), "fpr_region2": float(fpr2),
            "fpr_other": float(fpr0), "evasion_drop": evasion_drop,
            "faithfulness": float(faith),
        }
    return {"evidence": out, "table": tab, "accounts": acc, "tx": tx, "res": res}


def assess_all(answers: dict | None = None, seed: int = 7) -> dict:
    """Trust profile for each detector under the given checklist answers."""
    ev = collect_evidence(seed)["evidence"]
    answers = SCENARIO if answers is None else answers
    return {k: {**v, "trust": trust.assess(v, answers)} for k, v in ev.items()}


REMEDIATED = {**SCENARIO, "r2": 1, "c2": 1, "p3": 1, "e1": 1}


def remediate(name: str = "sgc", seed: int = 7) -> dict:
    """Apply two fixes the trust model recommends and re-assess.

    1. Fair alert allocation: each region receives alerts in proportion to
       its size, ranked by the detector's own score (post-processing).
    2. Organisational fixes: drift monitoring, ISO/EU AI Act mapping,
       privacy-preserving sharing and a review route for flagged users.
    """
    bundle = collect_evidence(seed)
    ev = dict(bundle["evidence"][name])
    st = bundle["res"]["store"][("random", name)]
    y, region = bundle["res"]["y"], bundle["accounts"]["region"].to_numpy()
    te, s = st["test"], st["scores"]
    r2 = region[te] == 2
    k = max(1, int(len(te) * 0.10))
    k2 = int(round(k * r2.mean()))
    flagged = np.zeros(len(te), bool)
    for mask, kk in ((r2, k2), (~r2, k - k2)):
        idx = np.where(mask)[0]
        flagged[idx[np.argsort(-s[idx])[:kk]]] = True
    y_te = y[te]
    neg = y_te == 0
    fpr2, fpr0 = flagged[neg & r2].mean(), flagged[neg & ~r2].mean()
    ev.update({"fpr_ratio": float(fpr2 / max(fpr0, 1e-6)), "fpr_region2": float(fpr2),
               "fpr_other": float(fpr0),
               "recall_after_fix": float(flagged[y_te == 1].mean()),
               "recall_before_fix": float(st["flagged"][y_te == 1].mean())})
    return {**ev, "trust": trust.assess(ev, REMEDIATED)}


@lru_cache(maxsize=2)
def predict_new(train_seed: int = 7, new_seed: int = 2027, budget: float = 0.10) -> dict:
    """Train the graph detector on one network, then predict a brand-new one.

    The new network is generated with a different seed, so every wallet, ring
    and payment is unseen. The hidden truth is used only afterwards, to show
    how good the predictions were.
    """
    from sklearn.metrics import average_precision_score
    acc, tx = data.generate(seed=train_seed)
    X = model.account_features(acc, tx).to_numpy()
    mdl = model.build_models(0)["sgc"].fit(model.propagate(X, tx, len(acc)), acc["label"])
    acc2, tx2 = data.generate(seed=new_seed)
    X2 = model.account_features(acc2, tx2).to_numpy()
    s = mdl.predict_proba(model.propagate(X2, tx2, len(acc2)))[:, 1]
    y2 = acc2["label"].to_numpy()
    rec, flagged = model.recall_at_budget(y2, s, budget)
    order = np.argsort(-s)
    typ = acc2["typology"].to_numpy()
    by_type = []
    for t in sorted(set(typ[y2 == 1])):
        m = (typ == t) & (y2 == 1)
        by_type.append({"typology": t.replace("_", " "), "wallets": int(m.sum()),
                        "caught": round(float(flagged[m].mean()), 3)})
    top = [{"account": int(i), "score": round(float(s[i]), 3), "truth": int(y2[i]),
            "typology": typ[i].replace("_", " "), "region": int(acc2["region"].iat[i])}
           for i in order[:20]]
    return {"wallets": len(acc2), "payments": len(tx2), "illicit": int(y2.sum()),
            "pr_auc": round(float(average_precision_score(y2, s)), 3),
            "recall": round(rec, 3), "reviewed": int(flagged.sum()),
            "hits_in_top20": int(sum(r["truth"] for r in top)), "top": top, "by_type": by_type}
