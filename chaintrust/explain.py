"""Explainer agent: turns a flagged wallet into a plain-language case note.

The agent works in two layers:
  1. Evidence layer (always on, no internet): reads the account's own
     behaviour, its neighbourhood and the detector's trust profile, and
     builds a list of facts. Each fact points back to a number.
  2. Language layer (optional): if ANTHROPIC_API_KEY is set, a large
     language model (LLM) rewrites the facts as a short case note. It is
     told to use only those facts, so it cannot invent evidence. Without a
     key, a fixed template writes the note, so the app works offline.

A human analyst must review every note before any report is filed.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import model

# Plain-language reading of each behaviour signal: (above-normal text, unit)
READING = {
    "in_deg": "received payments from unusually many wallets",
    "out_deg": "sent payments to unusually many wallets",
    "in_amt": "received an unusually large total amount",
    "out_amt": "sent an unusually large total amount",
    "balance_ratio": "passed on almost everything it received (a pass-through wallet)",
    "n_counterparties": "dealt with an unusually wide set of counterparties",
    "bridge_share": "moved a large share of its funds across a chain bridge",
    "round_share": "used many round-number amounts",
    "burst": "did most of its activity in a single short window",
    "fan_ratio": "sent to many more wallets than it received from (fan-out)",
}


def _typology(z: dict) -> str:
    """Best-guess laundering pattern from the strongest signals."""
    if z["bridge_share"] > 1.0 and z["balance_ratio"] > 0.5:
        return "chain-hopping (money crosses a bridge, then moves on)"
    if z["fan_ratio"] > 1.0 and z["out_deg"] > 1.0:
        return "fan-out (one source split quickly into many wallets)"
    if z["in_deg"] > 1.0 and z["balance_ratio"] > 0.5:
        return "fan-in or gather-scatter (many sources pooled, then sent on)"
    if z["balance_ratio"] > 0.8:
        return "peel chain or layering (funds passed on in steps)"
    return "no single known pattern; unusual overall behaviour"


def build_facts(account: int, bundle: dict, name: str = "sgc", top_k: int = 3) -> dict:
    """Collect the facts the case note may use. Every fact is traceable."""
    X, y = bundle["res"]["X"], bundle["res"]["y"]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    z = dict(zip(model.FEATURES, (X[account] - mu) / sd))
    reasons = sorted(z.items(), key=lambda kv: -kv[1])[:top_k]
    st = bundle["res"]["store"][("random", name)]
    pos = np.where(st["test"] == account)[0]
    score = float(st["scores"][pos[0]]) if len(pos) else None
    acc = bundle["accounts"]
    ev = bundle["evidence"][name]
    caveats = []
    if acc.at[account, "region"] == 2 and ev["fpr_ratio"] > 1.25:
        caveats.append(f"This detector wrongly flags remittance-region users "
                       f"{ev['fpr_ratio']:.1f} times as often as others; check for "
                       f"legitimate remittance activity first.")
    if ev["drift_drop"] > 0.2:
        caveats.append(f"Detection of newer patterns is weaker (recall falls "
                       f"{ev['drift_drop']:.0%} on later data); absence of an alert is not clearance.")
    return {
        "account": int(account), "chain": str(acc.at[account, "chain"]),
        "region": int(acc.at[account, "region"]),
        "risk_score": None if score is None else round(score, 3),
        "reasons": [{"signal": k, "how_unusual_sd": round(float(v), 1), "meaning": READING[k]}
                    for k, v in reasons],
        "likely_pattern": _typology(z), "caveats": caveats,
        "ground_truth_for_demo_only": int(y[account]),
    }


def template_note(f: dict) -> str:
    """Offline case note written from the facts only."""
    lines = [f"Wallet {f['account']} on chain {f['chain']} "
             f"(risk score {f['risk_score']}) was flagged for review."]
    for r in f["reasons"]:
        lines.append(f"- It {r['meaning']} ({r['how_unusual_sd']} standard deviations above typical).")
    lines.append(f"Likely pattern: {f['likely_pattern']}.")
    for c in f["caveats"]:
        lines.append(f"Caution: {c}")
    lines.append("Analyst action: review the linked transactions and decide; "
                 "this note is not a finding of wrongdoing.")
    return "\n".join(lines)


def llm_note(f: dict) -> str | None:
    """Optional LLM rewrite. Returns None when no key is set or on any error."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import requests
        facts = {k: v for k, v in f.items() if k != "ground_truth_for_demo_only"}
        prompt = ("Write a 120-word case note for an anti-money-laundering analyst. "
                  "Use ONLY these facts; do not add amounts, names or claims that are "
                  "not in them; keep every caution; end by saying a human must decide.\n"
                  + json.dumps(facts))
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=30,
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                   "content-type": "application/json"},
                          json={"model": os.environ.get("LLM_MODEL", "claude-haiku-5-5"),
                                "max_tokens": 400,
                                "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["content"][0]["text"]
    except Exception:
        return None


def explain(account: int, bundle: dict, name: str = "sgc") -> dict:
    facts = build_facts(account, bundle, name)
    note = llm_note(facts)
    return {"facts": facts, "note": note or template_note(facts),
            "writer": "LLM (facts-only)" if note else "offline template"}
