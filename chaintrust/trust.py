"""Integrated AI Trust Assessment Model (V-EGRCSPbyD) for AML detectors.

Seven trust dimensions are checked across the phases of the V-model
software life cycle: Validation, Ethics, Governance, Risk, Compliance,
Security and Privacy "by Design". Each dimension is scored 0-4:
    0 absent, 1 weak, 2 partial, 3 good, 4 strong.

Scores come from two kinds of evidence:
  * automatic tests run on the detector (honest splits, fairness gap,
    evasion test, explanation faithfulness, drift), and
  * checklist answers about the organisation (sign-off, audit log, DPIA...).

The gate turns the profile into a decision an organisation can act on:
    Deploy                      every dimension >= 3
    Pilot with conditions       every dimension >= 2
    Do not deploy               any dimension  <  2
"""
from __future__ import annotations

DIMENSIONS = ["Validation", "Ethics", "Governance", "Risk",
              "Compliance", "Security", "Privacy"]

PHASES = ["Requirements", "Design", "Build", "Verification",
          "Validation", "Deployment", "Monitoring"]

# Checklist questions: (id, dimension, V-model phase, plain-language question)
CHECKLIST = [
    ("g1", "Governance", "Deployment", "A named model owner is accountable for the detector."),
    ("g2", "Governance", "Deployment", "A human analyst reviews and signs every report before filing."),
    ("g3", "Governance", "Deployment", "Every alert, explanation and decision is kept in an audit log."),
    ("r1", "Risk", "Requirements", "Money-laundering risks are assessed with a risk-based approach (FATF)."),
    ("r2", "Risk", "Monitoring", "Performance and drift are monitored with a re-test schedule."),
    ("c1", "Compliance", "Requirements", "Duties are mapped to FATF Recommendation 15/16 and local AML rules."),
    ("c2", "Compliance", "Requirements", "The AI system is mapped to ISO/IEC 42001 and the EU AI Act where relevant."),
    ("c3", "Compliance", "Deployment", "Suspicious activity reports follow the regulator's required format."),
    ("p1", "Privacy", "Requirements", "A data protection impact assessment (DPIA) is complete."),
    ("p2", "Privacy", "Build", "Inputs use on-chain behaviour only; no names, IDs or protected traits."),
    ("p3", "Privacy", "Design", "Any sharing with other firms uses privacy-preserving methods."),
    ("e1", "Ethics", "Design", "Users who may be wrongly flagged (e.g. remittance users) have a review route."),
    ("s1", "Security", "Design", "The model and its data are protected from tampering and theft."),
]

# Which V-model phase each automatic test belongs to
AUTO_PHASE = {"validation": "Verification", "fairness": "Validation",
              "evasion": "Validation", "explanation": "Design", "drift": "Monitoring"}


def _band(value: float, cuts: list[float], higher_is_better: bool = True) -> int:
    """Map a number to 0-4 using four cut points."""
    if higher_is_better:
        return sum(value >= c for c in cuts)
    return sum(value <= c for c in cuts)


def auto_scores(ev: dict) -> dict:
    """Score the automatic evidence. ``ev`` comes from pipeline.collect_evidence.

    On open datasets some tests cannot run (no group column, no time column).
    A missing test scores None: it is left out of the average, never guessed.
    """
    def has(*keys):
        return all(ev.get(k) is not None for k in keys)
    full = {
        # worst honest-split PR-AUC, and how far it falls from the random split
        "validation": min(_band(ev["worst_pr_auc"], [0.15, 0.30, 0.45, 0.60]),
                          _band(ev["split_drop"], [0.5, 0.35, 0.2, 0.1], False)),
        # false-positive rate ratio: remittance region vs others
        "fairness": _band(ev["fpr_ratio"], [3.0, 2.0, 1.5, 1.25], False),
        # share of caught launderers lost after a camouflage (evasion) attack
        "evasion": _band(ev["evasion_drop"], [0.5, 0.35, 0.2, 0.1], False),
        # how much the score falls when the cited reasons are removed,
        # compared with removing random features (higher = more faithful)
        "explanation": _band(ev["faithfulness"], [1.0, 1.5, 2.0, 3.0]),
        # recall lost when tested on later, unseen behaviour
        "drift": _band(ev["drift_drop"], [0.5, 0.35, 0.2, 0.1], False),
    } if has("worst_pr_auc", "split_drop", "fpr_ratio", "evasion_drop", "faithfulness", "drift_drop") else None
    if full is not None:
        return full
    return {
        "validation": min(_band(ev["worst_pr_auc"], [0.15, 0.30, 0.45, 0.60]),
                          _band(ev["split_drop"], [0.5, 0.35, 0.2, 0.1], False)),
        "fairness": _band(ev["fpr_ratio"], [3.0, 2.0, 1.5, 1.25], False) if has("fpr_ratio") else None,
        "evasion": _band(ev["evasion_drop"], [0.5, 0.35, 0.2, 0.1], False) if has("evasion_drop") else None,
        "explanation": _band(ev["faithfulness"], [1.0, 1.5, 2.0, 3.0]) if has("faithfulness") else None,
        "drift": _band(ev["drift_drop"], [0.5, 0.35, 0.2, 0.1], False) if has("drift_drop") else None,
    }


def assess(ev: dict, answers: dict) -> dict:
    """Combine automatic and checklist evidence into the trust profile."""
    a = auto_scores(ev)

    def checklist(dim):
        items = [q for q in CHECKLIST if q[1] == dim]
        if not items:
            return None
        return 4 * sum(bool(answers.get(q[0])) for q in items) / len(items)

    def mean(*xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 2) if xs else 0.0

    dims = {
        "Validation": mean(a["validation"]),
        "Ethics": mean(a["fairness"], checklist("Ethics")),
        "Governance": mean(checklist("Governance"), a["explanation"]),
        "Risk": mean(checklist("Risk"), a["drift"]),
        "Compliance": mean(checklist("Compliance")),
        "Security": mean(a["evasion"], checklist("Security")),
        "Privacy": mean(checklist("Privacy")),
    }
    low = min(dims.values())
    gate = ("Deploy" if low >= 3 else "Pilot with conditions" if low >= 2
            else "Do not deploy")
    index = round(25 * sum(dims.values()) / len(dims), 1)

    # Phase heat map: average of every score that belongs to each phase
    phase = {p: [] for p in PHASES}
    for k, p in AUTO_PHASE.items():
        if a[k] is not None:
            phase[p].append(a[k])
    for qid, _, p, _ in CHECKLIST:
        phase[p].append(4.0 if answers.get(qid) else 0.0)
    phase = {p: (round(sum(v) / len(v), 2) if v else None) for p, v in phase.items()}

    weakest = sorted(dims, key=dims.get)[:2]
    return {"dimensions": dims, "auto": a, "gate": gate, "trust_index": index,
            "phases": phase, "weakest": weakest}
