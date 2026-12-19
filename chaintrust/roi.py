"""Return on investment (ROI) calculator for introducing a trusted detector.

All money values are inputs. The defaults are ILLUSTRATIVE assumptions for a
mid-sized exchange, not measured figures: change them to your own numbers.

Saving comes from analysts reviewing fewer false alerts for the same number
of true cases found, plus avoided cost from a lower chance of a regulatory
penalty. Costs are the build, the trust assessment and yearly running.
"""
from __future__ import annotations

DEFAULTS = {
    "alerts_per_year": 60000,          # alerts the current rules raise
    "minutes_per_alert": 20,           # analyst review time per alert
    "analyst_cost_per_hour": 45.0,     # fully loaded, GBP
    "current_precision": 0.05,         # share of current alerts that are real
    "new_precision": 0.15,             # share with the new detector (same true cases)
    "build_cost": 120000.0,            # data, model, integration
    "trust_assessment_cost": 15000.0,  # V-EGRCSPbyD assessment and fixes
    "running_cost_per_year": 40000.0,  # hosting, monitoring, re-testing
    "penalty_exposure": 500000.0,      # possible regulatory penalty
    "penalty_risk_reduction": 0.05,    # fall in yearly probability of that penalty
    "years": 3,
}


def compute(p: dict | None = None) -> dict:
    p = {**DEFAULTS, **(p or {})}
    true_cases = p["alerts_per_year"] * p["current_precision"]
    new_alerts = true_cases / max(p["new_precision"], 1e-6)
    hours_saved = (p["alerts_per_year"] - new_alerts) * p["minutes_per_alert"] / 60
    labour_saving = hours_saved * p["analyst_cost_per_hour"]
    risk_saving = p["penalty_exposure"] * p["penalty_risk_reduction"]
    yearly_benefit = labour_saving + risk_saving
    upfront = p["build_cost"] + p["trust_assessment_cost"]
    net_yearly = yearly_benefit - p["running_cost_per_year"]
    total_net = net_yearly * p["years"] - upfront
    return {
        "inputs": p,
        "alerts_after": round(new_alerts),
        "analyst_hours_saved": round(hours_saved),
        "labour_saving": round(labour_saving),
        "risk_saving": round(risk_saving),
        "yearly_benefit": round(yearly_benefit),
        "upfront_cost": round(upfront),
        "net_yearly": round(net_yearly),
        "payback_months": round(12 * upfront / net_yearly, 1) if net_yearly > 0 else None,
        "roi_percent": round(100 * total_net / (upfront + p["running_cost_per_year"] * p["years"]), 1),
    }
