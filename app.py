"""ChainTrust Sentinel - web app (Flask).

Pages: home, detect (compare detectors), trust (assessment), explain
(case notes), roi (business case), guide (user guide), feedback.
JSON endpoints let other agents call the trust assessment.

Run locally:  python app.py   then open http://localhost:5000
On Render:    gunicorn app:app  (see render.yaml)
"""
from __future__ import annotations

import os

from flask import Flask, jsonify, redirect, render_template, request, url_for

from chaintrust import pipeline, roi, trust
from chaintrust.explain import explain

app = Flask(__name__)
VERSION = "1.1.0"
FEEDBACK_URL = os.environ.get("FEEDBACK_FORM_URL", "")   # Microsoft Forms link

# Plain-language advice shown for a weak dimension
ADVICE = {
    "Validation": "Re-test on unseen senders and later time periods; report the worst result, not the best.",
    "Ethics": "Compare false alarms across user groups; add a review route for wrongly flagged users; consider fair alert allocation.",
    "Governance": "Name a model owner, keep an audit log, and require analyst sign-off on every report.",
    "Risk": "Set up drift monitoring and a re-test schedule; retrain when new patterns appear.",
    "Compliance": "Map duties to FATF Recommendations 15 and 16, local AML rules, ISO/IEC 42001 and the EU AI Act where relevant.",
    "Security": "Run evasion (camouflage) tests and protect the model and data from tampering.",
    "Privacy": "Complete a DPIA, keep inputs to on-chain behaviour, and use privacy-preserving sharing between firms.",
}


@app.context_processor
def _globals():
    return {"version": VERSION, "feedback_url": FEEDBACK_URL,
            "dims": trust.DIMENSIONS, "phases": trust.PHASES}


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/detect")
def detect():
    ev = pipeline.collect_evidence()["evidence"]
    return render_template("detect.html", ev=ev)


@app.route("/trust", methods=["GET", "POST"])
def trust_page():
    name = request.values.get("model", "sgc")
    if request.method == "POST":
        answers = {q[0]: int(q[0] in request.form) for q in trust.CHECKLIST}
    else:
        answers = dict(pipeline.SCENARIO)
    ev = pipeline.collect_evidence()["evidence"][name]
    result = trust.assess(ev, answers)
    return render_template("trust.html", name=name, ev=ev, r=result, answers=answers,
                           checklist=trust.CHECKLIST, advice=ADVICE,
                           labels=pipeline.MODEL_LABELS)


@app.route("/trust/fixed")
def trust_fixed():
    r = pipeline.remediate("sgc")
    return render_template("fixed.html", ev=r, r=r["trust"], advice=ADVICE)


@app.route("/explain")
def explain_list():
    b = pipeline.collect_evidence()
    st = b["res"]["store"][("random", "sgc")]
    order = st["scores"].argsort()[::-1][:15]
    rows = [{"account": int(st["test"][i]), "score": round(float(st["scores"][i]), 3)} for i in order]
    return render_template("explain_list.html", rows=rows)


@app.route("/explain/<int:account>")
def explain_one(account: int):
    b = pipeline.collect_evidence()
    if not 0 <= account < len(b["accounts"]):
        return redirect(url_for("explain_list"))
    return render_template("explain_one.html", e=explain(account, b))


@app.route("/roi", methods=["GET", "POST"])
def roi_page():
    inputs = {}
    if request.method == "POST":
        for k, v in roi.DEFAULTS.items():
            try:
                inputs[k] = type(v)(request.form.get(k, v))
            except (TypeError, ValueError):
                inputs[k] = v
    return render_template("roi.html", r=roi.compute(inputs))


@app.route("/guide")
def guide():
    return render_template("guide.html")


@app.route("/feedback")
def feedback():
    return render_template("feedback.html")


@app.route("/api/assess", methods=["POST"])
def api_assess():
    """POST {"model": "sgc", "answers": {"g1": 1, ...}} -> trust profile."""
    body = request.get_json(silent=True) or {}
    name = body.get("model", "sgc")
    ev = pipeline.collect_evidence()["evidence"].get(name)
    if ev is None:
        return jsonify({"error": "unknown model"}), 400
    return jsonify(trust.assess(ev, body.get("answers", pipeline.SCENARIO)))


@app.route("/api/explain/<int:account>")
def api_explain(account: int):
    b = pipeline.collect_evidence()
    if not 0 <= account < len(b["accounts"]):
        return jsonify({"error": "unknown account"}), 404
    return jsonify(explain(account, b))


@app.route("/healthz")
def health():
    return {"status": "ok", "version": VERSION}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
