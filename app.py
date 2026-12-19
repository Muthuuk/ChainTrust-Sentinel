"""ChainTrust Sentinel - web app (Flask).

Pages: home, detect (compare detectors), trust (assessment), explain
(case notes), roi (business case), guide (user guide), feedback.
JSON endpoints let other agents call the trust assessment.

Run locally:  python app.py   then open http://localhost:5000
On Render:    gunicorn app:app  (see render.yaml)
"""
from __future__ import annotations

import json
import os
import uuid
from collections import OrderedDict

from flask import (Flask, Response, abort, jsonify, redirect, render_template,
                   request, url_for)

from chaintrust import opendata, pipeline, roi, trust
from chaintrust.explain import explain

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024     # uploads up to 30 MB
VERSION = "1.3.0"
SAMPLES = {   # synthetic files laid out like real open datasets, for trying the page
    "wallets": ("sample_wallets_ethereum_layout.csv", "sample_new_wallets_to_score.csv", "region",
                "Sample wallets (Ethereum Fraud layout, synthetic)"),
    "payments": ("sample_payments_ibm_layout.csv", None, None,
                 "Sample payments (IBM AMLworld layout, synthetic)"),
}
RESULTS: "OrderedDict[str, dict]" = OrderedDict()       # last few analyses, kept in memory


def _keep(result: dict) -> str:
    token = uuid.uuid4().hex[:12]
    RESULTS[token] = result
    while len(RESULTS) > 8:
        RESULTS.popitem(last=False)
    return token
# Microsoft Forms answer link (the FEEDBACK_FORM_URL setting on Render overrides it)
FEEDBACK_URL = os.environ.get("FEEDBACK_FORM_URL") or "https://forms.cloud.microsoft/e/vaxQ7hh1j1"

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


@app.route("/datasets")
def datasets():
    return render_template("datasets.html", registry=opendata.REGISTRY, samples=SAMPLES,
                           error=request.args.get("error"))


@app.route("/datasets/run", methods=["POST"])
def datasets_run():
    """Analyse an uploaded open dataset (or a built-in sample)."""
    try:
        sample = request.form.get("sample")
        if sample in SAMPLES:
            train_f, new_f, group, name = SAMPLES[sample]
            folder = os.path.join(app.static_folder, "samples")
            raw = open(os.path.join(folder, train_f), "rb").read()
            raw_new = open(os.path.join(folder, new_f), "rb").read() if new_f else None
        else:
            f = request.files.get("train")
            if not f or not f.filename:
                return redirect(url_for("datasets", error="Please choose a CSV file with labels."))
            raw, name = f.read(), f.filename
            nf = request.files.get("new")
            raw_new = nf.read() if nf and nf.filename else None
            group = request.form.get("group", "").strip() or None
        ds = opendata.load_any(raw, label_col=request.form.get("label", "").strip() or None,
                               group_col=group, name=name)
        new = opendata.load_new(raw_new, ds, "New cases") if raw_new else None
        result = opendata.analyse(ds, new=new)
    except Exception as exc:          # show a plain message instead of a crash page
        return redirect(url_for("datasets", error=str(exc)[:300]))
    return redirect(url_for("datasets_result", token=_keep(result)))


@app.route("/datasets/import", methods=["POST"])
def datasets_import():
    """Show results saved by the Colab notebook (for files too big to upload)."""
    f = request.files.get("results")
    try:
        result = json.loads(f.read().decode("utf-8"))
        assert {"profile", "table", "trust", "best"} <= set(result)
    except Exception:
        return redirect(url_for("datasets", error="That is not a ChainTrust results file (.json)."))
    return redirect(url_for("datasets_result", token=_keep(result)))


@app.route("/datasets/result/<token>")
def datasets_result(token: str):
    r = RESULTS.get(token)
    if r is None:   # results live in memory and are cleared when the free server restarts
        return redirect(url_for("datasets", error="That result has expired (the server restarted). "
                                "Please run the analysis again, or upload the saved results file (.json) in step 3."))
    return render_template("dataset_result.html", r=r, token=token, advice=ADVICE)


@app.route("/datasets/result/<token>.<ext>")
def datasets_download(token: str, ext: str):
    r = RESULTS.get(token)
    if r is None:
        return redirect(url_for("datasets", error="That result has expired (the server restarted). Please run the analysis again."))
    if ext == "csv":
        return Response(opendata.predictions_csv(r), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=chaintrust_predictions.csv"})
    if ext == "json":
        return Response(json.dumps(opendata.to_json(r), indent=1), mimetype="application/json",
                        headers={"Content-Disposition": "attachment; filename=chaintrust_results.json"})
    abort(404)


@app.route("/predict")
def predict_page():
    return render_template("predict.html", p=pipeline.predict_new())


@app.errorhandler(413)
def too_big(_):
    return redirect(url_for("datasets", error="File is over 30 MB. Use the Colab notebook for big files."))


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
