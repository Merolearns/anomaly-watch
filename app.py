"""Anomaly Watch: a time-series anomaly detection dashboard.

Pick a sample dataset or paste your own CSV, tune the rolling window and
z-score threshold, and see anomalies plotted on a chart. Everything runs
in memory; nothing is stored.
"""

from flask import Flask, jsonify, render_template, request
import html
import math

from datasets import SAMPLE_DATASETS, load_sample, parse_pasted_csv
from detector import detect, summarize

app = Flask(__name__)

DEFAULT_DATASET = "website-traffic"
DEFAULT_WINDOW = 20
DEFAULT_THRESHOLD = 3.0


def build_chart(timestamps, results, width=900, height=320):
    """Render an SVG line chart: values, rolling-mean line, anomaly dots."""
    pad_left, pad_right, pad_top, pad_bottom = 60, 20, 20, 30
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    values = [r["value"] for r in results]
    # Work in scaled units: hi - lo overflows to inf for opposite
    # extremes (1e308 to -1e308), which the detector accepts, and
    # every coordinate and label would come out nan.
    scale = max(abs(min(values)), abs(max(values))) or 1.0
    lo = min(values) / scale
    hi = max(values) / scale
    span = hi - lo or 1.0 / scale
    if not math.isfinite(span):
        # Flat series at a tiny scale (1e-320): 1/scale overflowed.
        span = 1.0
    lo -= span * 0.05
    hi += span * 0.05
    span = hi - lo
    if span == 0:
        # Flat series at a huge scale (1e308): the padding rounded
        # away against lo == hi == 1.0, leaving nothing to divide by.
        lo -= 0.5
        hi += 0.5
        span = 1.0

    def x(i):
        if len(results) <= 1:
            return pad_left
        return pad_left + plot_w * i / (len(results) - 1)

    def y(v):
        return pad_top + plot_h * (1 - (v / scale - lo) / span)

    value_points = " ".join(f"{x(r['index']):.1f},{y(r['value']):.1f}" for r in results)
    mean_points = " ".join(
        f"{x(r['index']):.1f},{y(r['mean']):.1f}"
        for r in results if r["mean"] is not None
    )
    dots = "".join(
        f'<circle cx="{x(r["index"]):.1f}" cy="{y(r["value"]):.1f}" r="5" '
        # Timestamps come from pasted CSV and the chart is rendered |safe,
        # so escape them: raw markup here would land verbatim in the page.
        f'class="anomaly-dot"><title>{html.escape(str(timestamps[r["index"]]))}: {r["value"]}</title></circle>'
        for r in results if r["is_anomaly"]
    )
    # A few y-axis gridlines with labels.
    grid = ""
    for frac in (0, 0.5, 1.0):
        gy = pad_top + plot_h * frac
        label = (hi - span * frac) * scale
        grid += (
            f'<line x1="{pad_left}" x2="{width - pad_right}" y1="{gy:.1f}" y2="{gy:.1f}" '
            f'class="gridline"/>'
            f'<text x="{pad_left - 8}" y="{gy + 4:.1f}" class="axis-label" '
            f'text-anchor="end">{label:,.0f}</text>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" '
        f'aria-label="Time series chart with anomalies highlighted">'
        f"{grid}"
        f'<polyline points="{mean_points}" class="mean-line"/>'
        f'<polyline points="{value_points}" class="value-line"/>'
        f"{dots}</svg>"
    )


def analyze(timestamps, values, window, threshold):
    results = detect(values, window, threshold)
    stats = summarize(results)
    anomalies = []
    for r in results:
        if r["is_anomaly"]:
            anomalies.append({
                "timestamp": timestamps[r["index"]],
                "value": r["value"],
                "mean": round(r["mean"], 2),
                "deviation": round(r["value"] - r["mean"], 2),
                "z": round(r["z"], 2) if r["z"] is not None else None,
                "direction": r["direction"],
                "severity": r["severity"],
            })
    return results, stats, anomalies


@app.route("/", methods=["GET", "POST"])
def dashboard():
    dataset = DEFAULT_DATASET
    window = DEFAULT_WINDOW
    threshold = DEFAULT_THRESHOLD
    pasted = ""
    error = None
    source_label = SAMPLE_DATASETS[DEFAULT_DATASET]

    if request.method == "POST":
        try:
            window = int(request.form.get("window", DEFAULT_WINDOW))
            threshold = float(request.form.get("threshold", DEFAULT_THRESHOLD))
            if window < 2:
                raise ValueError("window must be at least 2")
            if threshold <= 0:
                raise ValueError("threshold must be positive")
            if not math.isfinite(threshold):
                # detect() rejects it too, but it is called outside
                # this try — without this the page would 500 instead
                # of showing the plain-English error below
                raise ValueError("threshold must be a finite number")
        except ValueError as exc:
            error = f"Invalid control value: {exc}"
            window, threshold = DEFAULT_WINDOW, DEFAULT_THRESHOLD

        pasted = request.form.get("pasted_csv", "").strip()
        dataset = request.form.get("dataset", DEFAULT_DATASET)
        if not pasted and dataset not in SAMPLE_DATASETS:
            # Never build a file path from an unvalidated form value:
            # load_sample joins it onto the samples dir, so a crafted
            # name like "../../secrets" would read outside it.
            error = f"Unknown dataset: {dataset}"
            dataset = DEFAULT_DATASET
        try:
            if pasted:
                timestamps, values = parse_pasted_csv(pasted)
                source_label = "Pasted CSV"
            else:
                timestamps, values = load_sample(dataset)
                source_label = SAMPLE_DATASETS.get(dataset, dataset)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            error = f"Could not load data: {exc}"
            timestamps, values = load_sample(DEFAULT_DATASET)
            dataset = DEFAULT_DATASET
            source_label = SAMPLE_DATASETS[DEFAULT_DATASET]
    else:
        timestamps, values = load_sample(DEFAULT_DATASET)

    results, stats, anomalies = analyze(timestamps, values, window, threshold)
    chart = build_chart(timestamps, results)
    rows = [
        {"timestamp": timestamps[r["index"]], "value": r["value"],
         "mean": round(r["mean"], 2) if r["mean"] is not None else None,
         "z": round(r["z"], 2) if r["z"] is not None else None,
         "is_anomaly": r["is_anomaly"],
         "direction": r["direction"], "severity": r["severity"]}
        for r in results
    ]
    return render_template(
        "index.html",
        datasets=SAMPLE_DATASETS,
        dataset=dataset,
        window=window,
        threshold=threshold,
        pasted_csv=pasted,
        source_label=source_label,
        stats=stats,
        anomalies=anomalies,
        rows=rows,
        chart=chart,
        error=error,
    )


@app.route("/api/analyze", methods=["GET", "POST"])
def api_analyze():
    if request.method == "GET":
        return jsonify({
            "usage": "POST JSON {\"values\": [...], \"window\": 20, \"threshold\": 3.0}",
            "returns": "per-point flags with mean, std, z, direction and severity",
        })
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "values" not in data:
        return jsonify({"error": "JSON body must contain a 'values' list"}), 400
    if not isinstance(data["values"], list):
        # a string is iterable, so without this "500" would be analyzed
        # as the three points [5.0, 0.0, 0.0] and return a confident 200
        return jsonify({"error": "'values' must be a list of numbers"}), 400
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               for v in data["values"]):
        # float() coerces "500" to 500.0 and True to 1.0, so without this
        # a list of strings or booleans would be analyzed as numbers
        # instead of being rejected; a null used to 400 with a raw
        # Python error message instead of this plain-English one
        return jsonify({"error": "'values' must be a list of numbers"}), 400
    try:
        values = [float(v) for v in data["values"]]
        window = int(data.get("window", DEFAULT_WINDOW))
        threshold = float(data.get("threshold", DEFAULT_THRESHOLD))
        results = detect(values, window, threshold)
    except (ValueError, TypeError, OverflowError) as exc:
        # OverflowError: int(float("inf")) for a window of Infinity —
        # without it the API 500s instead of returning a 400
        return jsonify({"error": f"invalid input: {exc}"}), 400
    return jsonify({
        "points": results,
        "summary": summarize(results),
    })


if __name__ == "__main__":
    app.run(debug=True)
