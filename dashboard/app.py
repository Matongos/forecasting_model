from __future__ import annotations

import csv
import io

from flask import Flask, Response, render_template

# Use real pipeline outputs instead of demo data so the UI reflects actual results.
from real_data import build_dashboard_data, build_drift_data, build_reports_data

app = Flask(__name__)


@app.route("/")
def dashboard() -> str:
    data = build_dashboard_data()
    return render_template(
        "dashboard.html",
        page_title="Dashboard",
        active_page="dashboard",
        **data,
    )


@app.route("/reports")
def reports() -> str:
    data = build_reports_data()
    return render_template(
        "reports.html",
        page_title="Reports",
        active_page="reports",
        **data,
    )


@app.route("/drift")
def drift() -> str:
    data = build_drift_data()
    return render_template(
        "drift.html",
        page_title="Drift Monitoring",
        active_page="drift",
        **data,
    )


@app.route("/download/predictions.csv")
def download_predictions() -> Response:
    data = build_dashboard_data()
    rows = data["predictions_csv"]
    return _csv_response(rows, ["date", "predicted", "lower", "upper"], "predictions.csv")


@app.route("/download/metrics.csv")
def download_metrics() -> Response:
    data = build_dashboard_data()
    rows = data["metrics_csv"]
    return _csv_response(rows, ["metric", "value"], "metrics.csv")


def _csv_response(rows: list[dict], headers: list[str], filename: str) -> Response:
    """Create a CSV file response from a list of dictionaries."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=headers)
    writer.writeheader()
    writer.writerows(rows)

    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


if __name__ == "__main__":
    # Debug mode is useful for the standalone demo front-end.
    app.run(debug=True)
