import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_dashboard_loads_and_contains_anomaly_row(client):
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "anomaly-row" in html
    # Default dataset (website-traffic) contains the injected spike.
    assert "2026-07-01" in html


def test_dashboard_post_with_controls(client):
    response = client.post("/", data={
        "dataset": "server-latency", "window": "10", "threshold": "3.0",
        "pasted_csv": "",
    })
    assert response.status_code == 200
    assert "2026-10-02 16:00" in response.get_data(as_text=True)


def test_api_returns_anomalies(client):
    response = client.post("/api/analyze", json={
        "values": [100, 101, 99, 100, 102, 100, 101, 99, 100, 101, 500],
        "window": 5, "threshold": 3.0,
    })
    assert response.status_code == 200
    body = response.get_json()
    assert body["summary"]["anomalies"] >= 1
    assert body["points"][-1]["is_anomaly"]


def test_api_rejects_window_of_one(client):
    # window=1 can never flag anything; the API surfaces it as a 400
    # instead of returning a clean-looking empty result
    response = client.post("/api/analyze", json={
        "values": [100, 101, 99, 100, 102, 100, 101, 99, 100, 101, 500],
        "window": 1, "threshold": 3.0,
    })
    assert response.status_code == 400
    assert "window" in response.get_json()["error"]


def test_api_rejects_non_finite_value(client):
    # NaN/inf in the JSON body must be a 400, not a clean-looking run
    # that silently flags nothing.
    response = client.post("/api/analyze", json={
        "values": [100, 101, 99, 100, 102, float("nan"), 100, 101, 500],
        "window": 5, "threshold": 3.0,
    })
    assert response.status_code == 400
    assert "finite" in response.get_json()["error"]


def test_api_rejects_bad_input(client):
    response = client.post("/api/analyze", json={"values": "not a list"})
    assert response.status_code == 400
    response = client.post("/api/analyze", json={})
    assert response.status_code == 400
    # a digit string is iterable, so "500" used to be analyzed as the
    # three points [5.0, 0.0, 0.0] and return 200 instead of 400
    response = client.post("/api/analyze", json={"values": "500"})
    assert response.status_code == 400
    assert "list" in response.get_json()["error"]
    response = client.post("/api/analyze", json={"values": 123})
    assert response.status_code == 400


def test_api_rejects_non_number_elements(client):
    # Numeric strings inside the list used to be silently coerced
    # ("500" -> 500.0) and booleans to 1.0/0.0; both must be a 400.
    # A null used to 400 too, but with a raw Python error message.
    response = client.post("/api/analyze", json={
        "values": ["100", "101", "99", "100", "102", "100", "101", "99",
                   "100", "101", "500"],
        "window": 5, "threshold": 3.0,
    })
    assert response.status_code == 400
    assert "list of numbers" in response.get_json()["error"]
    response = client.post("/api/analyze", json={
        "values": [100, 101, True, 100, 102, 100, 101, 99, 100, 101, 500],
        "window": 5, "threshold": 3.0,
    })
    assert response.status_code == 400
    assert "list of numbers" in response.get_json()["error"]
    response = client.post("/api/analyze", json={
        "values": [100, 101, None, 100, 102, 100, 101, 99, 100, 101, 500],
        "window": 5, "threshold": 3.0,
    })
    assert response.status_code == 400
    assert "list of numbers" in response.get_json()["error"]


def test_api_get_documents_usage(client):
    response = client.get("/api/analyze")
    assert response.status_code == 200
    assert "usage" in response.get_json()


def test_dashboard_rejects_unknown_dataset_name(client):
    # A crafted dataset name must not reach the filesystem: it falls back
    # to the default sample instead of building a path from user input.
    response = client.post("/", data={
        "dataset": "../../../etc/passwd", "window": "20", "threshold": "3.0",
        "pasted_csv": "",
    })
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Unknown dataset" in html
    assert "Website traffic" in html


def test_api_rejects_non_finite_threshold(client):
    # NaN/inf thresholds used to return a confident 200 with 0
    # anomalies — abs(z) >= NaN is always False, so nothing flags
    for bad in (float("nan"), float("inf")):
        response = client.post("/api/analyze", json={
            "values": [100, 101, 99, 100, 102, 100, 101, 99, 100, 101, 500],
            "window": 5, "threshold": bad,
        })
        assert response.status_code == 400
        assert "finite" in response.get_json()["error"]


def test_api_rejects_infinite_window(client):
    # int(float("inf")) raises OverflowError, which used to escape the
    # ValueError/TypeError handler and 500 the API
    response = client.post("/api/analyze", json={
        "values": [100, 101, 99, 100, 102, 100, 101, 99, 100, 101, 500],
        "window": float("inf"), "threshold": 3.0,
    })
    assert response.status_code == 400


def test_dashboard_rejects_nan_threshold(client):
    # a NaN threshold typed into the dashboard form must show the
    # plain-English error, not a 500 or a clean-looking chart
    response = client.post("/", data={
        "dataset": "website-traffic", "window": "20", "threshold": "nan",
        "pasted_csv": "",
    })
    assert response.status_code == 200
    assert "Invalid control value" in response.get_data(as_text=True)


def test_dashboard_reports_bad_value_in_pasted_csv(client):
    # A non-numeric value mid-file is a typo, not a header: the dashboard
    # reports it instead of silently analyzing fewer points.
    response = client.post("/", data={
        "dataset": "website-traffic", "window": "20", "threshold": "3.0",
        "pasted_csv": "2026-01-01,100\n2026-01-02,101\n2026-01-03,abc\n",
    })
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Could not load data" in html
    assert "not a number" in html


def test_dashboard_escapes_timestamp_in_chart(client):
    # Timestamps come straight from pasted CSV and the chart SVG is
    # rendered |safe, so markup in a timestamp used to land verbatim
    # in the page. The spike row below flags as an anomaly, so its
    # timestamp reaches a chart <title>.
    rows = "".join(f"2026-01-{i:02d},100\n" for i in range(1, 11))
    rows += "2026-01-11 <script>alert(1)</script>,500\n"
    response = client.post("/", data={
        "dataset": "website-traffic", "window": "5", "threshold": "3.0",
        "pasted_csv": rows,
    })
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_dashboard_chart_survives_extreme_values(client):
    # The detector accepts large finite values, but the chart's
    # hi - lo overflowed to inf for opposite extremes and every
    # coordinate and gridline label rendered as nan.
    response = client.post("/", data={
        "dataset": "website-traffic", "window": "2", "threshold": "3",
        "pasted_csv": "a,1e308\nb,-1e308\nc,1e308",
    })
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "nan" not in html.lower()


def test_dashboard_chart_survives_flat_extreme_values(client):
    # A flat series at 1e308 made the chart padding round away, so
    # y() divided by a zero span and the dashboard 500ed; flat at
    # 1e-320 overflowed 1/scale to inf and rendered nan coordinates.
    for value in ("1e308", "1e-320"):
        response = client.post("/", data={
            "dataset": "website-traffic", "window": "2", "threshold": "3",
            "pasted_csv": f"a,{value}\nb,{value}\nc,{value}",
        })
        assert response.status_code == 200
        assert "nan" not in response.get_data(as_text=True).lower()
