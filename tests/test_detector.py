import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from detector import detect


def test_flat_series_yields_no_anomalies():
    results = detect([10, 10, 10, 10, 10, 10], window=3, threshold=3.0)
    assert not any(r["is_anomaly"] for r in results)


def test_clear_spike_is_flagged():
    values = [100, 101, 99, 100, 102, 100, 101, 99, 100, 101, 500]
    results = detect(values, window=5, threshold=3.0)
    assert results[-1]["is_anomaly"]
    assert results[-1]["direction"] == "spike"


def test_clear_dip_is_flagged():
    values = [100, 101, 99, 100, 102, 100, 101, 99, 100, 101, 10]
    results = detect(values, window=5, threshold=3.0)
    assert results[-1]["is_anomaly"]
    assert results[-1]["direction"] == "dip"


def test_std_zero_flags_only_different_value():
    # Flat baseline, then a different value: flagged.
    results = detect([5, 5, 5, 5, 9], window=4, threshold=3.0)
    assert results[-1]["is_anomaly"]
    assert results[-1]["z"] is None
    # Flat baseline continuing: not flagged.
    results = detect([5, 5, 5, 5, 5], window=4, threshold=3.0)
    assert not any(r["is_anomaly"] for r in results)


def test_non_finite_value_is_rejected():
    # A NaN in the input poisons every baseline after it (mean/std go
    # NaN, so nothing ever flags) while the run still looks clean.
    # Reject it instead of returning a result that quietly missed
    # every anomaly.
    with pytest.raises(ValueError, match="finite"):
        detect([100, 101, 99, 100, 102, float("nan"), 100, 500],
               window=5, threshold=3.0)
    with pytest.raises(ValueError, match="finite"):
        detect([100, 101, 99, 100, 102, float("inf"), 100, 500],
               window=5, threshold=3.0)


def test_non_finite_threshold_is_rejected():
    # NaN/inf slip past `threshold <= 0` (both comparisons are False),
    # then `abs(z) >= threshold` is always False and nothing ever flags
    # while the run looks clean. Reject it instead.
    values = [100, 101, 99, 100, 102, 100, 101, 99, 100, 101, 500]
    with pytest.raises(ValueError, match="finite"):
        detect(values, window=5, threshold=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        detect(values, window=5, threshold=float("inf"))


def test_window_of_one_is_rejected():
    # A window of 1 can never establish a baseline, so it used to return
    # zero anomalies with no complaint. Reject it instead.
    import pytest
    with pytest.raises(ValueError, match="window must be at least 2"):
        detect([10, 11, 10, 11, 10], window=1, threshold=3.0)


def test_window_larger_than_series_handled_gracefully():
    # Window bigger than the series: uses whatever history exists, no crash.
    results = detect([10, 11, 10, 11], window=50, threshold=3.0)
    assert len(results) == 4
    assert not any(r["is_anomaly"] for r in results)


def test_first_points_have_no_baseline():
    results = detect([10, 20, 30, 40], window=5, threshold=3.0)
    assert results[0]["mean"] is None
    assert results[1]["mean"] is None
    assert not results[0]["is_anomaly"]
    assert not results[1]["is_anomaly"]


def test_no_lookahead():
    # The spike at the end must not affect earlier flags.
    before = detect([100, 101, 99, 100, 102, 100], window=5, threshold=3.0)
    after = detect([100, 101, 99, 100, 102, 100, 500], window=5, threshold=3.0)
    assert [r["is_anomaly"] for r in before] == [r["is_anomaly"] for r in after[:6]]


def test_large_finite_values_do_not_overflow():
    # Flat 1e308 baseline then a drop to 0: the naive mean overflowed
    # to inf and z went NaN, so the break was silently missed.
    r = detect([1e308, 1e308, 1e308, 1e308, 0.0], window=4, threshold=3.0)[-1]
    assert r["mean"] == 1e308
    assert r["std"] == 0.0
    assert r["is_anomaly"] and r["direction"] == "dip"
    # Wide-spread history: (v - mean) ** 2 used to raise OverflowError
    # on finite input detect() had already accepted.
    import math
    r = detect([1e200, -1e200, 1e200, -1e200, 5e200], window=4, threshold=3.0)[-1]
    assert math.isfinite(r["mean"]) and math.isfinite(r["std"]) and math.isfinite(r["z"])
    assert r["z"] == 5.0 and r["is_anomaly"]


def test_z_score_does_not_overflow_on_opposite_extremes():
    # value - mean is 2e308 here, past the float max, so the naive
    # numerator overflowed to inf and flagged the point at any
    # threshold. The true z is (1e308 - -1e308) / 5e307 = 4.0.
    r = detect([-1.5e308, -0.5e308, 1e308], window=2, threshold=5.0)[-1]
    assert r["z"] == 4.0
    assert not r["is_anomaly"]


def test_non_numeric_and_oversized_values_raise_value_error():
    # The finite check itself crashed on the inputs it exists to
    # reject: math.isfinite raises OverflowError for an int too large
    # to convert to float (10**400, which JSON bodies can carry) and
    # TypeError for a string, so callers got a crash instead of the
    # ValueError every other validation failure in here raises.
    with pytest.raises(ValueError, match="finite"):
        detect([100, 101, 10**400, 100], window=2, threshold=3.0)
    with pytest.raises(ValueError, match="finite"):
        detect([100, 101, "500", 100], window=2, threshold=3.0)


def test_accepts_any_iterable():
    # detect slices history by index, so a generator used to raise
    # TypeError ("'generator' object is not subscriptable").
    values = [100, 101, 99, 100, 102, 100, 101, 99, 100, 101, 500]
    from_list = detect(values, window=5, threshold=3.0)
    from_generator = detect((v for v in values), window=5, threshold=3.0)
    assert from_generator == from_list
    assert from_generator[-1]["is_anomaly"]
    # a tuple works too
    assert detect(tuple(values), window=5, threshold=3.0) == from_list
