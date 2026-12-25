"""Rolling-window z-score anomaly detection.

For each point, the baseline is built from the *previous* `window` points
only, never from the point itself and never from future points. That keeps
the detector honest: at any moment it only knows what came before, the way
a live monitor would.
"""

import math
import statistics


def _mean(values):
    # statistics.mean sums exactly (rational arithmetic), so a history
    # of large finite values (1e308 each) cannot overflow to inf the
    # way sum(values) / len(values) does. math.fsum is not a fix here:
    # it raises OverflowError on intermediate overflow for the same input.
    return statistics.mean(values)


def _std(values):
    if len(values) < 2:
        return 0.0
    # pstdev is the population std this module has always used, but
    # computed exactly: (v - mean) ** 2 overflows for |v| around 1e154+,
    # which crashed detect() (OverflowError) on finite input it had
    # already accepted, or produced std=inf and silently missed breaks.
    return statistics.pstdev(values)


def severity_for(z, threshold):
    """Simple severity bands, relative to the chosen threshold."""
    if z is None:
        # Zero-variance baseline broken by a different value: a clear break.
        return "high"
    magnitude = abs(z)
    if magnitude >= threshold + 2:
        return "high"
    if magnitude >= threshold + 1:
        return "medium"
    return "low"


def detect(values, window=20, threshold=3.0):
    """Flag anomalies in a sequence of numbers.

    Args:
        values: iterable of numbers, in time order.
        window: how many previous points form the baseline.
        threshold: minimum z-score (in standard deviations) to flag.

    Returns a list of dicts, one per point, with keys:
    index, value, mean, std, z, is_anomaly, direction, severity.
    Points with no history yet (fewer than `window` predecessors, or an
    empty baseline) get mean/std/z of None and are never flagged.
    """
    if window < 2:
        # A single predecessor has no spread, so a window of 1 can never
        # flag anything — it just silently returns zero anomalies. Fail
        # loudly instead of letting a caller wonder why nothing flags.
        raise ValueError("window must be at least 2")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if not math.isfinite(threshold):
        # NaN/inf slip past `threshold <= 0` (both comparisons are
        # False), then `abs(z) >= threshold` is always False and
        # nothing ever flags while the run looks clean. Reject it
        # up front, like non-finite values.
        raise ValueError("threshold must be a finite number")

    # The loop slices history by index, so materialize any iterable
    # (a generator used to raise TypeError here, not subscriptable).
    values = list(values)

    def _is_finite(v):
        try:
            return math.isfinite(v)
        except (TypeError, OverflowError):
            # A string is not a number at all, and an int past the
            # float range (10**400) cannot be converted: isfinite
            # raises TypeError/OverflowError on exactly the inputs
            # this check exists to reject, crashing instead of
            # raising the ValueError below.
            return False

    if not all(_is_finite(v) for v in values):
        # A NaN or infinity poisons every baseline after it: the rolling
        # mean/std go NaN and nothing ever flags, with no error to show
        # for it. Reject it up front instead of returning a clean-looking
        # result that quietly missed every anomaly.
        raise ValueError("values must be finite numbers")

    results = []
    for i, value in enumerate(values):
        history = values[max(0, i - window):i]
        if len(history) < 2:
            # One predecessor cannot establish a baseline: a single value
            # has no spread, so flagging against it would mark almost
            # every early point. Wait for at least two points of history.
            results.append({
                "index": i, "value": value, "mean": None, "std": None,
                "z": None, "is_anomaly": False, "direction": None,
                "severity": None,
            })
            continue

        mean = _mean(history)
        std = _std(history)

        if std == 0:
            # A flat baseline: any different value is a break, but an
            # equal value is not. There is no meaningful z-score here.
            is_anomaly = value != mean
            z = None
        else:
            # value - mean overflows to inf for opposite extremes
            # (1e308 - -1e308) even when every input is finite, which
            # flags the point at any threshold. Work in scaled units,
            # the same trick build_chart in app.py uses, so z stays
            # finite whenever the true z is representable.
            scale = max(abs(value), abs(mean), abs(std))
            z = (value / scale - mean / scale) / (std / scale)
            is_anomaly = abs(z) >= threshold

        if is_anomaly:
            if value > mean:
                direction = "spike"
            elif value < mean:
                direction = "dip"
            else:
                direction = None
            severity = severity_for(z, threshold)
        else:
            direction = None
            severity = None

        results.append({
            "index": i, "value": value, "mean": mean, "std": std,
            "z": z, "is_anomaly": is_anomaly, "direction": direction,
            "severity": severity,
        })
    return results


def summarize(results):
    """Aggregate stats for a detection run."""
    anomalies = [r for r in results if r["is_anomaly"]]
    largest = None
    if anomalies:
        largest = max(anomalies, key=lambda r: abs(r["value"] - r["mean"]))
    return {
        "points": len(results),
        "anomalies": len(anomalies),
        "largest_deviation": (
            abs(largest["value"] - largest["mean"]) if largest else 0.0
        ),
    }
