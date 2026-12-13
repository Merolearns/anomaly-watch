import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from datasets import parse_pasted_csv


def test_header_row_skipped():
    timestamps, values = parse_pasted_csv(
        "timestamp,value\n2026-01-01,100\n2026-01-02,101\n"
    )
    assert timestamps == ["2026-01-01", "2026-01-02"]
    assert values == [100.0, 101.0]


def test_no_header_row():
    timestamps, values = parse_pasted_csv("2026-01-01,100\n2026-01-02,101\n")
    assert values == [100.0, 101.0]


def test_quoted_timestamp_containing_comma():
    # spreadsheet exports quote timestamps that contain commas;
    # splitting on "," rejected this valid CSV as three columns
    timestamps, values = parse_pasted_csv(
        '"Jan 1, 2026",100\n"Jan 2, 2026",101\n'
    )
    assert timestamps == ["Jan 1, 2026", "Jan 2, 2026"]
    assert values == [100.0, 101.0]


def test_blank_lines_ignored():
    _, values = parse_pasted_csv("\n2026-01-01,100\n\n2026-01-02,101\n")
    assert values == [100.0, 101.0]


def test_non_numeric_value_after_first_row_raises():
    # A typo in the middle of pasted data used to silently drop the row;
    # now it fails with the offending line called out.
    with pytest.raises(ValueError, match="line 3.*not a number"):
        parse_pasted_csv(
            "2026-01-01,100\n2026-01-02,101\n2026-01-03,abc\n2026-01-04,103\n"
        )


def test_non_numeric_value_with_header_raises():
    with pytest.raises(ValueError, match="line 3.*not a number"):
        parse_pasted_csv(
            "timestamp,value\n2026-01-01,100\n2026-01-02,xyz\n"
        )


def test_non_finite_value_raises():
    # float() accepts "nan"/"inf", but either one poisons the detector
    # (rolling mean goes NaN, nothing ever flags), so reject it here
    # with the offending line called out.
    with pytest.raises(ValueError, match="line 3.*not a finite number"):
        parse_pasted_csv(
            "2026-01-01,100\n2026-01-02,101\n2026-01-03,nan\n2026-01-04,103\n"
        )
    with pytest.raises(ValueError, match="line 2.*not a finite number"):
        parse_pasted_csv("2026-01-01,100\n2026-01-02,inf\n2026-01-03,102\n")


def test_wrong_column_count_raises():
    with pytest.raises(ValueError, match="exactly two columns"):
        parse_pasted_csv("2026-01-01,100,extra\n2026-01-02,101\n")


def test_oversized_field_raises_value_error():
    # A field past csv's 128k limit raises csv.Error, which is not a
    # ValueError, so it slipped past the dashboard handler as a 500
    # instead of the friendly parse error every other bad paste gets.
    with pytest.raises(ValueError, match="could not parse CSV"):
        parse_pasted_csv("x" * 200_000 + ",5\n2026-01-02,6\n")


def test_too_few_rows_raises():
    with pytest.raises(ValueError, match="at least 2 data rows"):
        parse_pasted_csv("timestamp,value\n2026-01-01,100\n")
