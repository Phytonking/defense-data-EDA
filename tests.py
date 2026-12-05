"""
Avi Agola, CSE 163 AC
Tests for data.py and reports.py using small hand-built DataFrames.
"""
import pandas as pd
import data
import reports


def test_to_sector() -> None:
    """Tests the function to_sector."""
    naics = pd.DataFrame({
        "code": ["336411", "325920", "541330", "111110"],
        "amount": [100.0, 50.0, 30.0, 20.0],
    })
    result = data.to_sector(naics).set_index("sector")["amount"].to_dict()
    assert 150.0 == result["Manufacturing"]
    # TODO: assert the 54 row, the "Other" row, and the total sector count
    assert 30.0 == result["Prof., Scientific & Technical"]
    assert 20.0 == result["Other"]


def test_top5_share() -> None:
    """Tests the function top5_share."""
    # TODO: 6 states with amounts you can add by hand,
    # e.g. [10, 10, 10, 10, 10, 50] -> top 5 = 90 of 100
    df = pd.DataFrame({"amount": [10, 10, 10, 10, 10, 50]})
    assert reports.top5_share(df) == 0.9


def test_table_missingness():
    test_frame = pd.DataFrame({"a": [1, None, 3], "b": [4, 5, 6]})
    result = reports.table_missingness(test_frame)
    assert result.loc["a", "missing_rows"] == 1, round(100/3, 2)
    assert result.loc["b", "missing_rows"] == 0, round(0, 2)


def main():
    test_to_sector()
    test_top5_share()
    test_table_missingness()


if __name__ == "__main__":
    main()
