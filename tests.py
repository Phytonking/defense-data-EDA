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
    assert 30.0 == result["Prof., Scientific & Technical"]
    assert 20.0 == result["Other"]
    assert 3 == len(result)


def test_top5_share() -> None:
    """Tests the function top5_share."""
    df = pd.DataFrame({"amount": [10, 10, 10, 10, 10, 50]})
    assert reports.top5_share(df) == 9/10
    df1 = pd.DataFrame({"amount": [1, 2, 3, 4, 5, 6]})
    assert reports.top5_share(df1) == 20/21
    df2 = pd.DataFrame({"amount": [43, 74, 194, 384, 474, 34]})
    assert reports.top5_share(df2) == 1169/1203


def test_table_missingness():
    test_frame = pd.DataFrame({"a": [1, None, 3], "b": [4, 5, 6]})
    result = reports.table_missingness(test_frame)
    assert result.loc["a", "missing_rows"] == 1
    assert result.loc["b", "missing_rows"] == 0
    assert result.loc["a", "missing_pct"] == round(100/3, 2)
    assert result.loc["b", "missing_pct"] == round(0, 2)


def main():
    test_to_sector()
    test_top5_share()
    test_table_missingness()


if __name__ == "__main__":
    main()
