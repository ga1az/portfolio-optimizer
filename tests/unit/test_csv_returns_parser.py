from pathlib import Path

import pytest

from portfolio_optimizer.domain.errors import InvalidInputError, InvalidReturnsDataError
from portfolio_optimizer.domain.ports import ReturnsParser
from portfolio_optimizer.domain.result import Err, Ok
from portfolio_optimizer.infrastructure.csv_returns_parser import CsvReturnsParser

SAMPLE_CSV_PATH = Path(__file__).resolve().parents[2] / "data" / "sample_returns.csv"


def test_csv_returns_parser_conforms_to_domain_protocol() -> None:
    parser: ReturnsParser = CsvReturnsParser()
    assert parser is not None


@pytest.mark.parametrize("bad_limit", [0, -1, -1024, True])
def test_csv_returns_parser_rejects_invalid_max_bytes(bad_limit: int) -> None:
    with pytest.raises(ValueError, match="max_csv_bytes"):
        CsvReturnsParser(max_csv_bytes=bad_limit)


@pytest.mark.parametrize("bad_rows", [1, 0, -5, True])
def test_csv_returns_parser_rejects_invalid_max_rows(bad_rows: int) -> None:
    with pytest.raises(ValueError, match="max_rows"):
        CsvReturnsParser(max_rows=bad_rows)


@pytest.mark.parametrize("bad_assets", [0, -1, True])
def test_csv_returns_parser_rejects_invalid_max_assets(bad_assets: int) -> None:
    with pytest.raises(ValueError, match="max_assets"):
        CsvReturnsParser(max_assets=bad_assets)


def test_parse_official_sample_returns_csv() -> None:
    parser = CsvReturnsParser()
    raw_csv = SAMPLE_CSV_PATH.read_bytes()

    result = parser.parse(raw_csv)

    assert isinstance(result, Ok)
    matrix = result.value
    assert matrix.num_observations == 501
    assert matrix.num_assets == 12
    assert matrix.dates[0] == "2023-05-16"
    assert matrix.tickers == (
        "SPY US Equity",
        "FTEC US Equity",
        "KOMP US Equity",
        "QQQM US Equity",
        "SOXX US Equity",
        "FLCH US Equity",
        "VUG US Equity",
        "IAUM US Equity",
        "FLIN US Equity",
        "XLY US Equity",
        "BIL US Equity",
        "CEMB US Equity",
    )


@pytest.mark.parametrize("date_header", ["", "date", "Date", "  Timestamp  "])
def test_parse_supports_empty_and_named_date_headers(date_header: str) -> None:
    parser = CsvReturnsParser()
    csv_bytes = (
        f"{date_header},  SPY US Equity ,BIL US Equity\n"
        "2024-01-02,0.01,0.0002\n"
        "2024-01-03,-0.005,0.0001\n"
    ).encode()

    result = parser.parse(csv_bytes)

    assert isinstance(result, Ok)
    matrix = result.value
    assert matrix.tickers == ("SPY US Equity", "BIL US Equity")
    assert matrix.dates == ("2024-01-02", "2024-01-03")
    assert matrix.returns == ((0.01, 0.0002), (-0.005, 0.0001))


def test_parse_handles_utf8_bom_crlf_blank_and_all_empty_rows() -> None:
    parser = CsvReturnsParser()
    csv_text = (
        "\r\n"
        ",SPY US Equity,BIL US Equity\r\n"
        "2024-01-01,,\r\n"
        "   ,   ,   \r\n"
        "2024-01-02,0.012,-0.001\r\n"
        "\r\n"
        "2024-01-03,   ,   \r\n"
        "2024-01-04,-0.004,0.0003\r\n"
        "\r\n"
    )
    raw_bytes = b"\xef\xbb\xbf" + csv_text.encode()

    result = parser.parse(raw_bytes)

    assert isinstance(result, Ok)
    matrix = result.value
    assert matrix.dates == ("2024-01-02", "2024-01-04")
    assert matrix.returns == ((0.012, -0.001), (-0.004, 0.0003))


def test_parse_rejects_oversized_payload() -> None:
    parser = CsvReturnsParser(max_csv_bytes=32)
    payload = b",SPY,BIL\n2024-01-02,0.01,0.001\n2024-01-03,0.02,0.002\n"

    result = parser.parse(payload)

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidInputError)
    assert result.error.code == "file_too_large"
    assert result.error.details == {
        "max_bytes": 32,
        "received_bytes": len(payload),
    }


@pytest.mark.parametrize("payload", [b"", b"   \n\r\n  ", b"\xef\xbb\xbf\n  \n"])
def test_parse_rejects_empty_csv(payload: bytes) -> None:
    parser = CsvReturnsParser()

    result = parser.parse(payload)

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "empty_csv"


def test_parse_rejects_invalid_utf8_encoding() -> None:
    parser = CsvReturnsParser()

    result = parser.parse(b"\xff\xfe,SPY,BIL\n")

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "invalid_encoding"


def test_parse_rejects_oversized_csv_field_as_malformed_csv() -> None:
    parser = CsvReturnsParser()
    huge_field = "0" * 200_000
    payload = f",SPY\n2024-01-02,{huge_field}\n2024-01-03,0.01\n".encode()

    result = parser.parse(payload)

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "malformed_csv"


def test_parse_rejects_header_without_ticker_columns() -> None:
    parser = CsvReturnsParser()

    result = parser.parse(b"Date\n2024-01-02\n2024-01-03\n")

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "empty_tickers"


@pytest.mark.parametrize(
    ("csv_text", "expected_row", "expected_actual_cols"),
    [
        (",SPY,BIL\n2024-01-02,0.01\n2024-01-03,0.01,0.02\n", 2, 2),
        (",SPY,BIL\n2024-01-02,0.01,0.02\n2024-01-03,0.01,0.02,0.03\n", 3, 4),
    ],
)
def test_parse_rejects_row_length_mismatch(
    csv_text: str,
    expected_row: int,
    expected_actual_cols: int,
) -> None:
    parser = CsvReturnsParser()

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "malformed_csv_row"
    assert result.error.details == {
        "row": expected_row,
        "expected_columns": 3,
        "actual_columns": expected_actual_cols,
    }


def test_parse_rejects_partial_missing_return_value() -> None:
    parser = CsvReturnsParser()
    csv_text = ",SPY,BIL\n2024-01-02,0.01,0.001\n2024-01-03,0.02,\n"

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "missing_return_value"
    assert result.error.details == {"row": 3, "ticker": "BIL"}


@pytest.mark.parametrize("bad_token", ["abc", "NA", "null", "N/A"])
def test_parse_rejects_non_numeric_return_value(bad_token: str) -> None:
    parser = CsvReturnsParser()
    csv_text = f",SPY,BIL\n2024-01-02,0.01,{bad_token}\n2024-01-03,0.02,0.001\n"

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "non_numeric_return"
    assert result.error.details == {"row": 2, "ticker": "BIL", "value": bad_token}


@pytest.mark.parametrize("bad_float", ["NaN", "nan", "inf", "-inf", "Infinity", "-Infinity"])
def test_parse_rejects_non_finite_return_value(bad_float: str) -> None:
    parser = CsvReturnsParser()
    csv_text = f",SPY,BIL\n2024-01-02,{bad_float},0.001\n2024-01-03,0.02,0.001\n"

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "non_finite_return"
    assert result.error.details == {"row": 2, "ticker": "SPY"}


@pytest.mark.parametrize(
    ("csv_text", "expected_code"),
    [
        (",SPY,SPY\n2024-01-02,0.01,0.02\n2024-01-03,0.03,0.04\n", "duplicate_tickers"),
        (",SPY,\n2024-01-02,0.01,0.02\n2024-01-03,0.03,0.04\n", "blank_ticker"),
        (",SPY\n,0.01\n2024-01-03,0.02\n", "blank_date"),
        (",SPY\n2024-01-01,\n2024-01-02,0.01\n", "insufficient_observations"),
    ],
)
def test_parse_delegates_domain_matrix_invariants(csv_text: str, expected_code: str) -> None:
    parser = CsvReturnsParser()

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == expected_code


def test_parse_rejects_too_many_assets() -> None:
    parser = CsvReturnsParser(max_assets=2)
    csv_text = ",SPY,BIL,QQQ\n2024-01-02,0.01,0.001,0.02\n2024-01-03,0.01,0.001,0.02\n"

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidInputError)
    assert result.error.code == "too_many_assets"
    assert result.error.details == {"max_assets": 2, "received_assets": 3}


def test_parse_rejects_too_many_rows_and_ignores_dropped_empty_return_rows() -> None:
    parser = CsvReturnsParser(max_rows=2)
    valid_with_dropped = ",SPY,BIL\n2024-01-01,,\n2024-01-02,0.01,0.001\n2024-01-03,0.02,0.002\n"
    ok_result = parser.parse(valid_with_dropped.encode())
    assert isinstance(ok_result, Ok)
    assert ok_result.value.num_observations == 2

    too_many = ",SPY,BIL\n2024-01-02,0.01,0.001\n2024-01-03,0.02,0.002\n2024-01-04,0.03,0.003\n"
    err_result = parser.parse(too_many.encode())
    assert isinstance(err_result, Err)
    assert isinstance(err_result.error, InvalidInputError)
    assert err_result.error.code == "too_many_rows"
    assert err_result.error.details == {"max_rows": 2, "row": 4}


@pytest.mark.parametrize(
    "bad_date",
    ["banana", "2024-13-45", "01/02/2024", "20240102", "2024-01-02extra", "2024-01-02T25:00:00Z"],
)
def test_parse_rejects_invalid_date(bad_date: str) -> None:
    parser = CsvReturnsParser()
    csv_text = f",SPY,BIL\n{bad_date},0.01,0.001\n2024-01-03,0.02,0.002\n"

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "invalid_date"
    assert result.error.details == {"row": 2, "value": bad_date}


def test_parse_accepts_iso_datetime_and_timezone_formats() -> None:
    parser = CsvReturnsParser()
    csv_text = (
        ",SPY,BIL\n"
        "2024-01-02 00:00:00,0.01,0.001\n"
        "2024-01-03T16:00:00Z,0.02,0.002\n"
        "2024-01-04 16:00:00-03:00,-0.01,0.001\n"
        "2024-01-05T16:00:00.500000+00:00,0.005,0.001\n"
    )

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Ok)
    assert result.value.dates == ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05")
    assert result.value.num_observations == 4


@pytest.mark.parametrize(
    "csv_text",
    [
        ",SPY,BIL\n2024-01-02,0.01,0.001\n2024-01-02,0.02,0.002\n",
        ",SPY,BIL\n2024-01-02,0.01,0.001\n2024-01-03,0.02,0.002\n2024-01-02,0.03,0.003\n",
    ],
)
def test_parse_rejects_duplicate_date(csv_text: str) -> None:
    parser = CsvReturnsParser()

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "duplicate_date"
    assert result.error.details["date"] == "2024-01-02"


def test_parse_rejects_unsorted_dates() -> None:
    parser = CsvReturnsParser()
    csv_text = ",SPY,BIL\n2024-01-05,0.01,0.001\n2024-01-03,0.02,0.002\n"

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "unsorted_dates"
    assert result.error.details == {
        "row": 3,
        "date": "2024-01-03",
        "previous_date": "2024-01-05",
    }


@pytest.mark.parametrize(
    "extreme_val",
    ["-1.0001", "-1.5", "-8.0", "4.0001", "5.0", "999999", "1000001", "1e308", "-1e308", "-1e7"],
)
def test_parse_rejects_extreme_return_value(extreme_val: str) -> None:
    parser = CsvReturnsParser()
    csv_text = f",SPY,BIL\n2024-01-02,{extreme_val},0.001\n2024-01-03,0.02,0.002\n"

    result = parser.parse(csv_text.encode())

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == "extreme_return_value"
    assert result.error.details["row"] == 2
    assert result.error.details["ticker"] == "SPY"
    assert result.error.details["min_return"] == -1.0
    assert result.error.details["max_return"] == 4.0
    assert result.error.details["expected_units"] == "daily_decimal_ratio"


def test_parse_rejects_percentage_encoded_csv_and_accepts_exact_daily_bounds() -> None:
    parser = CsvReturnsParser()

    # Percentage-encoded (x100) returns such as +5.0% / -8.0% written as 5.0 / -8.0
    pct_csv = b",SPY,QQQ\n2024-01-02,1.2,-8.0\n2024-01-03,5.0,0.4\n"
    pct_res = parser.parse(pct_csv)
    assert isinstance(pct_res, Err)
    assert isinstance(pct_res.error, InvalidReturnsDataError)
    assert pct_res.error.code == "extreme_return_value"
    assert pct_res.error.details == {
        "row": 2,
        "ticker": "QQQ",
        "value": -8.0,
        "min_return": -1.0,
        "max_return": 4.0,
        "expected_units": "daily_decimal_ratio",
    }

    # Exact domain boundaries [-1.0, 4.0] remain valid simple returns
    boundary_csv = b",SPY,QQQ\n2024-01-02,-1.0,0.0\n2024-01-03,4.0,0.01\n"
    boundary_res = parser.parse(boundary_csv)
    assert isinstance(boundary_res, Ok)
    assert boundary_res.value.returns == ((-1.0, 0.0), (4.0, 0.01))
