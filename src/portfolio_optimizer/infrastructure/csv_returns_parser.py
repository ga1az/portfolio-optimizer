import csv
import datetime
import io
import math
from dataclasses import dataclass

from portfolio_optimizer.domain.errors import InvalidInputError, InvalidReturnsDataError
from portfolio_optimizer.domain.models import ReturnsMatrix
from portfolio_optimizer.domain.result import DomainResult, Err

_DEFAULT_MAX_CSV_BYTES = 10 * 1024 * 1024
_DEFAULT_MAX_CSV_ROWS = 10_000
_DEFAULT_MAX_CSV_ASSETS = 250
_MIN_DAILY_RETURN = -1.0
_MAX_DAILY_RETURN = 4.0


def _is_blank_row(row: list[str]) -> bool:
    return not row or all(cell.strip() == "" for cell in row)


def _parse_iso_date(raw: str) -> datetime.date | None:
    if len(raw) < 10 or raw[4] != "-" or raw[7] != "-":
        return None
    if len(raw) > 10 and raw[10] not in (" ", "T", "t"):
        return None
    try:
        return datetime.datetime.fromisoformat(raw).date()
    except ValueError:
        return None


@dataclass(frozen=True)
class CsvReturnsParser:
    max_csv_bytes: int = _DEFAULT_MAX_CSV_BYTES
    max_rows: int = _DEFAULT_MAX_CSV_ROWS
    max_assets: int = _DEFAULT_MAX_CSV_ASSETS

    def __post_init__(self) -> None:
        if isinstance(self.max_csv_bytes, bool) or self.max_csv_bytes <= 0:
            raise ValueError("max_csv_bytes must be a positive integer")
        if isinstance(self.max_rows, bool) or self.max_rows <= 1:
            raise ValueError("max_rows must be an integer greater than 1")
        if isinstance(self.max_assets, bool) or self.max_assets <= 0:
            raise ValueError("max_assets must be a positive integer")

    def parse(self, raw_csv: bytes) -> DomainResult[ReturnsMatrix]:
        if len(raw_csv) > self.max_csv_bytes:
            return Err(
                InvalidInputError(
                    code="file_too_large",
                    details={
                        "max_bytes": self.max_csv_bytes,
                        "received_bytes": len(raw_csv),
                    },
                )
            )

        if not raw_csv:
            return Err(InvalidReturnsDataError(code="empty_csv", details={}))

        try:
            decoded = raw_csv.decode("utf-8-sig")
        except UnicodeDecodeError:
            return Err(InvalidReturnsDataError(code="invalid_encoding", details={}))

        try:
            parsed_rows = list(csv.reader(io.StringIO(decoded, newline="")))
        except csv.Error:
            return Err(InvalidReturnsDataError(code="malformed_csv", details={}))

        header_index: int | None = None
        for idx, row in enumerate(parsed_rows):
            if not _is_blank_row(row):
                header_index = idx
                break

        if header_index is None:
            return Err(InvalidReturnsDataError(code="empty_csv", details={}))

        header = parsed_rows[header_index]
        expected_width = len(header)
        tickers = [cell.strip() for cell in header[1:]]
        if not tickers:
            return Err(InvalidReturnsDataError(code="empty_tickers", details={}))
        if len(tickers) > self.max_assets:
            return Err(
                InvalidInputError(
                    code="too_many_assets",
                    details={
                        "max_assets": self.max_assets,
                        "received_assets": len(tickers),
                    },
                )
            )

        dates: list[str] = []
        seen_dates: set[datetime.date] = set()
        prev_date: datetime.date | None = None
        returns_rows: list[list[float]] = []

        for row_num, row in enumerate(
            parsed_rows[header_index + 1 :],
            start=header_index + 2,
        ):
            if _is_blank_row(row):
                continue

            if len(row) != expected_width:
                return Err(
                    InvalidReturnsDataError(
                        code="malformed_csv_row",
                        details={
                            "row": row_num,
                            "expected_columns": expected_width,
                            "actual_columns": len(row),
                        },
                    )
                )

            return_cells = row[1:]
            # Drop completely empty return rows (e.g. first row artefact from pct_change()).
            if all(cell.strip() == "" for cell in return_cells):
                continue

            if len(returns_rows) >= self.max_rows:
                return Err(
                    InvalidInputError(
                        code="too_many_rows",
                        details={
                            "max_rows": self.max_rows,
                            "row": row_num,
                        },
                    )
                )

            date_str = row[0].strip()
            if not date_str:
                return Err(
                    InvalidReturnsDataError(
                        code="blank_date",
                        details={"row": row_num},
                    )
                )
            parsed_date = _parse_iso_date(date_str)
            if parsed_date is None:
                return Err(
                    InvalidReturnsDataError(
                        code="invalid_date",
                        details={"row": row_num, "value": date_str},
                    )
                )
            normalized_date = parsed_date.isoformat()
            if parsed_date in seen_dates:
                return Err(
                    InvalidReturnsDataError(
                        code="duplicate_date",
                        details={"row": row_num, "date": normalized_date},
                    )
                )
            if prev_date is not None and parsed_date < prev_date:
                return Err(
                    InvalidReturnsDataError(
                        code="unsorted_dates",
                        details={
                            "row": row_num,
                            "date": normalized_date,
                            "previous_date": prev_date.isoformat(),
                        },
                    )
                )

            parsed_values: list[float] = []
            for ticker, raw_cell in zip(tickers, return_cells, strict=True):
                cell = raw_cell.strip()
                if cell == "":
                    return Err(
                        InvalidReturnsDataError(
                            code="missing_return_value",
                            details={"row": row_num, "ticker": ticker},
                        )
                    )
                try:
                    value = float(cell)
                except ValueError:
                    return Err(
                        InvalidReturnsDataError(
                            code="non_numeric_return",
                            details={"row": row_num, "ticker": ticker, "value": cell},
                        )
                    )
                if not math.isfinite(value):
                    return Err(
                        InvalidReturnsDataError(
                            code="non_finite_return",
                            details={"row": row_num, "ticker": ticker},
                        )
                    )
                if value < _MIN_DAILY_RETURN or value > _MAX_DAILY_RETURN:
                    return Err(
                        InvalidReturnsDataError(
                            code="extreme_return_value",
                            details={
                                "row": row_num,
                                "ticker": ticker,
                                "value": value,
                                "min_return": _MIN_DAILY_RETURN,
                                "max_return": _MAX_DAILY_RETURN,
                                "expected_units": "daily_decimal_ratio",
                            },
                        )
                    )
                parsed_values.append(value)

            seen_dates.add(parsed_date)
            prev_date = parsed_date
            dates.append(normalized_date)
            returns_rows.append(parsed_values)

        return ReturnsMatrix.create(dates=dates, tickers=tickers, returns=returns_rows)
