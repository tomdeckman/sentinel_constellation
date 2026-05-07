"""Yahoo Finance market data loading interfaces.

The data layer owns acquisition, normalization, validation, and local caching of
daily OHLCV data. It deliberately avoids indicators, signals, exposure rules, or
portfolio behavior.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class DataLoaderError(RuntimeError):
    """Base exception for data loading failures."""


class InvalidTickerError(ValueError):
    """Raised when a ticker is not supported by the data layer."""


class DataValidationError(DataLoaderError):
    """Raised when downloaded or cached data violates the OHLCV contract."""


@dataclass(frozen=True, slots=True)
class YahooFinanceDataLoader:
    """Load deterministic daily OHLCV data for supported ETFs from Yahoo Finance."""

    cache_dir: Path = Path("data/cache")
    allowed_tickers: ClassVar[frozenset[str]] = frozenset(
        {"BDRY", "EEM", "FXA", "FXY", "URA", "MOO", "PSCE", "SGOV", "USD", "UUP"}
    )
    columns: ClassVar[tuple[str, ...]] = (
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
    )

    def describe(self) -> str:
        """Return a human-readable description of the configured data source."""
        return "YahooFinanceDataLoader(source=yfinance, interval=1d)"

    def fetch_ohlcv(
        self,
        ticker: str,
        *,
        start: str | None = None,
        end: str | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV data for a supported ticker.

        Cached data is returned when present and ``use_cache`` is true. Otherwise
        the loader downloads daily data from Yahoo Finance, normalizes it,
        validates it, writes it to the local cache, and returns the result.
        """
        normalized_ticker = self._validate_ticker(ticker)
        cache_path = self._cache_path(normalized_ticker)

        if use_cache and cache_path.exists():
            logger.info("Loading %s daily OHLCV data from cache", normalized_ticker)
            try:
                cached = pd.read_csv(cache_path, index_col="date", parse_dates=True)
            except Exception as exc:  # pragma: no cover - defensive IO boundary
                msg = (
                    f"Failed to read cached data for {normalized_ticker}: {cache_path}"
                )
                logger.exception(msg)
                raise DataLoaderError(msg) from exc

            data = self.normalize_columns(cached)
            self.validate_data(data, ticker=normalized_ticker)
            return data

        logger.info(
            "Downloading %s daily OHLCV data from Yahoo Finance",
            normalized_ticker,
        )
        try:
            downloaded = yf.download(
                normalized_ticker,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
        except Exception as exc:
            msg = f"Yahoo Finance download failed for {normalized_ticker}"
            logger.exception(msg)
            raise DataLoaderError(msg) from exc

        data = self.normalize_columns(downloaded)
        self.validate_data(data, ticker=normalized_ticker)
        self.cache_data(normalized_ticker, data)
        return data

    def normalize_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Normalize Yahoo Finance data into the stable OHLCV schema."""
        if data.empty:
            return pd.DataFrame(
                columns=self.columns,
                index=pd.DatetimeIndex([], name="date"),
            )

        normalized = data.copy()
        if isinstance(normalized.columns, pd.MultiIndex):
            normalized.columns = normalized.columns.get_level_values(0)

        column_map = {
            str(column).strip().lower().replace(" ", "_"): column
            for column in normalized.columns
        }
        rename_map = {
            original: normalized_name
            for normalized_name, original in column_map.items()
            if normalized_name in self.columns
        }
        normalized = normalized.rename(columns=rename_map)

        missing = [
            column for column in self.columns if column not in normalized.columns
        ]
        if missing:
            raise DataValidationError(f"Missing required OHLCV columns: {missing}")

        normalized = normalized.loc[:, list(self.columns)]
        normalized.index = self._normalize_datetime_index(normalized.index)
        normalized = normalized[~normalized.index.duplicated(keep="last")]
        normalized = normalized.sort_index()
        normalized.index.name = "date"
        normalized = self._coerce_dtypes(normalized)
        return normalized

    def validate_data(self, data: pd.DataFrame, *, ticker: str | None = None) -> None:
        """Validate the normalized daily OHLCV dataframe contract."""
        label = f" for {ticker}" if ticker else ""
        if data.empty:
            raise DataValidationError(f"No OHLCV rows available{label}")

        if list(data.columns) != list(self.columns):
            raise DataValidationError(
                f"Unexpected OHLCV columns{label}: {list(data.columns)}"
            )

        if not isinstance(data.index, pd.DatetimeIndex):
            raise DataValidationError(f"OHLCV index must be a DatetimeIndex{label}")

        if data.index.tz is not None:
            raise DataValidationError(f"OHLCV index must be timezone-naive UTC{label}")

        if not data.index.is_monotonic_increasing:
            raise DataValidationError(f"OHLCV index must be sorted ascending{label}")

        if data.index.has_duplicates:
            raise DataValidationError(f"OHLCV index contains duplicates{label}")

        if data.index.isna().any():
            raise DataValidationError(f"OHLCV index contains null dates{label}")

        numeric = data.apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any():
            raise DataValidationError(
                f"OHLCV data contains missing or nonnumeric values{label}"
            )

        if (numeric["volume"] < 0).any():
            raise DataValidationError(f"OHLCV volume contains negative values{label}")

    def cache_data(self, ticker: str, data: pd.DataFrame) -> Path:
        """Persist normalized OHLCV data to ``data/cache`` as deterministic CSV."""
        normalized_ticker = self._validate_ticker(ticker)
        self.validate_data(data, ticker=normalized_ticker)

        cache_path = self._cache_path(normalized_ticker)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(cache_path, index_label="date", float_format="%.10g")
        logger.info("Cached %s daily OHLCV data at %s", normalized_ticker, cache_path)
        return cache_path

    def _validate_ticker(self, ticker: str) -> str:
        normalized = ticker.strip().upper()
        if normalized not in self.allowed_tickers:
            raise InvalidTickerError(
                f"Unsupported ticker {ticker!r}. Supported tickers: "
                f"{', '.join(sorted(self.allowed_tickers))}"
            )
        return normalized

    def _cache_path(self, ticker: str) -> Path:
        return self.cache_dir / f"{ticker.lower()}_daily.csv"

    @staticmethod
    def _normalize_datetime_index(index: pd.Index) -> pd.DatetimeIndex:
        parsed = pd.to_datetime(index, utc=True, errors="coerce")
        return pd.DatetimeIndex(parsed.tz_convert(None).normalize(), name="date")

    @staticmethod
    def _coerce_dtypes(data: pd.DataFrame) -> pd.DataFrame:
        typed = data.copy()
        for column in ["open", "high", "low", "close", "adj_close"]:
            typed[column] = pd.to_numeric(
                typed[column],
                errors="coerce",
            ).astype("float64")
        typed["volume"] = pd.to_numeric(
            typed["volume"],
            errors="coerce",
        ).astype("int64")
        return typed


DataLoader = YahooFinanceDataLoader
