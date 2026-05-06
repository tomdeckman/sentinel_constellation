"""Tests for the Yahoo Finance data loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sentinel_constellation.data import data_loader
from sentinel_constellation.data.data_loader import (
    DataValidationError,
    InvalidTickerError,
    YahooFinanceDataLoader,
)


def _raw_ohlcv_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [10.0, 11.0],
            "High": [10.5, 11.5],
            "Low": [9.5, 10.5],
            "Close": [10.25, 11.25],
            "Adj Close": [10.1, 11.1],
            "Volume": [1000, 1100],
        },
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )


def _cache_dir(name: str) -> Path:
    path = Path("data/cache") / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_successful_download_caches_normalized_daily_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful yfinance download is normalized, validated, and cached."""
    calls: list[str] = []

    def fake_download(ticker: str, **kwargs: object) -> pd.DataFrame:
        calls.append(ticker)
        assert kwargs["interval"] == "1d"
        assert kwargs["auto_adjust"] is False
        return _raw_ohlcv_frame()

    monkeypatch.setattr(data_loader.yf, "download", fake_download)
    cache_dir = _cache_dir("test_successful_download")
    loader = YahooFinanceDataLoader(cache_dir=cache_dir)

    result = loader.fetch_ohlcv(
        "URA",
        start="2024-01-01",
        end="2024-01-05",
        use_cache=False,
    )

    assert calls == ["URA"]
    assert list(result.columns) == list(loader.columns)
    assert result.index.name == "date"
    assert result.index.is_monotonic_increasing
    assert (cache_dir / "ura_daily.csv").exists()


def test_cache_hit_avoids_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Existing cached data is used without calling yfinance."""
    loader = YahooFinanceDataLoader(cache_dir=_cache_dir("test_cache_hit"))
    normalized = loader.normalize_columns(_raw_ohlcv_frame())
    loader.cache_data("SGOV", normalized)

    def fail_download(*args: object, **kwargs: object) -> pd.DataFrame:
        raise AssertionError("download should not be called on cache hit")

    monkeypatch.setattr(data_loader.yf, "download", fail_download)

    result = loader.fetch_ohlcv("SGOV")

    pd.testing.assert_frame_equal(result, normalized)


def test_invalid_ticker_is_rejected() -> None:
    """Only explicitly supported ETF tickers are accepted."""
    loader = YahooFinanceDataLoader(cache_dir=_cache_dir("test_invalid_ticker"))

    with pytest.raises(InvalidTickerError):
        loader.fetch_ohlcv("SPY")


def test_duplicate_index_cleanup_keeps_last_row() -> None:
    """Normalization sorts dates and removes duplicate index entries."""
    raw = pd.DataFrame(
        {
            "Open": [12.0, 10.0, 11.0],
            "High": [12.5, 10.5, 11.5],
            "Low": [11.5, 9.5, 10.5],
            "Close": [12.25, 10.25, 11.25],
            "Adj Close": [12.1, 10.1, 11.1],
            "Volume": [1200, 1000, 1100],
        },
        index=pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-02"]),
    )
    loader = YahooFinanceDataLoader(cache_dir=_cache_dir("test_duplicate_cleanup"))

    result = loader.normalize_columns(raw)

    assert list(result.index) == list(pd.to_datetime(["2024-01-02", "2024-01-03"]))
    assert result.loc[pd.Timestamp("2024-01-02"), "open"] == 11.0
    loader.validate_data(result, ticker="URA")


def test_empty_download_fails_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty Yahoo response becomes a clear validation error."""
    monkeypatch.setattr(
        data_loader.yf,
        "download",
        lambda *args, **kwargs: pd.DataFrame(),
    )
    loader = YahooFinanceDataLoader(cache_dir=_cache_dir("test_empty_download"))

    with pytest.raises(DataValidationError):
        loader.fetch_ohlcv("URA", use_cache=False)
