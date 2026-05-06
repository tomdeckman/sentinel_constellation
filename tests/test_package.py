"""Smoke tests for the Sentinel Constellation package."""

from sentinel_constellation import __version__
from sentinel_constellation.data.data_loader import DataLoader


def test_package_has_version() -> None:
    """The package exposes a version string."""
    assert __version__ == "0.1.0"


def test_data_loader_describes_source() -> None:
    """The data loader can be instantiated."""
    loader = DataLoader()

    assert loader.describe() == "YahooFinanceDataLoader(source=yfinance, interval=1d)"
