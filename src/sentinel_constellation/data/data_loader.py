"""Market data loading interfaces."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataLoader:
    """Placeholder for future market data loading behavior."""

    source: str = "yfinance"

    def describe(self) -> str:
        """Return a human-readable description of the configured data source."""
        return f"DataLoader(source={self.source})"
