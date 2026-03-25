"""Input validation for yfinance extraction agent."""

import re
from datetime import datetime, date
from typing import Optional, List

from pydantic import BaseModel, Field, field_validator, model_validator


# Supported intervals for yfinance
SUPPORTED_INTERVALS = {
    "1m",
    "2m",
    "5m",
    "15m",
    "30m",
    "60m",
    "90m",
    "1h",
    "1d",
    "5d",
    "1wk",
    "1mo",
    "3mo",
}

# Max date range in days to prevent excessive data fetches
MAX_DATE_RANGE_DAYS = 365 * 5  # 5 years


class ExtractionRequest(BaseModel):
    """Validated input for stock data extraction."""

    ticker: str = Field(..., description="Stock ticker symbol (e.g., AAPL, MSFT)")
    start_date: Optional[str] = Field(None, description="Start date (YYYY-MM-DD)")
    end_date: Optional[str] = Field(None, description="End date (YYYY-MM-DD)")
    interval: str = Field("1d", description="Data interval (1d, 1h, 1m, etc.)")

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, v: str) -> str:
        """Validate ticker symbol format."""
        v = v.strip().upper()
        # Allow alphanumeric, dots (for indexes like ^GSPC), hyphens, and caret (^)
        if not re.match(r"^[A-Z0-9.\^\-]{1,10}$", v):
            raise ValueError(
                f"Invalid ticker format: '{v}'. "
                "Use 1-10 alphanumeric characters, dots, carets, or hyphens (e.g., AAPL, ^GSPC)"
            )
        return v

    @field_validator("interval")
    @classmethod
    def validate_interval(cls, v: str) -> str:
        """Validate interval is supported."""
        v = v.strip().lower()
        if v not in SUPPORTED_INTERVALS:
            raise ValueError(
                f"Unsupported interval: '{v}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_INTERVALS))}"
            )
        return v

    @field_validator("start_date", "end_date")
    @classmethod
    def validate_date_format(cls, v: Optional[str]) -> Optional[str]:
        """Validate date format is YYYY-MM-DD."""
        if v is None:
            return v
        v = v.strip()
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError(f"Invalid date format: '{v}'. Use YYYY-MM-DD")
        return v

    @model_validator(mode="after")
    def validate_date_range(self) -> "ExtractionRequest":
        """Validate date range is logical."""
        if self.start_date and self.end_date:
            start = datetime.strptime(self.start_date, "%Y-%m-%d").date()
            end = datetime.strptime(self.end_date, "%Y-%m-%d").date()

            if start > end:
                raise ValueError("start_date cannot be after end_date")

            delta = (end - start).days
            if delta > MAX_DATE_RANGE_DAYS:
                raise ValueError(
                    f"Date range too large: {delta} days. "
                    f"Maximum allowed: {MAX_DATE_RANGE_DAYS} days"
                )

        return self

    def to_params(self) -> dict:
        """Convert to yfinance-compatible parameters."""
        params = {
            "ticker": self.ticker,
            "interval": self.interval,
        }
        if self.start_date:
            params["start"] = self.start_date
        if self.end_date:
            params["end"] = self.end_date
        return params


# Type alias for backwards compatibility
ExtractionInput = ExtractionRequest


__all__ = ["ExtractionRequest", "ExtractionInput", "SUPPORTED_INTERVALS"]
