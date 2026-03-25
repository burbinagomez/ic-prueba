"""Tests for input validation."""

import pytest
from pydantic import ValidationError

from ic.tools.validation import ExtractionRequest, SUPPORTED_INTERVALS


class TestExtractionRequest:
    """Test cases for ExtractionRequest validation."""

    def test_valid_ticker(self):
        """Valid ticker symbols should pass validation."""
        req = ExtractionRequest(ticker="AAPL", interval="1d")
        assert req.ticker == "AAPL"

    def test_valid_ticker_with_dot(self):
        """Tickers with dots (indexes) should pass."""
        req = ExtractionRequest(ticker="^GSPC", interval="1d")
        assert req.ticker == "^GSPC"

    def test_valid_ticker_with_hyphen(self):
        """Tickers with hyphens should pass."""
        req = ExtractionRequest(ticker="BRK-A", interval="1d")
        assert req.ticker == "BRK-A"

    def test_valid_ticker_lowercase_converted(self):
        """Lowercase tickers should be converted to uppercase."""
        req = ExtractionRequest(ticker="aapl", interval="1d")
        assert req.ticker == "AAPL"

    def test_invalid_ticker_special_chars(self):
        """Invalid characters in ticker should fail."""
        with pytest.raises(ValidationError) as exc_info:
            ExtractionRequest(ticker="AAPL@!", interval="1d")

        errors = exc_info.value.errors()
        assert any("Invalid ticker format" in str(e["msg"]) for e in errors)

    def test_invalid_ticker_too_long(self):
        """Ticker exceeding 10 chars should fail."""
        with pytest.raises(ValidationError) as exc_info:
            ExtractionRequest(ticker="AAPL1234567", interval="1d")

        errors = exc_info.value.errors()
        assert any("Invalid ticker format" in str(e["msg"]) for e in errors)

    def test_valid_interval(self):
        """All supported intervals should pass."""
        for interval in SUPPORTED_INTERVALS:
            req = ExtractionRequest(ticker="AAPL", interval=interval)
            assert req.interval == interval

    def test_invalid_interval(self):
        """Invalid interval should fail."""
        with pytest.raises(ValidationError) as exc_info:
            ExtractionRequest(ticker="AAPL", interval="1y")

        errors = exc_info.value.errors()
        assert any("Unsupported interval" in str(e["msg"]) for e in errors)

    def test_valid_date_format(self):
        """Valid date format should pass."""
        req = ExtractionRequest(
            ticker="AAPL", start_date="2023-01-01", end_date="2023-12-31", interval="1d"
        )
        assert req.start_date == "2023-01-01"
        assert req.end_date == "2023-12-31"

    def test_invalid_date_format(self):
        """Invalid date format should fail."""
        with pytest.raises(ValidationError) as exc_info:
            ExtractionRequest(
                ticker="AAPL",
                start_date="01-01-2023",  # Wrong format
                interval="1d",
            )

        errors = exc_info.value.errors()
        assert any("Invalid date format" in str(e["msg"]) for e in errors)

    def test_start_after_end(self):
        """Start date after end date should fail."""
        with pytest.raises(ValidationError) as exc_info:
            ExtractionRequest(
                ticker="AAPL",
                start_date="2023-12-31",
                end_date="2023-01-01",
                interval="1d",
            )

        errors = exc_info.value.errors()
        assert any(
            "start_date cannot be after end_date" in str(e["msg"]) for e in errors
        )

    def test_date_range_too_large(self):
        """Date range exceeding 5 years should fail."""
        with pytest.raises(ValidationError) as exc_info:
            ExtractionRequest(
                ticker="AAPL",
                start_date="2018-01-01",
                end_date="2024-01-01",
                interval="1d",
            )

        errors = exc_info.value.errors()
        assert any("Date range too large" in str(e["msg"]) for e in errors)

    def test_to_params(self):
        """to_params should return yfinance-compatible dict."""
        req = ExtractionRequest(
            ticker="AAPL", start_date="2023-01-01", end_date="2023-12-31", interval="1h"
        )

        params = req.to_params()

        assert params["ticker"] == "AAPL"
        assert params["start"] == "2023-01-01"
        assert params["end"] == "2023-12-31"
        assert params["interval"] == "1h"

    def test_to_params_optional_dates(self):
        """to_params should handle missing dates."""
        req = ExtractionRequest(ticker="AAPL", interval="1d")

        params = req.to_params()

        assert params["ticker"] == "AAPL"
        assert "start" not in params
        assert "end" not in params


class TestSupportedIntervals:
    """Test that expected intervals are supported."""

    def test_common_intervals_present(self):
        """Common intervals should be in SUPPORTED_INTERVALS."""
        common = ["1m", "5m", "15m", "1h", "1d", "1wk", "1mo"]
        for interval in common:
            assert interval in SUPPORTED_INTERVALS, f"{interval} should be supported"
