"""yfinance extraction tool with retry logic and error handling."""

import logging
import time
from datetime import datetime
from typing import Type, Optional, Any

import yfinance
from pydantic import BaseModel, Field

from crewai.tools import BaseTool  # type: ignore[import-unresolved]

from .validation import ExtractionRequest
from .storage import ExtractionMetadata, get_store


logger = logging.getLogger("extract_agent.tool")


class ExtractionToolInput(BaseModel):
    """Input schema for the yfinance extraction tool."""

    ticker: str = Field(
        ..., description="Stock ticker symbol (e.g., AAPL, MSFT, ^GSPC)"
    )
    start_date: Optional[str] = Field(
        None, description="Start date in YYYY-MM-DD format"
    )
    end_date: Optional[str] = Field(None, description="End date in YYYY-MM-DD format")
    interval: str = Field("1d", description="Data interval (1d, 1h, 5m, 1m, etc.)")


class YFinanceExtractionTool(BaseTool):
    """
    Custom tool for extracting financial data from yfinance.

    Features:
    - Input validation
    - Retry with exponential backoff
    - Rate limiting handling
    - Raw data persistence with full audit trail
    """

    name: str = "yfinance_extraction"
    description: str = (
        "Extracts historical stock/financial data from yfinance. "
        "Validates inputs, handles errors, and stores raw data with traceability metadata. "
        "Supports tickers (AAPL, MSFT), indexes (^GSPC, ^DJI), and intervals (1d, 1h, 1m, etc.)."
    )
    args_schema: Type[BaseModel] = ExtractionToolInput

    # Retry configuration
    max_retries: int = 5
    base_delay: float = 0.5  # seconds
    max_delay: float = 30.0  # seconds

    def _run(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        interval: str = "1d",
    ) -> str:
        """
        Execute the extraction with retry logic.

        Returns a summary of the extraction including file path and row count.
        """
        start_time = time.time()

        # Validate input
        try:
            request = ExtractionRequest(
                ticker=ticker,
                start_date=start_date,
                end_date=end_date,
                interval=interval,
            )
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return self._format_error(str(e), "validation_error")

        # Initialize metadata
        yf_version = getattr(yfinance, "__version__", "unknown")
        metadata = ExtractionMetadata(
            request=request,
            status="running",
            yfinance_version=yf_version,
        )

        logger.info(
            f"Starting extraction for {request.ticker} with interval {request.interval}"
        )

        # Attempt extraction with retries
        last_error = None
        for attempt in range(self.max_retries):
            try:
                metadata.retry_count = attempt

                # Fetch data from yfinance
                data = self._fetch_data(request)

                # Check if data is empty
                if data is None or (hasattr(data, "empty") and data.empty):
                    metadata.status = "no_data"
                    metadata.error_message = (
                        f"No data available for ticker '{request.ticker}' "
                        f"with interval '{request.interval}' "
                        f"in the specified date range."
                    )
                    get_store().append_audit_log(metadata)
                    return self._format_error(metadata.error_message, "no_data")

                # Convert to dict for storage
                data_dict = self._dataframe_to_dict(data)
                row_count = len(data_dict) if isinstance(data_dict, list) else 0

                # Save raw data
                filepath = get_store().save_raw_data(data_dict, metadata)

                # Update metadata for success
                duration_ms = int((time.time() - start_time) * 1000)
                metadata.status = "success"
                metadata.duration_ms = duration_ms

                # Write audit log
                get_store().append_audit_log(metadata)

                logger.info(
                    f"Extraction successful for {request.ticker}: "
                    f"{row_count} rows, {duration_ms}ms, {attempt} retries"
                )

                return self._format_success(
                    ticker=request.ticker,
                    row_count=row_count,
                    filepath=str(filepath),
                    duration_ms=duration_ms,
                    interval=request.interval,
                )

            except Exception as e:
                error_type = type(e).__name__
                # Check for invalid symbol - don't retry these
                if "invalid" in str(e).lower() or "not found" in str(e).lower():
                    last_error = f"Invalid ticker symbol: {request.ticker}"
                    logger.warning(f"Invalid symbol {request.ticker}: {e}")
                    metadata.status = "invalid_ticker"
                    metadata.error_message = last_error
                    get_store().append_audit_log(metadata)
                    return self._format_error(last_error, "invalid_ticker")

                last_error = str(e)
                logger.warning(
                    f"Extraction attempt {attempt + 1}/{self.max_retries} failed "
                    f"for {request.ticker}: {error_type} - {last_error}"
                )

                # Check if we should retry
                if self._is_retryable(e):
                    delay = self._calculate_delay(attempt)
                    logger.info(f"Retrying in {delay:.1f}s...")
                    time.sleep(delay)
                    continue
                else:
                    # Non-retryable error
                    break

        # All retries exhausted
        metadata.status = "failed"
        metadata.error_message = last_error or "Unknown error"
        duration_ms = int((time.time() - start_time) * 1000)
        metadata.duration_ms = duration_ms
        get_store().append_audit_log(metadata)

        logger.error(
            f"Extraction failed for {request.ticker} after {self.max_retries} attempts"
        )
        return self._format_error(
            f"Extraction failed after {self.max_retries} attempts: {last_error}",
            "extraction_failed",
        )

    def _fetch_data(self, request: ExtractionRequest):
        """Fetch data from yfinance."""
        params = request.to_params()

        # Use download function for historical data
        ticker_obj = yfinance.Ticker(params["ticker"])
        data = ticker_obj.history(
            interval=params.get("interval", "1d"),
            start=params.get("start"),
            end=params.get("end"),
        )

        return data

    def _is_retryable(self, exception: Exception) -> bool:
        """Determine if an exception is retryable."""
        error_msg = str(exception).lower()

        # Network errors, timeouts, rate limits
        retryable_keywords = [
            "connection",
            "timeout",
            "timed out",
            "network",
            "429",
            "rate limit",
            "too many requests",
            "temporary failure",
            "service unavailable",
            "bad gateway",
            "gateway timeout",
        ]

        return any(kw in error_msg for kw in retryable_keywords)

    def _calculate_delay(self, attempt: int) -> float:
        """Calculate exponential backoff delay with jitter."""
        import random

        delay = self.base_delay * (2**attempt)
        # Add jitter (0-25% of delay)
        delay += delay * random.random() * 0.25
        return min(delay, self.max_delay)

    def _dataframe_to_dict(self, df) -> list:
        """Convert pandas DataFrame to list of dicts."""
        if df is None or (hasattr(df, "empty") and df.empty):
            return []

        # Reset index to include Date as a column
        df = df.reset_index()

        # Convert datetime to ISO strings
        for col in df.columns:
            if hasattr(df[col].dtype, "name") and "datetime" in str(df[col].dtype):
                df[col] = df[col].apply(
                    lambda x: x.isoformat() if x is not None else None
                )

        return df.to_dict(orient="records")

    def _format_success(
        self,
        ticker: str,
        row_count: int,
        filepath: str,
        duration_ms: int,
        interval: str,
    ) -> str:
        """Format successful extraction result."""
        return (
            f"SUCCESS: Extracted {row_count} rows for {ticker} "
            f"(interval: {interval}) in {duration_ms}ms. "
            f"Data saved to: {filepath}"
        )

    def _format_error(self, message: str, error_type: str) -> str:
        """Format error message."""
        return f"ERROR [{error_type}]: {message}"


__all__ = ["YFinanceExtractionTool", "ExtractionToolInput"]
