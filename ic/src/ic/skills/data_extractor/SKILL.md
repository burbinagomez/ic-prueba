# Skill: Financial Data Extraction Agent

## Overview

This skill provides the knowledge and patterns for extracting financial data from Yahoo Finance using the `yfinance` library. It covers proper data retrieval, validation, error handling, and metadata tracking for auditability.

## When to Use This Skill

Use this skill when:
- Extracting stock prices, historical data, and market information
- Retrieving company fundamentals, earnings, and financial statements
- Fetching analyst ratings and price targets
- Building financial data pipelines with proper error handling
- Ensuring data quality and traceability

## Core Capabilities

### 1. Basic Stock Data Extraction

```python
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

class FinancialDataExtractor:
    """Extracts financial data from Yahoo Finance with validation and logging."""
    
    def get_stock_data(
        self, 
        ticker: str, 
        period: str = "1y",
        interval: str = "1d"
    ) -> Optional[Dict[str, Any]]:
        """
        Extract stock price data with validation.
        
        Args:
            ticker: Stock symbol (e.g., 'AAPL', 'MSFT')
            period: Data period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
            interval: Data interval (1m, 2m, 5m, 15m, 30m, 60m, 1d, 1wk, 1mo)
        
        Returns:
            Dictionary with price data and metadata
        """
        # Validate ticker format
        ticker = ticker.upper().strip()
        if not ticker or len(ticker) > 10:
            raise ValueError(f"Invalid ticker format: {ticker}")
        
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period=period, interval=interval)
            
            if df.empty:
                return None
            
            # Add metadata for audit trail
            return {
                "ticker": ticker,
                "data": df,
                "period": period,
                "interval": interval,
                "fetched_at": datetime.now().isoformat(),
                "records": len(df),
                "start_date": df.index.min().isoformat() if not df.empty else None,
                "end_date": df.index.max().isoformat() if not df.empty else None,
            }
        except Exception as e:
            raise RuntimeError(f"Failed to fetch data for {ticker}: {str(e)}")
```

### 2. Company Fundamentals

```python
def get_fundamentals(self, ticker: str) -> Dict[str, Any]:
    """Extract company fundamentals and financial metrics."""
    ticker = ticker.upper()
    stock = yf.Ticker(ticker)
    
    info = stock.info
    
    key_metrics = {
        "ticker": ticker,
        "company_name": info.get("shortName", info.get("longName")),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "market_cap": info.get("marketCap"),
        "pe_ratio": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "dividend_yield": info.get("dividendYield"),
        "eps": info.get("trailingEps"),
        "revenue": info.get("revenue"),
        "profit_margin": info.get("profitMargins"),
        "roe": info.get("returnOnEquity"),
        "debt_to_equity": info.get("debtToEquity"),
        "beta": info.get("beta"),
        "52_week_high": info.get("fiftyTwoWeekHigh"),
        "52_week_low": info.get("fiftyTwoWeekLow"),
        "analyst_target": info.get("targetMeanPrice"),
        "recommendation": info.get("recommendationKey"),
        "fetched_at": datetime.now().isoformat(),
    }
    
    return key_metrics
```

### 3. Earnings Data

```python
def get_earnings(self, ticker: str) -> Dict[str, Any]:
    """Extract earnings history and estimates."""
    ticker = ticker.upper()
    stock = yf.Ticker(ticker)
    
    # Get earnings dates
    earnings_dates = stock.earnings_dates
    earnings_dates = earnings_dates.head(8)  # Last 8 quarters
    
    # Get quarterly financials
    quarterly = stock.quarterly_income_stmt
    
    return {
        "ticker": ticker,
        "earnings_dates": earnings_dates.to_dict() if earnings_dates is not None else {},
        "quarterly_revenue": quarterly.loc["Total Revenue"].to_dict() if "Total Revenue" in quarterly.index else {},
        "quarterly_earnings": quarterly.loc["Net Income"].to_dict() if "Net Income" in quarterly.index else {},
        "fetched_at": datetime.now().isoformat(),
    }
```

### 4. Historical Prices with Validation

```python
def get_historical_prices(
    self,
    ticker: str,
    start_date: str,
    end_date: Optional[str] = None,
    auto_adjust: bool = True
) -> Any:
    """
    Get historical OHLCV data with proper validation.
    
    Args:
        ticker: Stock symbol
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD), defaults to today
        auto_adjust: Adjust for splits/dividends
    
    Returns:
        DataFrame with OHLCV data
    """
    ticker = ticker.upper()
    
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")
    
    # Validate dates
    try:
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        if start >= end:
            raise ValueError("start_date must be before end_date")
    except ValueError as e:
        raise ValueError(f"Invalid date format: {e}")
    
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=auto_adjust,
        progress=False
    )
    
    if df.empty:
        raise ValueError(f"No data returned for {ticker} between {start_date} and {end_date}")
    
    # Validate required columns
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Add quality metadata
    df.attrs["ticker"] = ticker
    df.attrs["fetched_at"] = datetime.now().isoformat()
    df.attrs["start_date"] = start_date
    df.attrs["end_date"] = end_date
    
    return df
```

### 5. Multiple Tickers (Portfolio)

```python
def get_portfolio_data(self, tickers: list[str], period: str = "1mo") -> Dict[str, Any]:
    """Fetch data for multiple tickers efficiently."""
    tickers = [t.upper().strip() for t in tickers]
    
    # Download all at once (more efficient)
    data = yf.download(
        tickers,
        period=period,
        progress=False,
        group_by="ticker"
    )
    
    result = {}
    for ticker in tickers:
        if ticker in data.columns.get_level_values(0):
            result[ticker] = data[ticker]
    
    return {
        "tickers": tickers,
        "data": result,
        "period": period,
        "fetched_at": datetime.now().isoformat(),
    }
```

## Best Practices

### Rate Limiting and Retry Logic

```python
import time
from functools import wraps
import logging

logger = logging.getLogger(__name__)

def retry_on_rate_limit(max_retries: int = 3, base_delay: float = 1.0):
    """Decorator for handling rate limits gracefully."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if "429" in str(e) or "rate limit" in str(e).lower():
                        delay = base_delay * (2 ** attempt)
                        logger.warning(f"Rate limited, retrying in {delay}s...")
                        time.sleep(delay)
                    else:
                        raise
            raise RuntimeError(f"Max retries exceeded for {func.__name__}")
        return wrapper
    return decorator
```

### Data Validation

```python
def validate_price_data(df: Any) -> bool:
    """Validate price data quality."""
    if df is None or df.empty:
        return False
    
    # Check for missing values
    if df["Close"].isna().any():
        logger.warning("Found missing Close prices")
        return False
    
    # Check for negative prices
    if (df[["Open", "High", "Low", "Close"]] < 0).any().any():
        logger.error("Found negative prices")
        return False
    
    # Check high >= low
    if (df["High"] < df["Low"]).any():
        logger.error("High < Low detected")
        return False
    
    return True
```

### Logging and Audit Trail

```python
def log_extraction(ticker: str, data_type: str, record_count: int, success: bool):
    """Log extraction for compliance and debugging."""
    logger.info(
        f"Extraction: ticker={ticker}, type={data_type}, "
        f"records={record_count}, success={success}"
    )
```

## Error Handling Patterns

| Error Type | Handling Strategy |
|------------|-------------------|
| Invalid ticker | Validate before request, raise ValueError |
| No data returned | Return None, log warning |
| Rate limit (429) | Exponential backoff, retry |
| Network timeout | Retry with timeout, raise after max retries |
| API change | Log error, provide fallback |

## Common Ticker Formats

- US stocks: `AAPL`, `MSFT`, `GOOGL`
- ETFs: `SPY`, `QQQ`, `VOO`
- Indices: `^GSPC` (S&P 500), `^DJI` (Dow Jones)
- Crypto: `BTC-USD`, `ETH-USD`
- Forex: `EURUSD=X`, `GBPUSD=X`
- International: `RELIANCE.NS` (India NSE), `7203.T` (Japan)

## Dependencies

```toml
# pyproject.toml
dependencies = [
    "yfinance>=0.2.0",
    "pandas>=2.0.0",
    "numpy>=1.24.0",
]
```

## Related Skills

- `data_transformer`: For cleaning and normalizing extracted data
- `metrics_analyst`: For calculating indicators from price data
- `reporting_analyst`: For generating reports from extracted data