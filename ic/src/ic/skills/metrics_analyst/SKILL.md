# Skill: Financial Metrics Analyst Agent

## Tool Usage

When calling the `metrics_calculator` tool, ensure that list arguments like `ma_windows` are passed as actual Python lists, NOT as strings.

### Correct:
```python
ma_windows=[20, 50, 200]  # Pass as list
metrics=["returns", "volatility"]  # Pass as list
```

### Incorrect:
```python
ma_windows="[20, 50, 200]"  # DON'T pass as string
metrics='["returns", "volatility"]'  # DON'T pass as string
```

## Overview

This skill provides patterns for calculating financial metrics and technical indicators from time series data. It covers returns, volatility, moving averages, oscillators, and risk metrics.

## When to Use This Skill

Use this skill when:
- Calculating returns (simple, logarithmic, cumulative)
- Computing moving averages (SMA, EMA, WMA)
- Building technical indicators (RSI, MACD, Bollinger Bands)
- Analyzing volatility (standard deviation, ATR)
- Computing risk metrics (Sharpe, Sortino, beta)
- Creating comprehensive metric dashboards

## Core Capabilities

### 1. Returns Calculation

```python
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime

class FinancialMetricsAnalyst:
    """Calculates financial metrics and technical indicators."""
    
    def calculate_returns(
        self,
        df: pd.DataFrame,
        columns: List[str] = None
    ) -> pd.DataFrame:
        """
        Calculate various return metrics.
        
        Args:
            df: DataFrame with price data
            columns: Columns to calculate returns for
        
        Returns:
            DataFrame with added return columns
        """
        df = df.copy()
        
        if columns is None:
            columns = ["Close"]
        
        for col in columns:
            if col in df.columns:
                # Simple returns
                df[f"{col}_Return"] = df[col].pct_change()
                
                # Log returns
                df[f"{col}_Log_Return"] = np.log(df[col] / df[col].shift(1))
                
                # Cumulative returns
                df[f"{col}_Cumulative"] = (1 + df[f"{col}_Return"]).cumprod() - 1
        
        return df
    
    def calculate_period_returns(
        self,
        df: pd.DataFrame,
        periods: Dict[str, int] = None,
        column: str = "Close"
    ) -> pd.DataFrame:
        """Calculate returns for specific periods."""
        df = df.copy()
        
        if periods is None:
            periods = {
                "1d": 1,
                "1w": 5,
                "1m": 20,
                "3m": 60,
                "6m": 126,
                "1y": 252
            }
        
        for name, days in periods.items():
            df[f"Return_{name}"] = df[column].pct_change(days) * 100
        
        return df
```

### 2. Moving Averages

```python
def calculate_moving_averages(
    self,
    df: pd.DataFrame,
    column: str = "Close",
    windows: List[int] = None
) -> pd.DataFrame:
    """
    Calculate various moving averages.
    
    Args:
        df: DataFrame with price data
        column: Price column to use
        windows: List of window sizes
    
    Returns:
        DataFrame with moving average columns
    """
    df = df.copy()
    
    if windows is None:
        windows = [5, 10, 20, 50, 100, 200]
    
    for window in windows:
        # Simple Moving Average
        df[f"SMA_{window}"] = df[column].rolling(window=window).mean()
        
        # Exponential Moving Average
        df[f"EMA_{window}"] = df[column].ewm(span=window, adjust=False).mean()
        
        # Weighted Moving Average
        weights = np.arange(1, window + 1)
        df[f"WMA_{window}"] = df[column].rolling(window).apply(
            lambda x: np.dot(x, weights) / weights.sum(), raw=True
        )
    
    # Golden Cross (SMA 50 vs SMA 200)
    if 50 in windows and 200 in windows:
        df["Golden_Cross"] = (df["SMA_50"] > df["SMA_200"]).astype(int)
        df["Death_Cross"] = (df["SMA_50"] < df["SMA_200"]).astype(int)
    
    return df
```

### 3. RSI (Relative Strength Index)

```python
def calculate_rsi(
    self,
    df: pd.DataFrame,
    column: str = "Close",
    period: int = 14,
    overbought: float = 70,
    oversold: float = 30
) -> pd.DataFrame:
    """
    Calculate RSI and generate signals.
    
    Args:
        df: DataFrame with price data
        column: Price column
        period: RSI period
        overbought: Overbought threshold
        oversold: Oversold threshold
    
    Returns:
        DataFrame with RSI columns
    """
    df = df.copy()
    
    # Calculate price changes
    delta = df[column].diff()
    
    # Separate gains and losses
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    
    # Calculate average gains/losses (Wilder's smoothing)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    
    # Recalculate using smoothing factor
    alpha = 1 / period
    for i in range(period, len(df)):
        avg_gain.iloc[i] = alpha * gain.iloc[i] + (1 - alpha) * avg_gain.iloc[i-1]
        avg_loss.iloc[i] = alpha * loss.iloc[i] + (1 - alpha) * avg_loss.iloc[i-1]
    
    # Calculate RS and RSI
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    
    # RSI signals
    df["RSI_Signal"] = "neutral"
    df.loc[df["RSI"] > overbought, "RSI_Signal"] = "overbought"
    df.loc[df["RSI"] < oversold, "RSI_Signal"] = "oversold"
    
    # RSI divergence
    df["RSI_Trend"] = df["RSI"].apply(
        lambda x: "bullish" if x > 50 else "bearish"
    )
    
    return df
```

### 4. MACD (Moving Average Convergence Divergence)

```python
def calculate_macd(
    self,
    df: pd.DataFrame,
    column: str = "Close",
    fast: int = 12,
    slow: int = 26,
    signal: int = 9
) -> pd.DataFrame:
    """
    Calculate MACD indicator.
    
    Args:
        df: DataFrame with price data
        column: Price column
        fast: Fast EMA period
        slow: Slow EMA period
        signal: Signal line period
    
    Returns:
        DataFrame with MACD columns
    """
    df = df.copy()
    
    # Calculate EMAs
    ema_fast = df[column].ewm(span=fast, adjust=False).mean()
    ema_slow = df[column].ewm(span=slow, adjust=False).mean()
    
    # MACD line
    df["MACD"] = ema_fast - ema_slow
    
    # Signal line
    df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    
    # Histogram
    df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]
    
    # Crossover signals
    df["MACD_Crossover"] = 0
    df.loc[
        (df["MACD"] > df["MACD_Signal"]) & 
        (df["MACD"].shift(1) <= df["MACD_Signal"].shift(1)),
        "MACD_Crossover"
    ] = 1  # Bullish
    df.loc[
        (df["MACD"] < df["MACD_Signal"]) & 
        (df["MACD"].shift(1) >= df["MACD_Signal"].shift(1)),
        "MACD_Crossover"
    ] = -1  # Bearish
    
    # Zero line crossover
    df["MACD_Zero_Cross"] = 0
    df.loc[(df["MACD"] > 0) & (df["MACD"].shift(1) <= 0), "MACD_Zero_Cross"] = 1
    df.loc[(df["MACD"] < 0) & (df["MACD"].shift(1) >= 0), "MACD_Zero_Cross"] = -1
    
    return df
```

### 5. Bollinger Bands

```python
def calculate_bollinger_bands(
    self,
    df: pd.DataFrame,
    column: str = "Close",
    period: int = 20,
    std_dev: float = 2.0
) -> pd.DataFrame:
    """
    Calculate Bollinger Bands.
    
    Args:
        df: DataFrame with price data
        column: Price column
        period: Moving average period
        std_dev: Standard deviations for bands
    
    Returns:
        DataFrame with Bollinger Band columns
    """
    df = df.copy()
    
    # Middle band (SMA)
    df["BB_Middle"] = df[column].rolling(window=period).mean()
    
    # Standard deviation
    df["BB_Std"] = df[column].rolling(window=period).std()
    
    # Upper and lower bands
    df["BB_Upper"] = df["BB_Middle"] + (std_dev * df["BB_Std"])
    df["BB_Lower"] = df["BB_Middle"] - (std_dev * df["BB_Std"])
    
    # Bandwidth (trend indicator)
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Middle"] * 100
    
    # %B (position within bands)
    df["BB_Percent"] = (df[column] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])
    
    # Signals
    df["BB_Signal"] = "neutral"
    df.loc[df[column] > df["BB_Upper"], "BB_Signal"] = "overbought"
    df.loc[df[column] < df["BB_Lower"], "BB_Signal"] = "oversold"
    
    # Cleanup temp column
    df.drop("BB_Std", axis=1, inplace=True)
    
    return df
```

### 6. Average True Range (ATR)

```python
def calculate_atr(
    self,
    df: pd.DataFrame,
    period: int = 14
) -> pd.DataFrame:
    """
    Calculate Average True Range for volatility.
    
    Args:
        df: DataFrame with OHLC data
        period: ATR period
    
    Returns:
        DataFrame with ATR columns
    """
    df = df.copy()
    
    high = df["High"]
    low = df["Low"]
    close = df["Close"].shift(1)
    
    # True Range components
    tr1 = high - low
    tr2 = abs(high - close)
    tr3 = abs(low - close)
    
    # True Range (max of all three)
    df["TR"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    # ATR ( Wilder's smoothing)
    df["ATR"] = df["TR"].rolling(window=period).mean()
    
    # ATR as percentage
    df["ATR_Pct"] = (df["ATR"] / df["Close"]) * 100
    
    return df
```

### 7. Risk Metrics

```python
def calculate_risk_metrics(
    self,
    df: pd.DataFrame,
    returns_column: str = "Close_Return",
    risk_free_rate: float = 0.04  # 4% annual
) -> Dict[str, float]:
    """
    Calculate risk and performance metrics.
    
    Args:
        df: DataFrame with returns
        returns_column: Column containing returns
        risk_free_rate: Annual risk-free rate
    
    Returns:
        Dictionary of risk metrics
    """
    returns = df[returns_column].dropna()
    
    # Annualization factor
    annual_factor = 252
    
    # Mean return (annualized)
    mean_return = returns.mean() * annual_factor
    
    # Volatility (annualized)
    volatility = returns.std() * np.sqrt(annual_factor)
    
    # Sharpe Ratio
    sharpe = (mean_return - risk_free_rate) / volatility if volatility > 0 else 0
    
    # Sortino Ratio (downside risk only)
    downside_returns = returns[returns < 0]
    downside_std = downside_returns.std() * np.sqrt(annual_factor)
    sortino = (mean_return - risk_free_rate) / downside_std if downside_std > 0 else 0
    
    # Maximum Drawdown
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()
    
    # Calmar Ratio (return / max drawdown)
    calmar = abs(mean_return / max_drawdown) if max_drawdown != 0 else 0
    
    # Value at Risk (95%)
    var_95 = returns.quantile(0.05)
    
    # Conditional VaR (Expected Shortfall)
    cvar_95 = returns[returns <= var_95].mean()
    
    # Win Rate
    win_rate = (returns > 0).mean()
    
    # Profit Factor
    gross_profit = returns[returns > 0].sum()
    gross_loss = abs(returns[returns < 0].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    return {
        "mean_return_annual": mean_return,
        "volatility_annual": volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "calmar_ratio": calmar,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
    }
```

### 8. Volume Indicators

```python
def calculate_volume_metrics(
    self,
    df: pd.DataFrame
) -> pd.DataFrame:
    """Calculate volume-based metrics."""
    df = df.copy()
    
    # Volume SMA
    df["Volume_SMA_20"] = df["Volume"].rolling(window=20).mean()
    
    # Volume ratio
    df["Volume_Ratio"] = df["Volume"] / df["Volume_SMA_20"]
    
    # On-Balance Volume (OBV)
    df["OBV"] = (np.sign(df["Close"].diff()) * df["Volume"]).fillna(0).cumsum()
    
    # OBV moving average
    df["OBV_SMA"] = df["OBV"].rolling(window=20).mean()
    
    # Money Flow
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    money_flow = typical_price * df["Volume"]
    df["Money_Flow"] = money_flow
    
    # Accumulation/Distribution
    multiplier = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (df["High"] - df["Low"])
    multiplier = multiplier.fillna(0)
    df["A/D"] = (multiplier * df["Volume"]).cumsum()
    
    return df
```

## Complete Metrics Calculation

```python
def calculate_all_metrics(
    self,
    df: pd.DataFrame,
    include_all: bool = True
) -> pd.DataFrame:
    """
    Calculate comprehensive metrics.
    
    Args:
        df: DataFrame with raw price data
        include_all: Calculate all available metrics
    
    Returns:
        DataFrame with all calculated metrics
    """
    df = df.copy()
    
    # Returns
    df = self.calculate_returns(df)
    
    # Moving averages
    df = self.calculate_moving_averages(df)
    
    # RSI
    df = self.calculate_rsi(df)
    
    # MACD
    df = self.calculate_macd(df)
    
    # Bollinger Bands
    df = self.calculate_bollinger_bands(df)
    
    # ATR
    df = self.calculate_atr(df)
    
    # Volume metrics
    df = self.calculate_volume_metrics(df)
    
    # Add metadata
    df.attrs["metrics_calculated_at"] = datetime.now().isoformat()
    df.attrs["metrics_version"] = "1.0"
    
    return df
```

## Signal Generation

```python
def generate_signals(
    self,
    df: pd.DataFrame
) -> pd.DataFrame:
    """Generate combined trading signals from all indicators."""
    df = df.copy()
    
    signals = []
    
    for idx in df.index:
        buy_signals = []
        sell_signals = []
        
        # RSI signals
        if pd.notna(df.loc[idx, "RSI_Signal"]):
            if df.loc[idx, "RSI_Signal"] == "oversold":
                buy_signals.append("RSI")
            elif df.loc[idx, "RSI_Signal"] == "overbought":
                sell_signals.append("RSI")
        
        # MACD signals
        if pd.notna(df.loc[idx, "MACD_Crossover"]):
            if df.loc[idx, "MACD_Crossover"] == 1:
                buy_signals.append("MACD")
            elif df.loc[idx, "MACD_Crossover"] == -1:
                sell_signals.append("MACD")
        
        # Bollinger Band signals
        if pd.notna(df.loc[idx, "BB_Signal"]):
            if df.loc[idx, "BB_Signal"] == "oversold":
                buy_signals.append("BB")
            elif df.loc[idx, "BB_Signal"] == "overbought":
                sell_signals.append("BB")
        
        # Combine signals
        if len(buy_signals) >= 2:
            signals.append("strong_buy")
        elif buy_signals:
            signals.append("buy")
        elif len(sell_signals) >= 2:
            signals.append("strong_sell")
        elif sell_signals:
            signals.append("sell")
        else:
            signals.append("neutral")
    
    df["Combined_Signal"] = signals
    
    return df
```

## Dependencies

```toml
# pyproject.toml
dependencies = [
    "pandas>=2.0.0",
    "numpy>=1.24.0",
]
```

## Related Skills

- `data_extractor`: Source of raw price data
- `data_transformer`: Cleans data before metrics calculation
- `reporting_analyst`: Creates reports from calculated metrics