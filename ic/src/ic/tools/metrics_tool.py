"""Metrics calculation tool for financial data analysis."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from crewai.tools import BaseTool

from .storage import RAW_DIR, get_store

logger = logging.getLogger("metrics_agent.tool")


class MetricsInput(BaseModel):
    """Input schema for metrics calculation."""

    ticker: str = Field(..., description="Stock ticker symbol")
    data_source: Optional[str] = Field(
        None, description="Path to data file (optional, defaults to latest)"
    )
    metrics: Optional[List[str]] = Field(
        None,
        description=(
            "List of metrics to calculate. Defaults to all. "
            "Options: returns, volatility, moving_averages, rsi, macd, summary"
        ),
    )
    ma_windows: Optional[List[int]] = Field(
        [20, 50, 200], description="Moving average windows"
    )
    output_dir: Optional[str] = Field(None, description="Output directory for results")

    @field_validator("ma_windows", "metrics", mode="before")
    @classmethod
    def parse_list_from_string(cls, v):
        """Parse string input to list if needed."""
        if isinstance(v, str):
            # Try JSON parsing first
            try:
                parsed = json.loads(v)
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass

            # Try parsing as comma-separated list (for integers or strings)
            if "," in v:
                parts = [x.strip().strip("'\"") for x in v.split(",")]
                # Check if these look like integers
                try:
                    return [int(x) for x in parts]
                except ValueError:
                    return parts

            # Single value - try int first, then return as-is
            try:
                return [int(v)]
            except ValueError:
                return [v]
        return v


class MetricsResult(BaseModel):
    """Result of metrics calculation."""

    ticker: str
    calculated_metrics: List[str]
    output_files: Dict[str, str]
    summary: str


class FinancialMetricsCalculator:
    """Calculate key financial metrics from time series data."""

    def __init__(self, df: pd.DataFrame, ticker: str):
        self.df = df
        self.ticker = ticker
        self.close_col = "Close"
        self.open_col = "Open"
        self.high_col = "High"
        self.low_col = "Low"
        self.volume_col = "Volume"

    def calculate_returns(self) -> pd.DataFrame:
        """Calculate daily and cumulative returns."""
        df = self.df.copy()

        # Daily returns
        df["daily_return"] = df[self.close_col].pct_change()

        # Log returns for compounding
        df["log_return"] = np.log(df[self.close_col] / df[self.close_col].shift(1))

        # Cumulative returns
        df["cumulative_return"] = (1 + df["daily_return"]).cumprod() - 1

        return df

    def calculate_volatility(self, window: int = 20) -> pd.DataFrame:
        """Calculate rolling volatility."""
        df = self.df.copy()

        # Daily returns if not already calculated
        if "daily_return" not in df.columns:
            df["daily_return"] = df[self.close_col].pct_change()

        # Rolling volatility (annualized)
        df[f"volatility_{window}d"] = df["daily_return"].rolling(
            window=window
        ).std() * (252**0.5)

        # Average true range (ATR) for volatility
        if all(col in df.columns for col in [self.high_col, self.low_col]):
            df["tr"] = np.maximum(
                df[self.high_col] - df[self.low_col],
                np.maximum(
                    abs(df[self.high_col] - df[self.close_col].shift(1)),
                    abs(df[self.low_col] - df[self.close_col].shift(1)),
                ),
            )
            df[f"atr_{window}d"] = df["tr"].rolling(window=window).mean()

        return df

    def calculate_moving_averages(
        self, windows: List[int] = [20, 50, 200]
    ) -> pd.DataFrame:
        """Calculate simple and exponential moving averages."""
        df = self.df.copy()

        for window in windows:
            # Simple moving average
            df[f"sma_{window}"] = df[self.close_col].rolling(window=window).mean()

            # Exponential moving average
            df[f"ema_{window}"] = (
                df[self.close_col].ewm(span=window, adjust=False).mean()
            )

        return df

    def calculate_rsi(self, window: int = 14) -> pd.DataFrame:
        """Calculate Relative Strength Index."""
        df = self.df.copy()

        delta = df[self.close_col].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        avg_gain = gain.rolling(window=window).mean()
        avg_loss = loss.rolling(window=window).mean()

        rs = avg_gain / avg_loss
        df[f"rsi_{window}"] = 100 - (100 / (1 + rs))

        return df

    def calculate_macd(
        self, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> pd.DataFrame:
        """Calculate MACD (Moving Average Convergence Divergence)."""
        df = self.df.copy()

        # MACD line
        ema_fast = df[self.close_col].ewm(span=fast, adjust=False).mean()
        ema_slow = df[self.close_col].ewm(span=slow, adjust=False).mean()
        df["macd"] = ema_fast - ema_slow

        # Signal line
        df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()

        # Histogram
        df["macd_histogram"] = df["macd"] - df["macd_signal"]

        return df

    def calculate_bollinger_bands(
        self, window: int = 20, num_std: float = 2.0
    ) -> pd.DataFrame:
        """Calculate Bollinger Bands."""
        df = self.df.copy()

        sma = df[self.close_col].rolling(window=window).mean()
        std = df[self.close_col].rolling(window=window).std()

        df["bb_upper"] = sma + (std * num_std)
        df["bb_middle"] = sma
        df["bb_lower"] = sma - (std * num_std)

        # Position within bands
        df["bb_position"] = (df[self.close_col] - df["bb_lower"]) / (
            df["bb_upper"] - df["bb_lower"]
        )

        return df

    def calculate_summary_stats(self) -> Dict[str, Any]:
        """Calculate summary statistics."""
        df = self.df

        # Ensure we have daily returns
        if "daily_return" not in df.columns:
            df = self.calculate_returns()

        stats = {
            "ticker": self.ticker,
            "data_points": len(df),
            "date_range": {
                "start": df.index[0].isoformat()
                if hasattr(df.index[0], "isoformat")
                else str(df.index[0]),
                "end": df.index[-1].isoformat()
                if hasattr(df.index[-1], "isoformat")
                else str(df.index[-1]),
            },
            "price": {
                "current": float(df[self.close_col].iloc[-1]),
                "high": float(df[self.high_col].max())
                if self.high_col in df.columns
                else float(df[self.close_col].max()),
                "low": float(df[self.low_col].min())
                if self.low_col in df.columns
                else float(df[self.close_col].min()),
                "open": float(df[self.open_col].iloc[0])
                if self.open_col in df.columns
                else None,
            },
            "returns": {
                "daily_mean": float(df["daily_return"].mean()),
                "daily_std": float(df["daily_return"].std()),
                "annualized_return": float(df["daily_return"].mean() * 252),
                "annualized_volatility": float(df["daily_return"].std() * (252**0.5)),
                "max_drawdown": float(self._calculate_max_drawdown(df)),
                "best_day": float(df["daily_return"].max()),
                "worst_day": float(df["daily_return"].min()),
            },
            "volume": {
                "total": int(df[self.volume_col].sum())
                if self.volume_col in df.columns
                else None,
                "average": float(df[self.volume_col].mean())
                if self.volume_col in df.columns
                else None,
            },
        }

        return stats

    def _calculate_max_drawdown(self, df: pd.DataFrame) -> float:
        """Calculate maximum drawdown."""
        if "daily_return" not in df.columns:
            df = df.copy()
            df["daily_return"] = df[self.close_col].pct_change()

        cumulative = (1 + df["daily_return"]).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max

        return float(drawdown.min())


class MetricsCalculatorTool(BaseTool):
    """
    Calculate key financial metrics from time series data.

    Features:
    - Calculates returns (daily, cumulative, log)
    - Calculates volatility (rolling, annualized)
    - Calculates moving averages (SMA, EMA)
    - Calculates RSI, MACD, Bollinger Bands
    - Generates summary statistics
    - Exports to CSV, JSON formats
    """

    name: str = "metrics_calculator"
    description: str = (
        "Calculates financial metrics from time series data including returns, "
        "volatility, moving averages, RSI, MACD, Bollinger Bands, and summary statistics. "
        "Can export results to CSV and JSON formats."
    )
    args_schema: Type[BaseModel] = MetricsInput

    output_dir: Path = Path("data/metrics")

    def __init__(self, **data):
        super().__init__(**data)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _run(
        self,
        ticker: str,
        data_source: Optional[str] = None,
        metrics: Optional[List[str]] = None,
        ma_windows: Optional[List[int]] = None,
        output_dir: Optional[str] = None,
    ) -> str:
        """Execute metrics calculation."""
        import numpy as np

        # Default metrics to calculate
        if metrics is None:
            metrics = [
                "returns",
                "volatility",
                "moving_averages",
                "rsi",
                "macd",
                "bollinger_bands",
                "summary",
            ]

        if ma_windows is None:
            ma_windows = [20, 50, 200]

        # Load data
        df = self._load_data(ticker, data_source)
        if df is None:
            return f"ERROR: No data found for ticker {ticker}"

        # Initialize calculator
        calculator = FinancialMetricsCalculator(df, ticker)

        # Calculate requested metrics
        result_df = df.copy()

        calculated = []

        if "returns" in metrics:
            result_df = calculator.calculate_returns()
            calculated.append("returns")

        if "volatility" in metrics:
            result_df = calculator.calculate_volatility()
            calculated.append("volatility")

        if "moving_averages" in metrics:
            result_df = calculator.calculate_moving_averages(ma_windows)
            calculated.append("moving_averages")

        if "rsi" in metrics:
            result_df = calculator.calculate_rsi()
            calculated.append("rsi")

        if "macd" in metrics:
            result_df = calculator.calculate_macd()
            calculated.append("macd")

        if "bollinger_bands" in metrics:
            result_df = calculator.calculate_bollinger_bands()
            calculated.append("bollinger_bands")

        # Calculate summary statistics
        summary_stats = {}
        if "summary" in metrics:
            summary_stats = calculator.calculate_summary_stats()
            calculated.append("summary")

        # Export results
        output_path = Path(output_dir) if output_dir else self.output_dir
        output_path.mkdir(parents=True, exist_ok=True)

        output_files = {}

        # Save metrics DataFrame
        metrics_file = output_path / f"{ticker}_metrics.csv"
        result_df.to_csv(metrics_file)
        output_files["metrics_csv"] = str(metrics_file)

        # Save summary as JSON
        if summary_stats:
            summary_file = output_path / f"{ticker}_summary.json"
            with open(summary_file, "w") as f:
                json.dump(summary_stats, f, indent=2, default=str)
            output_files["summary_json"] = str(summary_file)

        # Format output
        return self._format_result(
            ticker=ticker,
            metrics=calculated,
            output_files=output_files,
            summary_stats=summary_stats,
        )

    def _load_data(
        self, ticker: str, data_source: Optional[str] = None
    ) -> Optional[pd.DataFrame]:
        """Load data from file or storage."""
        if data_source:
            path = Path(data_source)
            if path.exists():
                try:
                    return pd.read_csv(
                        path,
                        parse_dates=True,
                        index_col=0,
                        on_bad_lines="skip",
                        engine="python",
                    )
                except Exception as e:
                    logger.warning(f"Failed to load CSV {path}: {e}")
                    return None

        # Try to find latest data for ticker in raw or transformed directories
        search_dirs = [Path("data/raw"), Path("data/transformed")]

        all_files = []
        for search_dir in search_dirs:
            if search_dir.exists():
                all_files.extend(
                    sorted(
                        search_dir.glob("*.json"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                )

        for f in all_files:
            if ticker in f.stem:
                try:
                    artifact = get_store().load_raw_data(f)
                    data = artifact.get("data", [])
                    if data:
                        df = pd.DataFrame(data)
                        if "Date" in df.columns:
                            # Handle timezone-aware dates
                            df["Date"] = pd.to_datetime(df["Date"], utc=True)
                            df = df.set_index("Date")
                        return df
                except Exception as e:
                    logger.warning(f"Failed to load {f}: {e}")
                    continue

        return None

    def _format_result(
        self,
        ticker: str,
        metrics: List[str],
        output_files: Dict[str, str],
        summary_stats: Dict[str, Any],
    ) -> str:
        """Format the calculation result."""
        lines = [
            f"METRICS CALCULATION COMPLETE for {ticker}",
            f"Calculated metrics: {', '.join(metrics)}",
            "",
            "Output files:",
        ]

        for name, path in output_files.items():
            lines.append(f"  - {name}: {path}")

        if summary_stats:
            lines.extend(
                [
                    "",
                    "Summary Statistics:",
                    f"  Data points: {summary_stats.get('data_points', 'N/A')}",
                    f"  Current price: ${summary_stats.get('price', {}).get('current', 0):.2f}",
                    f"  Annualized return: {summary_stats.get('returns', {}).get('annualized_return', 0) * 100:.2f}%",
                    f"  Annualized volatility: {summary_stats.get('returns', {}).get('annualized_volatility', 0) * 100:.2f}%",
                    f"  Max drawdown: {summary_stats.get('returns', {}).get('max_drawdown', 0) * 100:.2f}%",
                ]
            )

        return "\n".join(lines)


class ReportGeneratorTool(BaseTool):
    """
    Generate formatted reports from metrics data.

    Features:
    - Create executive summary reports
    - Format data for downstream systems
    - Support multiple output formats
    """

    name: str = "report_generator"
    description: str = (
        "Generates formatted reports from calculated financial metrics. "
        "Creates executive summaries, formatted tables, and analysis narratives."
    )
    args_schema: Type[BaseModel] = MetricsInput

    def _run(
        self,
        ticker: str,
        data_source: Optional[str] = None,
        metrics: Optional[List[str]] = None,
        ma_windows: Optional[List[int]] = None,
        output_dir: Optional[str] = None,
    ) -> str:
        """Generate report from metrics."""
        # This would generate a comprehensive report
        # For now, delegate to metrics calculator
        calc_tool = MetricsCalculatorTool()
        return calc_tool._run(
            ticker=ticker,
            data_source=data_source,
            metrics=metrics,
            ma_windows=ma_windows,
            output_dir=output_dir,
        )


__all__ = [
    "MetricsCalculatorTool",
    "ReportGeneratorTool",
    "MetricsInput",
    "FinancialMetricsCalculator",
]
