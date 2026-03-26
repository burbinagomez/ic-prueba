"""Output generation tool for creating reports and structured outputs."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import pandas as pd
from pydantic import BaseModel, Field

from crewai.tools import BaseTool

logger = logging.getLogger("output_agent.tool")


class OutputInput(BaseModel):
    """Input schema for output generation."""

    ticker: str = Field(..., description="Stock ticker symbol")
    metrics_file: Optional[str] = Field(None, description="Path to metrics CSV file")
    summary_file: Optional[str] = Field(None, description="Path to summary JSON file")
    output_format: str = Field(
        "csv",
        description="Output format: csv, json, html, markdown",
    )
    include_charts: bool = Field(False, description="Include chart data in output")
    output_dir: Optional[str] = Field(None, description="Output directory for results")


class AggregatedOutput(BaseModel):
    """Aggregated output data structure."""

    ticker: str
    period: str
    total_records: int
    metrics_summary: Dict[str, Any]
    exports: List[str]


class OutputGenerator:
    """Generate various output formats from financial metrics."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("data/reports")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_csv(
        self,
        df: pd.DataFrame,
        filename: str,
        include_index: bool = True,
    ) -> str:
        """Generate CSV output."""
        filepath = self.output_dir / filename
        df.to_csv(filepath, index=include_index)
        logger.info(f"Generated CSV: {filepath}")
        return str(filepath)

    def generate_json(
        self,
        data: Dict[str, Any],
        filename: str,
        indent: int = 2,
    ) -> str:
        """Generate JSON output."""
        filepath = self.output_dir / filename
        with open(filepath, "w") as f:
            json.dump(data, f, indent=indent, default=str)
        logger.info(f"Generated JSON: {filepath}")
        return str(filepath)

    def generate_markdown_report(
        self,
        summary: Dict[str, Any],
        metrics_df: Optional[pd.DataFrame] = None,
        filename: Optional[str] = None,
    ) -> str:
        """Generate markdown executive report."""
        if filename is None:
            filename = f"{summary.get('ticker', 'report')}_summarize_report.md"

        filepath = self.output_dir / filename

        # Build markdown content
        content_lines = [
            f"# Financial Analysis Report: {summary.get('ticker', 'N/A')}",
            "",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Executive Summary",
            "",
        ]

        # Price summary
        price = summary.get("price", {})
        content_lines.extend(
            [
                "### Price Overview",
                "",
                f"- **Current Price:** ${price.get('current', 0):.2f}",
                f"- **Period High:** ${price.get('high', 0):.2f}",
                f"- **Period Low:** ${price.get('low', 0):.2f}",
                "",
            ]
        )

        # Returns summary
        returns = summary.get("returns", {})
        content_lines.extend(
            [
                "### Performance Metrics",
                "",
                f"- **Annualized Return:** {returns.get('annualized_return', 0) * 100:.2f}%",
                f"- **Annualized Volatility:** {returns.get('annualized_volatility', 0) * 100:.2f}%",
                f"- **Maximum Drawdown:** {returns.get('max_drawdown', 0) * 100:.2f}%",
                f"- **Best Day:** {returns.get('best_day', 0) * 100:.2f}%",
                f"- **Worst Day:** {returns.get('worst_day', 0) * 100:.2f}%",
                "",
            ]
        )

        # Volume summary
        volume = summary.get("volume", {})
        if volume:
            content_lines.extend(
                [
                    "### Trading Volume",
                    "",
                    f"- **Total Volume:** {volume.get('total', 0):,}",
                    f"- **Average Daily Volume:** {volume.get('average', 0):,.0f}",
                    "",
                ]
            )

        # Data info
        data_info = summary.get("data_points", 0)
        date_range = summary.get("date_range", {})
        content_lines.extend(
            [
                "### Data Coverage",
                "",
                f"- **Data Points:** {data_info:,}",
                f"- **Start Date:** {date_range.get('start', 'N/A')}",
                f"- **End Date:** {date_range.get('end', 'N/A')}",
                "",
            ]
        )

        # Key insights
        content_lines.extend(
            [
                "## Key Insights",
                "",
                self._generate_insights(summary),
                "",
            ]
        )

        # Technical indicators (if available in metrics)
        if metrics_df is not None:
            content_lines.extend(
                [
                    "## Technical Indicators Summary",
                    "",
                    self._generate_technical_summary(metrics_df),
                    "",
                ]
            )

        # Methodology
        content_lines.extend(
            [
                "## Methodology",
                "",
                "- Daily returns calculated as percentage change",
                "- Annualized metrics use 252 trading days",
                "- Volatility calculated as standard deviation of daily returns",
                "- Maximum drawdown measured from peak to trough",
                "",
                "## Data Export",
                "",
                "Raw metrics data available in CSV format.",
            ]
        )

        # Write file
        with open(filepath, "w") as f:
            f.write("\n".join(content_lines))

        logger.info(f"Generated Markdown report: {filepath}")
        return str(filepath)

    def _generate_insights(self, summary: Dict[str, Any]) -> str:
        """Generate key insights from summary data."""
        insights = []

        returns = summary.get("returns", {})
        annualized_return = returns.get("annualized_return", 0)
        volatility = returns.get("annualized_volatility", 0)
        max_dd = returns.get("max_drawdown", 0)

        # Performance insight
        if annualized_return > 0:
            insights.append(
                f"- The stock has delivered a positive annualized return "
                f"of {annualized_return * 100:.2f}% over the analysis period."
            )
        else:
            insights.append(
                f"- The stock has delivered a negative annualized return "
                f"of {abs(annualized_return) * 100:.2f}% over the analysis period."
            )

        # Risk insight
        risk_level = (
            "high" if volatility > 0.3 else "moderate" if volatility > 0.15 else "low"
        )
        insights.append(
            f"- The stock exhibits {risk_level} volatility "
            f"({volatility * 100:.2f}% annualized), indicating "
            f"{'higher' if volatility > 0.2 else 'moderate' if volatility > 0.1 else 'lower'} "
            f"risk compared to the broader market."
        )

        # Drawdown insight
        if abs(max_dd) > 0.2:
            insights.append(
                f"- Significant maximum drawdown of {abs(max_dd) * 100:.2f}% suggests "
                f"periods of substantial price decline during the analysis period."
            )
        else:
            insights.append(
                f"- Maximum drawdown of {abs(max_dd) * 100:.2f}% indicates "
                f"relatively controlled downside risk."
            )

        # Risk-adjusted insight
        if volatility > 0:
            sharpe_estimate = annualized_return / volatility
            if sharpe_estimate > 1:
                insights.append(
                    f"- Estimated risk-adjusted return (Sharpe-like ratio of {sharpe_estimate:.2f}) "
                    f"suggests favorable return per unit of risk."
                )
            else:
                insights.append(
                    f"- Estimated risk-adjusted return (Sharpe-like ratio of {sharpe_estimate:.2f}) "
                    f"indicates returns may not adequately compensate for risk taken."
                )

        return "\n".join(insights)

    def _generate_technical_summary(self, df: pd.DataFrame) -> str:
        """Generate technical indicators summary."""
        summary_lines = []

        # Moving averages
        sma_cols = [c for c in df.columns if c.startswith("sma_")]
        if sma_cols:
            latest = df.iloc[-1] if len(df) > 0 else None
            if latest is not None:
                summary_lines.append("**Moving Averages (latest values):**")
                for col in sma_cols:
                    if col in latest and pd.notna(latest[col]):
                        summary_lines.append(f"- {col.upper()}: ${latest[col]:.2f}")

        # RSI
        rsi_cols = [c for c in df.columns if c.startswith("rsi_")]
        if rsi_cols:
            latest = df.iloc[-1] if len(df) > 0 else None
            if latest is not None:
                rsi_col = rsi_cols[0]
                if rsi_col in latest and pd.notna(latest[rsi_col]):
                    rsi_val = latest[rsi_col]
                    signal = (
                        "overbought"
                        if rsi_val > 70
                        else "oversold"
                        if rsi_val < 30
                        else "neutral"
                    )
                    summary_lines.append(
                        f"**RSI ({rsi_col})**: {rsi_val:.2f} ({signal})"
                    )

        # MACD
        if "macd" in df.columns:
            latest = df.iloc[-1] if len(df) > 0 else None
            if latest is not None and pd.notna(latest.get("macd")):
                signal = "bullish" if latest["macd"] > 0 else "bearish"
                summary_lines.append(
                    f"**MACD**: {latest['macd']:.4f} (signal: {signal})"
                )

        # Bollinger Bands
        bb_cols = [c for c in df.columns if c.startswith("bb_")]
        if bb_cols:
            latest = df.iloc[-1] if len(df) > 0 else None
            if latest is not None:
                if "bb_position" in latest and pd.notna(latest["bb_position"]):
                    bb_pos = latest["bb_position"]
                    position = (
                        "upper band"
                        if bb_pos > 0.8
                        else "lower band"
                        if bb_pos < 0.2
                        else "middle"
                    )
                    summary_lines.append(
                        f"**Bollinger Band Position**: {bb_pos:.2f} ({position})"
                    )

        return (
            "\n".join(summary_lines)
            if summary_lines
            else "No technical indicators available."
        )


class OutputGeneratorTool(BaseTool):
    """
    Generate structured outputs from financial metrics.

    Features:
    - Export to multiple formats (CSV, JSON, Markdown)
    - Create executive summary reports
    - Generate aggregated data
    - Format for downstream systems
    """

    name: str = "output_generator"
    description: str = (
        "Generates structured outputs from financial metrics data. "
        "Creates CSV exports, JSON summaries, and markdown reports "
        "for downstream consumption."
    )
    args_schema: Type[BaseModel] = OutputInput

    def _run(
        self,
        ticker: str,
        metrics_file: Optional[str] = None,
        summary_file: Optional[str] = None,
        output_format: str = "csv",
        include_charts: bool = False,
        output_dir: Optional[str] = None,
    ) -> str:
        """Execute output generation."""
        # Load data
        df = None
        summary = {}

        if metrics_file and Path(metrics_file).exists():
            try:
                df = pd.read_csv(
                    metrics_file,
                    parse_dates=True,
                    index_col=0,
                    on_bad_lines="skip",
                    engine="python",
                )
            except Exception as e:
                logger.warning(f"Failed to load metrics CSV: {e}")

        if summary_file and Path(summary_file).exists():
            with open(summary_file, "r") as f:
                summary = json.load(f)

        # If no data provided, look in default locations
        if df is None:
            default_metrics = Path("data/metrics") / f"{ticker}_metrics.csv"
            if default_metrics.exists():
                try:
                    df = pd.read_csv(
                        default_metrics,
                        parse_dates=True,
                        index_col=0,
                        on_bad_lines="skip",
                        engine="python",
                    )
                except Exception as e:
                    logger.warning(f"Failed to load default metrics CSV: {e}")

        if not summary:
            default_summary = Path("data/metrics") / f"{ticker}_summary.json"
            if default_summary.exists():
                with open(default_summary, "r") as f:
                    summary = json.load(f)

        # Check for data
        if df is None and not summary:
            return f"ERROR: No metrics data found for {ticker}"

        # Initialize generator
        output_path = Path(output_dir) if output_dir else None
        generator = OutputGenerator(output_path)

        # Generate outputs
        export_files = []

        # CSV export
        if output_format in ("csv", "all"):
            csv_file = generator.generate_csv(df, f"{ticker}_export.csv")
            export_files.append(csv_file)

        # JSON export
        if output_format in ("json", "all"):
            # Convert DataFrame to dict if available
            if df is not None:
                json_data = {
                    "summary": summary,
                    "metrics": df.to_dict(orient="records"),
                    "metadata": {
                        "ticker": ticker,
                        "generated_at": datetime.now().isoformat(),
                    },
                }
            else:
                json_data = summary

            json_file = generator.generate_json(json_data, f"{ticker}_export.json")
            export_files.append(json_file)

        # Markdown report
        if output_format in ("markdown", "all"):
            md_file = generator.generate_markdown_report(
                summary, df, f"{ticker}_summarize_report.md"
            )
            export_files.append(md_file)

        # Format result
        return self._format_result(ticker, export_files, summary)

    def _format_result(
        self,
        ticker: str,
        export_files: List[str],
        summary: Dict[str, Any],
    ) -> str:
        """Format generation result."""
        lines = [
            f"OUTPUT GENERATION COMPLETE for {ticker}",
            "",
            "Generated files:",
        ]

        for f in export_files:
            lines.append(f"  - {f}")

        if summary:
            price = summary.get("price", {})
            returns = summary.get("returns", {})
            lines.extend(
                [
                    "",
                    "Quick Summary:",
                    f"  Price: ${price.get('current', 0):.2f}",
                    f"  Return: {returns.get('annualized_return', 0) * 100:.2f}%",
                    f"  Volatility: {returns.get('annualized_volatility', 0) * 100:.2f}%",
                ]
            )

        return "\n".join(lines)


__all__ = [
    "OutputGeneratorTool",
    "OutputGenerator",
    "OutputInput",
]
