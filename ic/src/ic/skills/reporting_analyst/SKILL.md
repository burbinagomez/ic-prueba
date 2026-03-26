# Skill: Financial Reporting Analyst Agent

## Overview

This skill provides patterns for generating comprehensive financial reports from extracted and transformed data. It covers report generation, formatting, visualization, and export capabilities.

## When to Use This Skill

Use this skill when:
- Creating financial analysis reports
- Generating executive summaries from metrics
- Building formatted output with tables and charts
- Exporting reports to multiple formats (Markdown, HTML, PDF)
- Combining data from multiple sources
- Creating automated report templates

## Core Capabilities

### 1. Report Generation Framework

```python
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import json

class FinancialReportingAnalyst:
    """Generates comprehensive financial reports."""
    
    def __init__(self):
        self.report_sections = []
        self.metadata = {}
    
    def create_report(
        self,
        ticker: str,
        price_data: pd.DataFrame,
        metrics: Dict[str, Any],
        risk_metrics: Dict[str, float] = None,
        format: str = "markdown"
    ) -> str:
        """
        Create a comprehensive financial report.
        
        Args:
            ticker: Stock symbol
            price_data: Historical price data
            metrics: Calculated metrics from metrics_analyst
            risk_metrics: Risk metrics dictionary
            format: Output format (markdown, html, text)
        
        Returns:
            Formatted report string
        """
        self.report_sections = []
        self.metadata = {
            "ticker": ticker.upper(),
            "generated_at": datetime.now().isoformat(),
            "data_range": {
                "start": price_data.index.min().isoformat() if not price_data.empty else None,
                "end": price_data.index.max().isoformat() if not price_data.empty else None,
            }
        }
        
        # Build report sections
        self._add_header()
        self._add_executive_summary(price_data, metrics, risk_metrics)
        self._add_price_analysis(price_data)
        self._add_technical_indicators(metrics)
        if risk_metrics:
            self._add_risk_assessment(risk_metrics)
        self._add_recommendations(metrics, risk_metrics)
        self._add_appendix(price_data)
        
        # Format output
        if format == "html":
            return self._to_html()
        elif format == "json":
            return self._to_json()
        else:
            return self._to_markdown()
    
    def _add_header(self):
        """Add report header."""
        self.report_sections.append(f"""# Financial Analysis Report
**Ticker:** {self.metadata['ticker']}
**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Data Period:** {self.metadata['data_range']['start'][:10]} to {self.metadata['data_range']['end'][:10]}

---

""")
    
    def _add_executive_summary(
        self,
        price_data: pd.DataFrame,
        metrics: Dict[str, Any],
        risk_metrics: Dict[str, float]
    ):
        """Add executive summary section."""
        
        # Get latest values
        latest_price = price_data["Close"].iloc[-1] if not price_data.empty else 0
        first_price = price_data["Close"].iloc[0] if not price_data.empty else 0
        total_return = ((latest_price - first_price) / first_price * 100) if first_price > 0 else 0
        
        # Determine overall signal
        signal = "Neutral"
        if "RSI" in metrics and metrics.get("RSI", 50) < 30:
            signal = "Bullish (Oversold)"
        elif "RSI" in metrics and metrics.get("RSI", 50) > 70:
            signal = "Bearish (Overbought)"
        
        if risk_metrics and risk_metrics.get("sharpe_ratio", 0) > 1:
            signal = f"Strong {signal}"
        
        summary = f"""## Executive Summary

| Metric | Value |
|--------|-------|
| **Current Price** | ${latest_price:.2f} |
| **Period Return** | {total_return:+.2f}% |
| **Overall Signal** | {signal} |
| **Analysis Date** | {datetime.now().strftime('%Y-%m-%d')} |

**Key Findings:**
- Price has {'increased' if total_return > 0 else 'decreased'} by {abs(total_return):.1f}% over the analysis period
- Current RSI: {metrics.get('RSI', 'N/A'):.1f} - {metrics.get('RSI_Signal', 'neutral').title()}
- Sharpe Ratio: {risk_metrics.get('sharpe_ratio', 'N/A'):.2f if isinstance(risk_metrics.get('sharpe_ratio'), float) else 'N/A'}

---

"""
        self.report_sections.append(summary)
```

### 2. Price Analysis Section

```python
def _add_price_analysis(self, price_data: pd.DataFrame):
    """Add price analysis section."""
    
    if price_data.empty:
        return
    
    # Calculate statistics
    stats = {
        "Current": price_data["Close"].iloc[-1],
        "High": price_data["High"].max(),
        "Low": price_data["Low"].min(),
        "Mean": price_data["Close"].mean(),
        "Median": price_data["Close"].median(),
        "Std Dev": price_data["Close"].std(),
        "Volume Avg": price_data["Volume"].mean(),
    }
    
    # Recent performance
    returns = price_data["Close"].pct_change()
    recent_periods = {
        "1 Week": 5,
        "1 Month": 20,
        "3 Months": 60,
    }
    
    recent_performance = []
    for period_name, days in recent_periods.items():
        if len(price_data) >= days:
            ret = (price_data["Close"].iloc[-1] / price_data["Close"].iloc[-days] - 1) * 100
            recent_performance.append(f"- **{period_name}:** {ret:+.2f}%")
    
    section = f"""## Price Analysis

### Current Statistics

| Statistic | Value |
|-----------|-------|
| Current Price | ${stats['Current']:.2f} |
| Period High | ${stats['High']:.2f} |
| Period Low | ${stats['Low']:.2f} |
| Mean Price | ${stats['Mean']:.2f} |
| Median Price | ${stats['Median']:.2f} |
| Std Deviation | ${stats['Std Dev']:.2f} |
| Avg Volume | {stats['Volume Avg']:,.0f} |

### Recent Performance

{chr(10).join(recent_performance)}

### Price Range Analysis

- **52-Week High:** ${stats['High']:.2f}
- **52-Week Low:** ${stats['Low']:.2f}
- **Distance from High:** {((stats['Current'] - stats['High']) / stats['High'] * 100):.1f}%
- **Distance from Low:** {((stats['Current'] - stats['Low']) / stats['Low'] * 100):+.1f}%

---

"""
    self.report_sections.append(section)
```

### 3. Technical Indicators Section

```python
def _add_technical_indicators(self, metrics: Dict[str, Any]):
    """Add technical analysis section."""
    
    section = "## Technical Indicators\n\n"
    
    # RSI
    rsi = metrics.get("RSI")
    rsi_signal = metrics.get("RSI_Signal", "neutral")
    if rsi:
        section += f"""### RSI (Relative Strength Index)
- **Value:** {rsi:.2f}
- **Signal:** {rsi_signal.title()}
- **Interpretation:** {'Oversold - potential buy opportunity' if rsi < 30 else 'Overbought - potential sell signal' if rsi > 70 else 'Neutral - no clear signal'}

"""
    
    # MACD
    macd = metrics.get("MACD")
    macd_signal = metrics.get("MACD_Signal")
    if macd is not None and macd_signal is not None:
        crossover = metrics.get("MACD_Crossover", 0)
        section += f"""### MACD (Moving Average Convergence Divergence)
- **MACD Line:** {macd:.4f}
- **Signal Line:** {macd_signal:.4f}
- **Histogram:** {metrics.get('MACD_Histogram', 0):.4f}
- **Signal:** {'Bullish Crossover' if crossover == 1 else 'Bearish Crossover' if crossover == -1 else 'Neutral'}

"""
    
    # Moving Averages
    sma_cols = [c for c in metrics.keys() if c.startswith("SMA_")]
    if sma_cols:
        section += "### Moving Averages\n\n"
        section += "| Period | Value |\n|--------|-------|\n"
        for col in sorted(sma_cols):
            val = metrics.get(col)
            if val:
                period = col.replace("SMA_", "")
                section += f"| SMA {period} | ${val:.2f} |\n"
        section += "\n"
    
    # Bollinger Bands
    if "BB_Upper" in metrics:
        section += f"""### Bollinger Bands
- **Upper Band:** ${metrics.get('BB_Upper', 0):.2f}
- **Middle Band:** ${metrics.get('BB_Middle', 0):.2f}
- **Lower Band:** ${metrics.get('BB_Lower', 0):.2f}
- **%B:** {metrics.get('BB_Percent', 0):.2f}
- **Bandwidth:** {metrics.get('BB_Width', 0):.2f}%

"""
    
    # ATR
    if "ATR" in metrics:
        section += f"""### Average True Range (ATR)
- **ATR:** ${metrics.get('ATR', 0):.2f}
- **ATR %:** {metrics.get('ATR_Pct', 0):.2f}%

"""
    
    section += "---\n\n"
    self.report_sections.append(section)
```

### 4. Risk Assessment Section

```python
def _add_risk_assessment(self, risk_metrics: Dict[str, float]):
    """Add risk assessment section."""
    
    section = "## Risk Assessment\n\n"
    
    # Risk Level
    sharpe = risk_metrics.get("sharpe_ratio", 0)
    max_dd = abs(risk_metrics.get("max_drawdown", 0))
    
    if sharpe > 1.5 and max_dd < 0.1:
        risk_level = "Low"
    elif sharpe > 0.5 and max_dd < 0.2:
        risk_level = "Moderate"
    else:
        risk_level = "High"
    
    section += f"""### Risk Profile
- **Risk Level:** {risk_level}
- **Sharpe Ratio:** {sharpe:.2f} ({'Excellent' if sharpe > 1.5 else 'Good' if sharpe > 1 else 'Fair' if sharpe > 0.5 else 'Poor'})
- **Sortino Ratio:** {risk_metrics.get('sortino_ratio', 0):.2f}
- **Max Drawdown:** {max_dd * 100:.2f}%
- **Calmar Ratio:** {risk_metrics.get('calmar_ratio', 0):.2f}

### Value at Risk
- **VaR (95%):** {risk_metrics.get('var_95', 0) * 100:.2f}%
- **CVaR (95%):** {risk_metrics.get('cvar_95', 0) * 100:.2f}%

### Performance Metrics
- **Win Rate:** {risk_metrics.get('win_rate', 0) * 100:.1f}%
- **Profit Factor:** {risk_metrics.get('profit_factor', 0):.2f}

"""
    
    # Risk interpretation
    section += "### Risk Interpretation\n\n"
    
    if max_dd > 0.2:
        section += "- High maximum drawdown indicates significant potential for losses\n"
    if sharpe < 0.5:
        section += "- Low Sharpe ratio suggests risk-adjusted returns are below average\n"
    if risk_metrics.get("var_95", 0) < -0.05:
        section += "- High VaR indicates meaningful daily downside risk\n"
    
    if sharpe > 1 and max_dd < 0.15:
        section += "- Strong risk-adjusted returns with manageable drawdowns\n"
    
    section += "\n---\n\n"
    self.report_sections.append(section)
```

### 5. Recommendations Section

```python
def _add_recommendations(
    self,
    metrics: Dict[str, Any],
    risk_metrics: Dict[str, float] = None
):
    """Add recommendations section."""
    
    section = "## Recommendations\n\n"
    
    # Calculate recommendation scores
    buy_signals = 0
    sell_signals = 0
    
    # RSI
    if metrics.get("RSI", 50) < 30:
        buy_signals += 1
    elif metrics.get("RSI", 50) > 70:
        sell_signals += 1
    
    # MACD
    if metrics.get("MACD_Crossover", 0) == 1:
        buy_signals += 1
    elif metrics.get("MACD_Crossover", 0) == -1:
        sell_signals += 1
    
    # Bollinger
    if metrics.get("BB_Signal") == "oversold":
        buy_signals += 1
    elif metrics.get("BB_Signal") == "overbought":
        sell_signals += 1
    
    # Moving average trend
    sma_50 = metrics.get("SMA_50")
    sma_200 = metrics.get("SMA_200")
    if sma_50 and sma_200:
        if sma_50 > sma_200:
            buy_signals += 1
        else:
            sell_signals += 1
    
    # Determine overall recommendation
    if buy_signals >= 3:
        recommendation = "STRONG BUY"
        rationale = "Multiple technical indicators suggest strong upward momentum"
    elif buy_signals >= 2:
        recommendation = "BUY"
        rationale = "Technical indicators are leaning bullish"
    elif sell_signals >= 3:
        recommendation = "STRONG SELL"
        rationale = "Multiple technical indicators suggest downward pressure"
    elif sell_signals >= 2:
        recommendation = "SELL"
        rationale = "Technical indicators are leaning bearish"
    else:
        recommendation = "HOLD"
        rationale = "Mixed signals suggest waiting for clearer direction"
    
    section += f"""### Overall Recommendation: **{recommendation}**

{rationale}

#### Signal Breakdown
- Buy Signals: {buy_signals}
- Sell Signals: {sell_signals}

#### Key Considerations

"""
    
    # Add specific considerations
    if metrics.get("RSI"):
        rsi = metrics.get("RSI")
        if rsi < 40:
            section += f"- RSI at {rsi:.0f} suggests oversold conditions\n"
        elif rsi > 60:
            section += f"- RSI at {rsi:.0f} suggests overbought conditions\n"
    
    if risk_metrics:
        if risk_metrics.get("sharpe_ratio", 0) > 1:
            section += f"- Strong risk-adjusted returns (Sharpe: {risk_metrics['sharpe_ratio']:.2f})\n"
        if risk_metrics.get("max_drawdown", 0) < -0.1:
            section += f"- Manageable drawdown risk (Max DD: {abs(risk_metrics['max_drawdown']) * 100:.1f}%)\n"
    
    section += "\n*Note: This is technical analysis only. Not financial advice.*\n\n"
    self.report_sections.append(section)
```

### 6. Appendix Section

```python
def _add_appendix(self, price_data: pd.DataFrame):
    """Add appendix with data tables."""
    
    section = "## Appendix\n\n"
    
    # Recent price data
    recent = price_data.tail(10).copy()
    recent["Return"] = recent["Close"].pct_change() * 100
    
    section += "### Recent Price Data (Last 10 Days)\n\n"
    section += "| Date | Open | High | Low | Close | Volume | Return |\n"
    section += "|------|------|------|-----|-------|--------|--------|\n"
    
    for idx, row in recent.iterrows():
        date = idx.strftime("%Y-%m-%d")
        ret = row.get("Return", 0)
        ret_str = f"{ret:+.2f}%" if pd.notna(ret) else "-"
        section += f"| {date} | ${row['Open']:.2f} | ${row['High']:.2f} | ${row['Low']:.2f} | ${row['Close']:.2f} | {int(row['Volume']):,} | {ret_str} |\n"
    
    section += "\n### Report Metadata\n\n"
    section += f"- Generated: {datetime.now().isoformat()}\n"
    section += f"- Data points: {len(price_data)}\n"
    section += f"- Analysis version: 1.0\n"
    
    self.report_sections.append(section)
```

### 7. Output Formatting

```python
def _to_markdown(self) -> str:
    """Convert to Markdown format."""
    return "".join(self.report_sections)

def _to_html(self) -> str:
    """Convert to HTML format."""
    html = """<!DOCTYPE html>
<html>
<head>
    <title>Financial Analysis Report</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 900px; margin: 40px auto; padding: 20px; }
        table { border-collapse: collapse; width: 100%; margin: 10px 0; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
        h1 { color: #333; }
        h2 { color: #555; border-bottom: 1px solid #eee; padding-bottom: 10px; }
        code { background: #f4f4f4; padding: 2px 6px; }
    </style>
</head>
<body>
"""
    # Simple markdown to HTML conversion
    content = "".join(self.report_sections)
    # Replace markdown with basic HTML
    content = content.replace("# ", "<h1>").replace("\n## ", "</h1>\n<h2>").replace("### ", "</h2>\n<h3>")
    content = content.replace("**", "<strong>").replace("|", "</td><td>")
    content = content.replace("\n", "<br>\n")
    
    html += content
    html += "</body></html>"
    return html

def _to_json(self) -> str:
    """Convert to JSON format."""
    return json.dumps({
        "metadata": self.metadata,
        "sections": self.report_sections
    }, indent=2)
```

### 8. Multi-Ticker Report

```python
def create_portfolio_report(
    self,
    tickers: List[str],
    data: Dict[str, pd.DataFrame],
    metrics_dict: Dict[str, Dict[str, Any]]
) -> str:
    """Create portfolio-wide report."""
    
    report = f"# Portfolio Analysis Report\n"
    report += f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    report += f"**Tickers:** {', '.join(tickers)}\n\n---\n\n"
    
    # Summary table
    report += "## Portfolio Summary\n\n"
    report += "| Ticker | Current Price | Period Return | RSI | Signal |\n"
    report += "|--------|--------------|---------------|-----|--------|\n"
    
    for ticker in tickers:
        if ticker in data and ticker in metrics_dict:
            df = data[ticker]
            m = metrics_dict[ticker]
            
            current = df["Close"].iloc[-1] if not df.empty else 0
            first = df["Close"].iloc[0] if not df.empty else 0
            ret = (current / first - 1) * 100 if first > 0 else 0
            rsi = m.get("RSI", 0)
            signal = m.get("RSI_Signal", "neutral")
            
            report += f"| {ticker} | ${current:.2f} | {ret:+.1f}% | {rsi:.0f} | {signal} |\n"
    
    report += "\n---\n\n"
    
    # Individual analysis
    for ticker in tickers:
        if ticker in data and ticker in metrics_dict:
            df = data[ticker]
            m = metrics_dict[ticker]
            
            report += f"## {ticker} Analysis\n\n"
            report += self._generate_ticker_summary(df, m)
            report += "\n\n"
    
    return report

def _generate_ticker_summary(self, df: pd.DataFrame, metrics: Dict) -> str:
    """Generate brief summary for a ticker."""
    
    current = df["Close"].iloc[-1] if not df.empty else 0
    high = df["High"].max() if not df.empty else 0
    low = df["Low"].min() if not df.empty else 0
    
    return f"""- Current: ${current:.2f}
- Period Range: ${low:.2f} - ${high:.2f}
- RSI: {metrics.get('RSI', 0):.0f}
- Signal: {metrics.get('RSI_Signal', 'neutral')}
"""
```

## Report Export

```python
def export_report(self, report: str, filepath: str, format: str = "markdown"):
    """Export report to file."""
    
    if format == "html":
        filepath = filepath.replace(".md", ".html")
    elif format == "json":
        filepath = filepath.replace(".md", ".json")
    
    with open(filepath, "w") as f:
        f.write(report)
    
    return filepath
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

- `data_extractor`: Source of raw data
- `data_transformer`: Cleans data before reporting
- `metrics_analyst`: Calculates metrics for reporting