#!/usr/bin/env python
"""Flow orchestration for financial data extraction and transformation."""

from typing import Optional
from pydantic import BaseModel

from crewai import Agent
from crewai.flow.flow import Flow, listen, start

from ic.tools import (
    YFinanceExtractionTool,
    DataTransformTool,
    MetricsCalculatorTool,
    OutputGeneratorTool,
)


class FlowState(BaseModel):
    """State management for the flow."""

    ticker: str = "AAPL"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    interval: str = "1d"
    extraction_result: Optional[str] = None
    transform_result: Optional[str] = None
    metrics_result: Optional[str] = None
    output_result: Optional[str] = None


class FinancialDataFlow(Flow[FlowState]):
    """Flow for extracting and transforming financial data."""

    @start()
    def extract_data(self):
        """Extract financial data using the extract agent."""
        self.state.start_date = self.state.start_date or "2025-01-01"
        self.state.end_date = self.state.end_date or "2025-03-26"

        # Create and run the data extractor agent
        extractor = Agent(
            role="Financial Data Extraction Agent",
            goal="Extract reliable, traceable financial data from yfinance with full audit trail",
            backstory="You're an expert in financial data extraction with deep knowledge of the yfinance library. You validate all inputs before making API calls, handle rate limiting gracefully, and ensure every extraction is logged with metadata for compliance and traceability.",
            tools=[YFinanceExtractionTool()],
            verbose=True,
        )

        result = extractor.kickoff(
            inputs={
                "ticker": self.state.ticker,
                "start_date": self.state.start_date,
                "end_date": self.state.end_date,
                "interval": self.state.interval,
            }
        )

        self.state.extraction_result = (
            result.raw if hasattr(result, "raw") else str(result)
        )
        return self.state.extraction_result

    @listen(extract_data)
    def transform_data(self, extraction_output: str):
        """Transform the extracted data using the transform agent."""
        transformer = Agent(
            role="Financial Data Transformation Agent",
            goal="Clean, validate, and transform raw financial data into analysis-ready format",
            backstory="You're a data transformation specialist with deep expertise in pandas and financial time series. You ensure data quality by handling missing values, outliers, and formatting issues. You transform raw extracted data into clean DataFrames suitable for metrics calculation.",
            tools=[DataTransformTool()],
            verbose=True,
        )

        result = transformer.kickoff(
            inputs={
                "ticker": self.state.ticker,
                "null_strategy": "flag",
                "normalize_schema": True,
                "validate_quality": True,
            }
        )

        self.state.transform_result = (
            result.raw if hasattr(result, "raw") else str(result)
        )
        return self.state.transform_result

    @listen(transform_data)
    def calculate_metrics(self, transform_output: str):
        """Calculate financial metrics from transformed data."""
        metrics_agent = Agent(
            role="Financial Metrics Analyst",
            goal="Calculate key financial metrics including returns, volatility, moving averages, RSI, MACD",
            backstory="You're a quantitative financial analyst with expertise in technical indicators and risk metrics. You calculate comprehensive financial metrics from time series data, ensuring accuracy and proper interpretation of all indicators.",
            tools=[MetricsCalculatorTool()],
            verbose=True,
        )

        result = metrics_agent.kickoff(
            inputs={
                "ticker": self.state.ticker,
                "metrics": [
                    "returns",
                    "volatility",
                    "moving_averages",
                    "rsi",
                    "macd",
                    "bollinger_bands",
                    "summary",
                ],
                "ma_windows": [20, 50, 200],
            }
        )

        self.state.metrics_result = (
            result.raw if hasattr(result, "raw") else str(result)
        )
        return self.state.metrics_result

    @listen(calculate_metrics)
    def generate_outputs(self, metrics_output: str):
        """Generate structured outputs from calculated metrics."""
        output_agent = Agent(
            role="Financial Metrics Analyst",
            goal="Generate structured outputs from calculated metrics for analysis and reporting",
            backstory="You're a quantitative financial analyst with expertise in technical indicators and risk metrics. You create CSV exports, JSON summaries, and markdown executive reports.",
            tools=[OutputGeneratorTool()],
            verbose=True,
        )

        result = output_agent.kickoff(
            inputs={
                "ticker": self.state.ticker,
                "output_format": "all",
            }
        )

        self.state.output_result = result.raw if hasattr(result, "raw") else str(result)
        return self.state.output_result


def run_flow(
    ticker: str = "AAPL",
    start_date: str = "2025-01-01",
    end_date: str = "2025-03-26",
    interval: str = "1d",
):
    """Run the financial data flow."""
    flow = FinancialDataFlow()
    flow.state.ticker = ticker
    flow.state.start_date = start_date
    flow.state.end_date = end_date
    flow.state.interval = interval

    result = flow.kickoff()
    return result


if __name__ == "__main__":
    result = run_flow()
    print(result)
