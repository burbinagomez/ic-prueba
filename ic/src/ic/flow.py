#!/usr/bin/env python
"""Flow orchestration for financial data extraction and transformation."""

from typing import Optional
from pydantic import BaseModel

from crewai import Agent
from crewai.flow.flow import Flow, listen, start
from crewai.project import CrewBase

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


@CrewBase
class FinancialDataFlow(Flow[FlowState]):
    """Flow for extracting and transforming financial data."""

    agents_config = "config/agents.yaml"

    @start()
    def extract_data(self):
        """Extract financial data using the extract agent."""
        self.state.start_date = self.state.start_date or "2025-01-01"
        self.state.end_date = self.state.end_date or "2025-03-26"

        # Create and run the data extractor agent from config
        extractor = Agent(
            config=self.agents_config["data_extractor"],  # type: ignore[index]
            tools=[YFinanceExtractionTool()],
            verbose=True,
        )

        result = extractor.kickoff(
            f"Extract financial data for {self.state.ticker} from {self.state.start_date} to {self.state.end_date} with {self.state.interval} interval. Use the yfinance_extraction tool."
        )

        self.state.extraction_result = (
            result.raw if hasattr(result, "raw") else str(result)
        )
        return self.state.extraction_result

    @listen(extract_data)
    def transform_data(self, extraction_output: str):
        """Transform the extracted data using the transform agent."""
        transformer = Agent(
            config=self.agents_config["data_transformer"],  # type: ignore[index]
            tools=[DataTransformTool()],
            verbose=True,
        )

        result = transformer.kickoff(
            f"Transform financial data for {self.state.ticker}. Use the data_transform tool with null_strategy=flag, normalize_schema=True, validate_quality=True."
        )

        self.state.transform_result = (
            result.raw if hasattr(result, "raw") else str(result)
        )
        return self.state.transform_result

    @listen(transform_data)
    def calculate_metrics(self, transform_output: str):
        """Calculate financial metrics from transformed data."""
        metrics_agent = Agent(
            config=self.agents_config["metrics_analyst"],  # type: ignore[index]
            tools=[MetricsCalculatorTool()],
            verbose=True,
        )

        result = metrics_agent.kickoff(
            f"Calculate financial metrics for {self.state.ticker}. Use the metrics_calculator tool to calculate: returns, volatility, moving_averages, rsi, macd, bollinger_bands, and summary. Use ma_windows=[20, 50, 200]."
        )

        self.state.metrics_result = (
            result.raw if hasattr(result, "raw") else str(result)
        )
        return self.state.metrics_result

    @listen(calculate_metrics)
    def generate_outputs(self, metrics_output: str):
        """Generate structured outputs from calculated metrics."""
        output_agent = Agent(
            config=self.agents_config["metrics_analyst"],  # type: ignore[index]
            tools=[OutputGeneratorTool()],
            verbose=True,
        )

        result = output_agent.kickoff(
            f"Generate outputs for {self.state.ticker}. Use the output_generator tool with output_format=all."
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
