"""Tests for metrics and output generation tools."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from ic.tools.metrics_tool import FinancialMetricsCalculator, MetricsCalculatorTool
from ic.tools.output_tool import OutputGenerator, OutputGeneratorTool


# Sample test data
def create_sample_data(days: int = 60) -> pd.DataFrame:
    """Create sample financial data for testing."""
    dates = pd.date_range(end=datetime.now(), periods=days, freq="D")

    # Create price data with some variation
    import numpy as np

    base_price = 100.0
    prices = base_price + np.cumsum(np.random.randn(days) * 2)
    prices = np.maximum(prices, 50)  # Ensure positive prices

    data = {
        "Open": prices - np.random.rand(days) * 2,
        "High": prices + np.random.rand(days) * 3,
        "Low": prices - np.random.rand(days) * 3,
        "Close": prices,
        "Volume": np.random.randint(1000000, 10000000, days),
    }

    df = pd.DataFrame(data, index=dates)
    return df


class TestFinancialMetricsCalculator:
    """Test cases for FinancialMetricsCalculator."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return create_sample_data(60)

    @pytest.fixture
    def calculator(self, sample_data):
        """Create calculator instance."""
        return FinancialMetricsCalculator(sample_data, "TEST")

    def test_calculate_returns(self, calculator):
        """Test daily and cumulative returns calculation."""
        result = calculator.calculate_returns()

        assert "daily_return" in result.columns
        assert "log_return" in result.columns
        assert "cumulative_return" in result.columns

        # Check that returns are reasonable (between -20% and +20% per day)
        assert result["daily_return"].max() < 0.2
        assert result["daily_return"].min() > -0.2

    def test_calculate_volatility(self, calculator):
        """Test volatility calculation."""
        result = calculator.calculate_volatility(window=20)

        assert "volatility_20d" in result.columns

        # Volatility should be annualized, between 0 and 1
        assert result["volatility_20d"].max() < 1.0
        assert result["volatility_20d"].min() >= 0

    def test_calculate_moving_averages(self, calculator):
        """Test moving averages calculation."""
        result = calculator.calculate_moving_averages(windows=[20, 50])

        assert "sma_20" in result.columns
        assert "sma_50" in result.columns
        assert "ema_20" in result.columns
        assert "ema_50" in result.columns

    def test_calculate_rsi(self, calculator):
        """Test RSI calculation."""
        result = calculator.calculate_rsi(window=14)

        assert "rsi_14" in result.columns
        # RSI should be between 0 and 100
        assert result["rsi_14"].max() <= 100
        assert result["rsi_14"].min() >= 0

    def test_calculate_macd(self, calculator):
        """Test MACD calculation."""
        result = calculator.calculate_macd()

        assert "macd" in result.columns
        assert "macd_signal" in result.columns
        assert "macd_histogram" in result.columns

    def test_calculate_bollinger_bands(self, calculator):
        """Test Bollinger Bands calculation."""
        result = calculator.calculate_bollinger_bands()

        assert "bb_upper" in result.columns
        assert "bb_middle" in result.columns
        assert "bb_lower" in result.columns
        assert "bb_position" in result.columns

    def test_calculate_summary_stats(self, calculator):
        """Test summary statistics calculation."""
        result = calculator.calculate_summary_stats()

        assert "ticker" in result
        assert "data_points" in result
        assert "date_range" in result
        assert "price" in result
        assert "returns" in result

        # Check price section
        assert "current" in result["price"]
        assert "high" in result["price"]
        assert "low" in result["price"]

        # Check returns section
        assert "annualized_return" in result["returns"]
        assert "annualized_volatility" in result["returns"]
        assert "max_drawdown" in result["returns"]


class TestOutputGenerator:
    """Test cases for OutputGenerator."""

    @pytest.fixture
    def sample_summary(self):
        """Create sample summary data."""
        return {
            "ticker": "TEST",
            "data_points": 60,
            "date_range": {
                "start": "2024-01-01",
                "end": "2024-03-01",
            },
            "price": {
                "current": 105.50,
                "high": 120.00,
                "low": 95.00,
            },
            "returns": {
                "annualized_return": 0.15,
                "annualized_volatility": 0.25,
                "max_drawdown": -0.12,
                "best_day": 0.05,
                "worst_day": -0.08,
            },
            "volume": {
                "total": 50000000,
                "average": 850000,
            },
        }

    @pytest.fixture
    def temp_output_dir(self, tmp_path):
        """Create temporary output directory."""
        return tmp_path / "outputs"

    @pytest.fixture
    def generator(self, temp_output_dir):
        """Create generator instance."""
        return OutputGenerator(temp_output_dir)

    def test_generate_json(self, generator, sample_summary):
        """Test JSON output generation."""
        result = generator.generate_json(sample_summary, "test_summary.json")

        assert Path(result).exists()
        assert Path(result).name == "test_summary.json"

        # Verify content
        with open(result) as f:
            loaded = json.load(f)
            assert loaded["ticker"] == "TEST"

    def test_generate_csv(self, generator):
        """Test CSV output generation."""
        df = create_sample_data(30)
        result = generator.generate_csv(df, "test_data.csv")

        assert Path(result).exists()

        # Verify content
        loaded = pd.read_csv(result)
        assert len(loaded) == 30

    def test_generate_markdown_report(self, generator, sample_summary):
        """Test markdown report generation."""
        df = create_sample_data(30)
        result = generator.generate_markdown_report(sample_summary, df)

        assert Path(result).exists()

        # Check content
        with open(result) as f:
            content = f.read()
            assert "Financial Analysis Report" in content
            assert "TEST" in content
            assert "Executive Summary" in content

    def test_generate_insights(self, generator, sample_summary):
        """Test insights generation."""
        insights = generator._generate_insights(sample_summary)

        assert isinstance(insights, str)
        assert len(insights) > 0


class TestMetricsCalculatorTool:
    """Test cases for MetricsCalculatorTool."""

    def test_tool_initialization(self):
        """Test tool can be initialized."""
        tool = MetricsCalculatorTool()
        assert tool.name == "metrics_calculator"
        assert "metrics" in tool.description.lower()

    def test_tool_description(self):
        """Test tool has proper description."""
        tool = MetricsCalculatorTool()
        assert "financial metrics" in tool.description.lower()
        assert "returns" in tool.description.lower()
        assert "volatility" in tool.description.lower()


class TestOutputGeneratorTool:
    """Test cases for OutputGeneratorTool."""

    def test_tool_initialization(self):
        """Test tool can be initialized."""
        tool = OutputGeneratorTool()
        assert tool.name == "output_generator"
        assert "output" in tool.description.lower()

    def test_tool_description(self):
        """Test tool has proper description."""
        tool = OutputGeneratorTool()
        assert "csv" in tool.description.lower()
        assert "json" in tool.description.lower()
