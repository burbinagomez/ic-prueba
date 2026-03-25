#!/usr/bin/env python
"""
Financial Data Extraction Agent - Main Entry Point

This module provides both CrewAI-based orchestration and direct API access
for extracting financial data from yfinance.
"""

import sys
import json
import argparse
import logging
import warnings
from datetime import datetime, timedelta
from typing import Optional

from ic.crew import Ic
from ic.extraction_tool import YFinanceExtractionTool
from ic.validation import ExtractionRequest


# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("ic.main")

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")


def run(
    ticker: str = "AAPL",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    interval: str = "1d",
) -> str:
    """
    Run the crew to extract financial data.

    Args:
        ticker: Stock ticker symbol (e.g., AAPL, MSFT, ^GSPC)
        start_date: Start date in YYYY-MM-DD format (default: 1 year ago)
        end_date: End date in YYYY-MM-DD format (default: today)
        interval: Data interval (1d, 1h, 5m, 1m, etc.)

    Returns:
        Extraction result string
    """
    # Set defaults for dates if not provided
    if not end_date:
        end_date = datetime.now().strftime("%Y-%m-%d")
    if not start_date:
        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

    inputs = {
        "ticker": ticker,
        "start_date": start_date,
        "end_date": end_date,
        "interval": interval,
    }

    logger.info(f"Starting extraction for {ticker} with interval {interval}")
    logger.info(f"Date range: {start_date} to {end_date}")

    try:
        result = Ic().crew().kickoff(inputs=inputs)
        return result.raw if hasattr(result, "raw") else str(result)
    except Exception as e:
        logger.error(f"Error during extraction: {e}")
        raise Exception(f"An error occurred while running the crew: {e}")


def run_direct(
    ticker: str = "AAPL",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    interval: str = "1d",
) -> str:
    """
    Direct extraction without CrewAI (for programmatic use).

    Args:
        ticker: Stock ticker symbol
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        interval: Data interval

    Returns:
        Extraction result string
    """
    # Set defaults
    if not end_date:
        end_date = datetime.now().strftime("%Y-%m-%d")
    if not start_date:
        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

    tool = YFinanceExtractionTool()
    result = tool._run(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        interval=interval,
    )
    return result


def train():
    """
    Train the crew for a given number of iterations.
    """
    inputs = {
        "ticker": "AAPL",
        "start_date": (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d"),
        "end_date": datetime.now().strftime("%Y-%m-%d"),
        "interval": "1d",
    }
    try:
        Ic().crew().train(
            n_iterations=int(sys.argv[1]), filename=sys.argv[2], inputs=inputs
        )
    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")


def replay():
    """
    Replay the crew execution from a specific task.
    """
    try:
        Ic().crew().replay(task_id=sys.argv[1])
    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")


def test():
    """
    Test the crew execution and returns the results.
    """
    inputs = {
        "ticker": "AAPL",
        "start_date": (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d"),
        "end_date": datetime.now().strftime("%Y-%m-%d"),
        "interval": "1d",
    }
    try:
        Ic().crew().test(
            n_iterations=int(sys.argv[1]), eval_llm=sys.argv[2], inputs=inputs
        )
    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")


def run_with_trigger():
    """
    Run the crew with trigger payload.
    """
    if len(sys.argv) < 2:
        raise Exception(
            "No trigger payload provided. Please provide JSON payload as argument."
        )

    try:
        trigger_payload = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        raise Exception("Invalid JSON payload provided as argument")

    inputs = {
        "crewai_trigger_payload": trigger_payload,
        "ticker": trigger_payload.get("ticker", "AAPL"),
        "start_date": trigger_payload.get("start_date"),
        "end_date": trigger_payload.get("end_date"),
        "interval": trigger_payload.get("interval", "1d"),
    }

    try:
        result = Ic().crew().kickoff(inputs=inputs)
        return result
    except Exception as e:
        raise Exception(f"An error occurred while running the crew with trigger: {e}")


def cli():
    """Command-line interface for direct extraction."""
    parser = argparse.ArgumentParser(description="Extract financial data from yfinance")
    parser.add_argument("ticker", help="Stock ticker symbol (e.g., AAPL, MSFT, ^GSPC)")
    parser.add_argument("--start", dest="start_date", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", dest="end_date", help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--interval", "-i", default="1d", help="Data interval (default: 1d)"
    )
    parser.add_argument(
        "--crew",
        "-c",
        action="store_true",
        help="Use CrewAI orchestration (default: direct extraction)",
    )

    args = parser.parse_args()

    if args.crew:
        result = run(
            ticker=args.ticker,
            start_date=args.start_date,
            end_date=args.end_date,
            interval=args.interval,
        )
    else:
        result = run_direct(
            ticker=args.ticker,
            start_date=args.start_date,
            end_date=args.end_date,
            interval=args.interval,
        )

    print(result)
    return result


if __name__ == "__main__":
    cli()
