#!/usr/bin/env python
import sys
import warnings

from datetime import datetime

from ic.flow import FinancialDataFlow, run_flow

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")


def run():
    """
    Run the flow to extract and transform financial data.
    """
    inputs = {
        "ticker": "AAPL",
        "start_date": "2025-01-01",
        "end_date": datetime.now().strftime("%Y-%m-%d"),
        "interval": "1d",
    }

    try:
        flow = FinancialDataFlow()
        flow.state.ticker = inputs["ticker"]
        flow.state.start_date = inputs["start_date"]
        flow.state.end_date = inputs["end_date"]
        flow.state.interval = inputs["interval"]

        result = flow.kickoff()
        return result
    except Exception as e:
        raise Exception(f"An error occurred while running the flow: {e}")


def run_with_trigger():
    """
    Run the flow with trigger payload.
    """
    import json

    if len(sys.argv) < 2:
        raise Exception(
            "No trigger payload provided. Please provide JSON payload as argument."
        )

    try:
        trigger_payload = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        raise Exception("Invalid JSON payload provided as argument")

    try:
        result = run_flow(
            ticker=trigger_payload.get("ticker", "AAPL"),
            start_date=trigger_payload.get("start_date", "2025-01-01"),
            end_date=trigger_payload.get(
                "end_date", datetime.now().strftime("%Y-%m-%d")
            ),
            interval=trigger_payload.get("interval", "1d"),
        )
        return result
    except Exception as e:
        raise Exception(f"An error occurred while running the flow with trigger: {e}")
