#!/usr/bin/env python
import sys
import warnings

from datetime import datetime

from ic.crew import Ic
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


def kickoff():
    """
    Entry point for crewai flow command.
    """
    return run()


def train():
    """
    Train the crew for a given number of iterations.
    """
    inputs = {
        "ticker": "AAPL",
        "start_date": "2025-01-01",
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
        "start_date": "2025-01-01",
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
