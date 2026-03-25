"""Raw traceable data layer with audit logging."""

import json
import os
import uuid
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Any, Dict

from .validation import ExtractionRequest


logger = logging.getLogger("extract_agent.storage")


# Configuration
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
LOG_DIR = DATA_DIR / "logs"
AUDIT_LOG_FILE = LOG_DIR / "extractions.jsonl"

# Ensure directories exist
RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


class ExtractionMetadata:
    """Metadata attached to each extraction for traceability."""

    def __init__(
        self,
        request: ExtractionRequest,
        request_id: Optional[str] = None,
        status: str = "pending",
        error_message: Optional[str] = None,
        retry_count: int = 0,
        duration_ms: Optional[int] = None,
        yfinance_version: Optional[str] = None,
    ):
        self.request_id = request_id or str(uuid.uuid4())
        self.timestamp = datetime.utcnow().isoformat() + "Z"
        self.ticker = request.ticker
        self.interval = request.interval
        self.start_date = request.start_date
        self.end_date = request.end_date
        self.status = status
        self.error_message = error_message
        self.retry_count = retry_count
        self.duration_ms = duration_ms
        self.yfinance_version = yfinance_version
        self.source = "yfinance"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "ticker": self.ticker,
            "interval": self.interval,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "status": self.status,
            "error_message": self.error_message,
            "retry_count": self.retry_count,
            "duration_ms": self.duration_ms,
            "yfinance_version": self.yfinance_version,
            "source": self.source,
        }


class RawDataStore:
    """Handles raw data persistence and audit logging."""

    @staticmethod
    def generate_filename(ticker: str, timestamp: str) -> str:
        """Generate filename for raw data artifact."""
        safe_ts = timestamp.replace(":", "").replace("-", "")[:15]
        return f"{ticker}_{safe_ts}.json"

    def save_raw_data(
        self,
        data: Any,
        metadata: ExtractionMetadata,
    ) -> Path:
        """
        Save raw data with metadata to disk.

        Returns the path to the saved file.
        """
        # Prepare artifact content
        artifact = {
            "metadata": metadata.to_dict(),
            "data": data,
        }

        # Generate filename
        filename = self.generate_filename(metadata.ticker, metadata.timestamp)
        filepath = RAW_DIR / filename

        # Write atomically (write to temp then rename)
        tmp_path = filepath.with_suffix(".tmp")
        with open(tmp_path, "w") as f:
            json.dump(artifact, f, indent=2, default=str)

        # Atomic rename
        tmp_path.rename(filepath)
        logger.info(f"Saved raw data to {filepath}")

        return filepath

    def append_audit_log(self, metadata: ExtractionMetadata) -> None:
        """Append extraction record to audit log."""
        log_entry = metadata.to_dict()

        with open(AUDIT_LOG_FILE, "a") as f:
            f.write(json.dumps(log_entry) + "\n")

        logger.debug(f"Appended audit log entry: {metadata.request_id}")

    def load_raw_data(self, filepath: Path) -> Dict[str, Any]:
        """Load raw data artifact from disk."""
        with open(filepath, "r") as f:
            return json.load(f)

    def list_raw_files(self) -> list[Path]:
        """List all raw data files."""
        return sorted(
            RAW_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )


# Singleton instance
_store = RawDataStore()


def get_store() -> RawDataStore:
    """Get the raw data store instance."""
    return _store


__all__ = [
    "ExtractionMetadata",
    "RawDataStore",
    "get_store",
    "RAW_DIR",
    "LOG_DIR",
    "AUDIT_LOG_FILE",
]
