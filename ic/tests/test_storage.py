"""Tests for storage and audit logging."""

import json
import tempfile
import os
from pathlib import Path

import pytest

from ic.tools.validation import ExtractionRequest
from ic.tools.storage import (
    ExtractionMetadata,
    RawDataStore,
    get_store,
    AUDIT_LOG_FILE,
)


class TestExtractionMetadata:
    """Test cases for ExtractionMetadata."""

    def test_metadata_creation(self):
        """Metadata should be created with correct fields."""
        request = ExtractionRequest(ticker="AAPL", interval="1d")
        metadata = ExtractionMetadata(request=request)

        assert metadata.ticker == "AAPL"
        assert metadata.interval == "1d"
        assert metadata.status == "pending"
        assert metadata.request_id is not None
        assert metadata.timestamp is not None

    def test_metadata_custom_values(self):
        """Metadata should accept custom values."""
        request = ExtractionRequest(ticker="MSFT", interval="1h")
        metadata = ExtractionMetadata(
            request=request,
            status="success",
            retry_count=2,
            duration_ms=1500,
        )

        assert metadata.status == "success"
        assert metadata.retry_count == 2
        assert metadata.duration_ms == 1500

    def test_metadata_to_dict(self):
        """to_dict should return all fields."""
        request = ExtractionRequest(ticker="AAPL", interval="1d")
        metadata = ExtractionMetadata(request=request, status="success")

        d = metadata.to_dict()

        assert "request_id" in d
        assert "timestamp" in d
        assert d["ticker"] == "AAPL"
        assert d["interval"] == "1d"
        assert d["status"] == "success"
        assert d["source"] == "yfinance"


class TestRawDataStore:
    """Test cases for RawDataStore."""

    @pytest.fixture
    def temp_dirs(self, tmp_path):
        """Create temporary directories for testing."""
        data_dir = tmp_path / "data"
        raw_dir = data_dir / "raw"
        log_dir = data_dir / "logs"

        raw_dir.mkdir(parents=True)
        log_dir.mkdir(parents=True)

        return {"data_dir": data_dir, "raw_dir": raw_dir, "log_dir": log_dir}

    def test_generate_filename(self, temp_dirs):
        """Filename should be generated correctly."""
        store = RawDataStore()

        filename = store.generate_filename("AAPL", "2024-01-15T10:30:00Z")

        # Should strip colons and dashes, limit to 15 chars
        assert filename == "AAPL_20240115T103000.json"

    def test_save_raw_data(self, temp_dirs, monkeypatch):
        """save_raw_data should write file to disk."""
        # Patch directories
        import ic.tools.storage as storage_module

        monkeypatch.setattr(storage_module, "RAW_DIR", temp_dirs["raw_dir"])

        store = RawDataStore()
        request = ExtractionRequest(ticker="AAPL", interval="1d")
        metadata = ExtractionMetadata(
            request=request,
            status="success",
            duration_ms=500,
        )
        metadata.timestamp = "2024-01-15T10:30:00Z"

        test_data = [{"Date": "2024-01-01", "Close": 150.0}]
        filepath = store.save_raw_data(test_data, metadata)

        assert filepath.exists()

        # Verify content
        with open(filepath) as f:
            content = json.load(f)

        assert "metadata" in content
        assert "data" in content
        assert content["data"] == test_data

    def test_append_audit_log(self, temp_dirs, monkeypatch):
        """append_audit_log should write to JSONL file."""
        # Patch directories
        import ic.tools.storage as storage_module

        monkeypatch.setattr(storage_module, "LOG_DIR", temp_dirs["log_dir"])
        monkeypatch.setattr(
            storage_module, "AUDIT_LOG_FILE", temp_dirs["log_dir"] / "extractions.jsonl"
        )

        store = RawDataStore()
        request = ExtractionRequest(ticker="AAPL", interval="1d")
        metadata = ExtractionMetadata(request=request, status="success")

        store.append_audit_log(metadata)

        log_file = temp_dirs["log_dir"] / "extractions.jsonl"
        assert log_file.exists()

        # Verify log entry
        with open(log_file) as f:
            line = f.readline()
            entry = json.loads(line)

        assert entry["ticker"] == "AAPL"
        assert entry["status"] == "success"

    def test_append_audit_log_multiple_entries(self, temp_dirs, monkeypatch):
        """Multiple log entries should be appended correctly."""
        import ic.tools.storage as storage_module

        monkeypatch.setattr(storage_module, "LOG_DIR", temp_dirs["log_dir"])
        monkeypatch.setattr(
            storage_module, "AUDIT_LOG_FILE", temp_dirs["log_dir"] / "extractions.jsonl"
        )

        store = RawDataStore()

        for ticker in ["AAPL", "MSFT", "GOOGL"]:
            request = ExtractionRequest(ticker=ticker, interval="1d")
            metadata = ExtractionMetadata(request=request, status="success")
            store.append_audit_log(metadata)

        # Read all entries
        log_file = temp_dirs["log_dir"] / "extractions.jsonl"
        entries = []
        with open(log_file) as f:
            for line in f:
                entries.append(json.loads(line))

        assert len(entries) == 3
        assert [e["ticker"] for e in entries] == ["AAPL", "MSFT", "GOOGL"]
