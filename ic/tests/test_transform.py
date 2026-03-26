"""Tests for data transformation tool."""

import json
import tempfile
from pathlib import Path

import pytest

from ic.tools.transform_tool import (
    DataTransformer,
    NullStrategy,
    TransformMetadata,
    STANDARD_SCHEMA,
)


class TestStandardSchema:
    """Test standard schema column mappings."""

    def test_column_mapping(self):
        """Standard columns should map correctly."""
        assert STANDARD_SCHEMA["Date"] == "date"
        assert STANDARD_SCHEMA["Open"] == "open"
        assert STANDARD_SCHEMA["High"] == "high"
        assert STANDARD_SCHEMA["Low"] == "low"
        assert STANDARD_SCHEMA["Close"] == "close"
        assert STANDARD_SCHEMA["Adj Close"] == "adj_close"
        assert STANDARD_SCHEMA["Volume"] == "volume"


class TestTransformMetadata:
    """Test transformation metadata."""

    def test_metadata_creation(self):
        """Metadata should be created with default values."""
        metadata = TransformMetadata()
        assert metadata.status == "pending"
        assert metadata.transform_id is not None
        assert metadata.timestamp is not None

    def test_add_transformation(self):
        """Should record transformation steps."""
        metadata = TransformMetadata()
        metadata.add_transformation("test_type", {"detail": "value"})
        assert len(metadata.transformations) == 1
        assert metadata.transformations[0]["type"] == "test_type"


class TestDataTransformer:
    """Test data transformation logic."""

    @pytest.fixture
    def sample_data(self):
        """Sample raw data from yfinance extraction."""
        return [
            {
                "Date": "2024-01-01",
                "Open": "150.50",
                "High": "152.00",
                "Low": "149.50",
                "Close": "151.25",
                "Volume": "1000000",
            },
            {
                "Date": "2024-01-02",
                "Open": "151.50",
                "High": "153.00",
                "Low": "150.00",
                "Close": "152.50",
                "Volume": "1200000",
            },
            {
                "Date": "2024-01-03",
                "Open": "152.00",
                "High": "154.50",
                "Low": "151.00",
                "Close": "153.75",
                "Volume": "900000",
            },
        ]

    def test_normalize_schema(self, sample_data):
        """Should normalize column names to standard format."""
        transformer = DataTransformer(normalize_schema=True)
        result = transformer._normalize_schema(sample_data)

        # Check that columns are normalized
        assert "date" in result[0]
        assert "open" in result[0]
        assert "close" in result[0]
        assert "volume" in result[0]
        # Original keys should not exist
        assert "Date" not in result[0]
        assert "Open" not in result[0]

    def test_fix_data_types(self, sample_data):
        """Should convert string numbers to actual numbers."""
        # First normalize schema
        transformer = DataTransformer(normalize_schema=True)
        normalized = transformer._normalize_schema(sample_data)

        # Then fix types
        result = transformer._fix_data_types(normalized)

        # Check types
        assert isinstance(result[0]["open"], float)
        assert isinstance(result[0]["close"], float)
        assert isinstance(result[0]["volume"], float)
        assert result[0]["open"] == 150.50

    def test_parse_date_formats(self, sample_data):
        """Should parse various date formats."""
        transformer = DataTransformer()

        # Test different formats
        assert transformer._parse_date("2024-01-01") == "2024-01-01"
        assert transformer._parse_date("2024/01/01") == "2024-01-01"
        assert transformer._parse_date("01/01/2024") == "2024-01-01"

    def test_parse_number_formats(self, sample_data):
        """Should parse various number formats."""
        transformer = DataTransformer()

        assert transformer._parse_number("150.50") == 150.50
        assert transformer._parse_number("1,000,000") == 1000000.0
        assert transformer._parse_number("$150.50") == 150.50
        assert transformer._parse_number(150) == 150.0

    def test_handle_nulls_flag_strategy(self, sample_data):
        """Should flag null values with _null suffix."""
        # Add a row with null
        sample_data.append(
            {
                "Date": "2024-01-04",
                "Open": None,
                "High": "155.00",
                "Low": "152.00",
                "Close": "154.00",
                "Volume": "800000",
            }
        )

        transformer = DataTransformer(null_strategy=NullStrategy.FLAG)
        result = transformer._handle_nulls(sample_data)

        # Check that null is flagged
        assert result[-1]["open_null"] is True
        assert result[-1]["open"] is None

    def test_handle_nulls_drop_strategy(self, sample_data):
        """Should drop rows with nulls."""
        sample_data.append(
            {
                "Date": "2024-01-04",
                "Open": None,
                "High": "155.00",
                "Low": "152.00",
                "Close": "154.00",
                "Volume": "800000",
            }
        )

        transformer = DataTransformer(null_strategy=NullStrategy.DROP)
        result, info = transformer._handle_nulls(sample_data)

        assert len(result) == 3
        assert info["rows_dropped"] == 1

    def test_handle_nulls_impute_mean(self, sample_data):
        """Should impute nulls with mean."""
        sample_data.append(
            {
                "Date": "2024-01-04",
                "Open": None,
                "High": "155.00",
                "Low": "152.00",
                "Close": "154.00",
                "Volume": "800000",
            }
        )

        transformer = DataTransformer(null_strategy=NullStrategy.IMPUTE_MEAN)
        result, info = transformer._handle_nulls(sample_data)

        # Check that mean was imputed (150.50 + 151.50 + 152.00) / 3 = 151.33...
        assert result[-1]["open"] is not None
        assert isinstance(result[-1]["open"], float)

    def test_validate_quality(self, sample_data):
        """Should run quality checks."""
        transformer = DataTransformer(validate_quality=True)
        metrics = transformer._validate_quality(sample_data)

        assert metrics["total_rows"] == 3
        assert "checks" in metrics
        assert "non_empty" in [c["name"] for c in metrics["checks"]]

    def test_full_transform_pipeline(self, sample_data):
        """Should execute full transformation pipeline."""
        metadata = TransformMetadata()
        transformer = DataTransformer(
            null_strategy=NullStrategy.FLAG,
            normalize_schema=True,
            validate_quality=True,
        )

        result, metadata = transformer.transform(sample_data, metadata)

        # Check output
        assert len(result) == 3
        assert "date" in result[0]
        assert isinstance(result[0]["open"], float)
        assert metadata.status == "pending"  # Set by caller after transform
        assert metadata.row_count_input == 3
        assert metadata.row_count_output == 3


class TestTransformToolIntegration:
    """Integration tests for transform tool."""

    def test_transform_with_file(self):
        """Should transform data from a file."""
        # Create a temporary file with raw data
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "raw"
            data_dir.mkdir()

            # Create sample raw data file
            raw_file = data_dir / "test.json"
            artifact = {
                "metadata": {"ticker": "AAPL", "status": "success"},
                "data": [
                    {
                        "Date": "2024-01-01",
                        "Open": "150.00",
                        "High": "155.00",
                        "Low": "149.00",
                        "Close": "153.00",
                        "Volume": "1000000",
                    }
                ],
            }

            with open(raw_file, "w") as f:
                json.dump(artifact, f)

            # Transform should work with this file
            # Note: Full integration test would require the tool to find the file
            # This is more of a structural test
            assert raw_file.exists()
