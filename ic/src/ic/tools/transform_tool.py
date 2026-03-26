"""Data transformation tool for cleaning, normalizing, and validating data."""

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type
from enum import Enum
import statistics

import pandas as pd
from pydantic import BaseModel, Field

from crewai.tools import BaseTool

logger = logging.getLogger("transform_agent.tool")


# Standard column mapping for financial data
STANDARD_SCHEMA = {
    "Date": "date",
    "Datetime": "date",
    "datetime": "date",
    "Open": "open",
    "open": "open",
    "High": "high",
    "high": "high",
    "Low": "low",
    "low": "low",
    "Close": "close",
    "close": "close",
    "Adj Close": "adj_close",
    "adj_close": "adj_close",
    "Volume": "volume",
    "volume": "volume",
}

# Data type mappings
NUMERIC_COLUMNS = {"open", "high", "low", "close", "adj_close", "volume"}
DATE_COLUMNS = {"date"}


class NullStrategy(str, Enum):
    """Strategy for handling null values."""

    DROP = "drop"
    IMPUTE_MEAN = "impute_mean"
    IMPUTE_MEDIAN = "impute_median"
    IMPUTE_FORWARD = "impute_forward"
    FLAG = "flag"


class TransformToolInput(BaseModel):
    """Input schema for the data transformation tool."""

    ticker: str = Field(..., description="Stock ticker symbol")
    input_file: Optional[str] = Field(
        None,
        description="Path to the raw data file (JSON) to transform. If not provided, uses the most recent extraction.",
    )
    output_format: str = Field(
        "json",
        description="Output format: json, csv, or parquet",
    )
    null_strategy: str = Field(
        "flag",
        description="Strategy for handling nulls: drop, impute_mean, impute_median, impute_forward, flag",
    )
    normalize_schema: bool = Field(
        True,
        description="Whether to normalize column names to standard format",
    )
    validate_quality: bool = Field(
        True,
        description="Whether to run data quality checks",
    )


class TransformMetadata:
    """Metadata for transformation operations."""

    def __init__(
        self,
        input_file: Optional[str] = None,
        output_file: Optional[str] = None,
        status: str = "pending",
        error_message: Optional[str] = None,
        ticker: str = "",
    ):
        self.transform_id = str(uuid.uuid4())
        self.timestamp = datetime.utcnow().isoformat() + "Z"
        self.ticker = ticker
        self.input_file = input_file
        self.output_file = output_file
        self.status = status
        self.error_message = error_message
        self.row_count_input = 0
        self.row_count_output = 0
        self.null_count_input = 0
        self.null_count_output = 0
        self.quality_metrics: Dict[str, Any] = {}
        self.transformations: List[Dict[str, Any]] = []

    def add_transformation(self, transform_type: str, details: Dict[str, Any]) -> None:
        """Record a transformation step."""
        self.transformations.append(
            {
                "type": transform_type,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                **details,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transform_id": self.transform_id,
            "timestamp": self.timestamp,
            "ticker": self.ticker,
            "input_file": self.input_file,
            "output_file": self.output_file,
            "status": self.status,
            "error_message": self.error_message,
            "row_count_input": self.row_count_input,
            "row_count_output": self.row_count_output,
            "null_count_input": self.null_count_input,
            "null_count_output": self.null_count_output,
            "quality_metrics": self.quality_metrics,
            "transformations": self.transformations,
        }


class DataTransformer:
    """Handles data transformation operations."""

    def __init__(
        self,
        null_strategy: NullStrategy = NullStrategy.FLAG,
        normalize_schema: bool = True,
        validate_quality: bool = True,
    ):
        self.null_strategy = NullStrategy(null_strategy)
        self.normalize_schema = normalize_schema
        self.validate_quality = validate_quality
        self.metadata = None

    def transform(
        self, data: List[Dict[str, Any]], metadata: TransformMetadata
    ) -> Tuple[List[Dict[str, Any]], TransformMetadata]:
        """
        Transform raw data with full audit trail.

        Returns transformed data and updated metadata.
        """
        self.metadata = metadata
        metadata.row_count_input = len(data)

        # Step 1: Normalize schema
        if self.normalize_schema:
            data = self._normalize_schema(data)
            metadata.add_transformation(
                "schema_normalization",
                {"column_mapping": "applied_standard_mapping"},
            )

        # Step 2: Fix data types
        data = self._fix_data_types(data)
        metadata.add_transformation(
            "data_type_fix",
            {"types_corrected": "date,numeric_columns"},
        )

        # Step 3: Handle null values
        data, null_info = self._handle_nulls(data)
        metadata.null_count_input = null_info["original_nulls"]
        metadata.null_count_output = sum(1 for r in data if self._has_nulls(r))
        metadata.add_transformation(
            "null_handling",
            {"strategy": self.null_strategy.value, **null_info},
        )

        # Step 4: Validate quality
        if self.validate_quality:
            quality_metrics = self._validate_quality(data)
            metadata.quality_metrics = quality_metrics
            metadata.add_transformation(
                "quality_validation",
                {"checks_passed": quality_metrics.get("checks_passed", 0)},
            )

        metadata.row_count_output = len(data)
        return data, metadata

    def _normalize_schema(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalize column names to standard format."""
        if not data:
            return data

        normalized = []
        for row in data:
            new_row = {}
            for key, value in row.items():
                new_key = STANDARD_SCHEMA.get(key, key.lower().replace(" ", "_"))
                new_row[new_key] = value
            normalized.append(new_row)

        return normalized

    def _fix_data_types(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Fix data types - parse dates, convert strings to numbers."""
        if not data:
            return data

        fixed = []
        for row in data:
            new_row = {}
            for key, value in row.items():
                # Handle date columns
                if key in DATE_COLUMNS:
                    new_row[key] = self._parse_date(value)
                # Handle numeric columns
                elif key in NUMERIC_COLUMNS:
                    new_row[key] = self._parse_number(value)
                else:
                    new_row[key] = value
            fixed.append(new_row)

        return fixed

    def _parse_date(self, value: Any) -> Optional[str]:
        """Parse date value to standardized ISO format."""
        if value is None or value == "":
            return None

        if isinstance(value, str):
            # Try multiple date formats
            formats = [
                "%Y-%m-%d",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M:%S.%f",
                "%Y-%m-%d %H:%M:%S",
                "%Y/%m/%d",
                "%d/%m/%Y",
                "%m/%d/%Y",
            ]
            for fmt in formats:
                try:
                    dt = datetime.strptime(value, fmt)
                    return dt.strftime("%Y-%m-%d")
                except ValueError:
                    continue
            # Return as-is if no format matches
            return value
        elif isinstance(value, datetime):
            return value.strftime("%Y-%m-%d")
        else:
            return str(value)

    def _parse_number(self, value: Any) -> Optional[float]:
        """Parse numeric value from various formats."""
        if value is None or value == "":
            return None

        if isinstance(value, (int, float)):
            return float(value)

        if isinstance(value, str):
            # Remove common formatting
            cleaned = value.strip().replace(",", "").replace("$", "").replace("%", "")
            try:
                return float(cleaned)
            except ValueError:
                return None

        return None

    def _has_nulls(self, row: Dict[str, Any]) -> bool:
        """Check if a row has null values."""
        for value in row.values():
            if value is None or value == "":
                return True
        return False

    def _handle_nulls(
        self, data: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Handle null values according to strategy."""
        info = {"original_nulls": 0, "rows_dropped": 0, "values_imputed": 0}

        # Count original nulls
        for row in data:
            for value in row.values():
                if value is None or value == "":
                    info["original_nulls"] += 1

        if self.null_strategy == NullStrategy.DROP:
            # Drop rows with any null values
            original_count = len(data)
            data = [row for row in data if not self._has_nulls(row)]
            info["rows_dropped"] = original_count - len(data)

        elif self.null_strategy == NullStrategy.IMPUTE_MEAN:
            # Impute numeric columns with mean
            data = self._impute_numeric(data, statistics.mean)
            info["values_imputed"] = info["original_nulls"]

        elif self.null_strategy == NullStrategy.IMPUTE_MEDIAN:
            # Impute numeric columns with median
            data = self._impute_numeric(data, statistics.median)
            info["values_imputed"] = info["original_nulls"]

        elif self.null_strategy == NullStrategy.IMPUTE_FORWARD:
            # Forward-fill null values
            data = self._forward_fill(data)
            info["values_imputed"] = info["original_nulls"]

        elif self.null_strategy == NullStrategy.FLAG:
            # Flag null values with _null suffix
            data = self._flag_nulls(data)
            info["values_imputed"] = info["original_nulls"]

        return data, info

    def _impute_numeric(
        self, data: List[Dict[str, Any]], aggregator
    ) -> List[Dict[str, Any]]:
        """Impute numeric columns with aggregator function."""
        if not data:
            return data

        # Calculate means for each numeric column
        column_means = {}
        for col in NUMERIC_COLUMNS:
            values = [
                row[col]
                for row in data
                if col in row and row[col] is not None and row[col] != ""
            ]
            if values:
                column_means[col] = aggregator(values)

        # Apply imputation
        imputed = []
        for row in data:
            new_row = row.copy()
            for col, mean_val in column_means.items():
                if col in new_row and (new_row[col] is None or new_row[col] == ""):
                    new_row[col] = mean_val
            imputed.append(new_row)

        return imputed

    def _forward_fill(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Forward-fill null values from previous row."""
        if not data:
            return data

        filled = []
        prev_row = {}

        for row in data:
            new_row = {}
            for key, value in row.items():
                if value is None or value == "":
                    new_row[key] = prev_row.get(key)
                else:
                    new_row[key] = value
            filled.append(new_row)
            prev_row = new_row

        return filled

    def _flag_nulls(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Flag null values with _null suffix columns."""
        flagged = []
        for row in data:
            new_row = {}
            for key, value in row.items():
                if value is None or value == "":
                    new_row[key] = None
                    new_row[f"{key}_null"] = True
                else:
                    new_row[key] = value
                    new_row[f"{key}_null"] = False
            flagged.append(new_row)
        return flagged

    def _validate_quality(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Run data quality checks."""
        metrics = {
            "total_rows": len(data),
            "checks": [],
            "checks_passed": 0,
            "checks_failed": 0,
        }

        if not data:
            metrics["checks"].append(
                {"name": "non_empty", "status": "fail", "message": "No data"}
            )
            metrics["checks_failed"] = 1
            return metrics

        # Check 1: Non-empty dataset
        metrics["checks"].append(
            {"name": "non_empty", "status": "pass", "message": f"{len(data)} rows"}
        )
        metrics["checks_passed"] += 1

        # Check 2: Required columns present
        required_cols = {"date", "close"}
        present_cols = set(data[0].keys()) if data else set()
        missing = required_cols - present_cols
        if missing:
            metrics["checks"].append(
                {
                    "name": "required_columns",
                    "status": "fail",
                    "message": f"Missing: {missing}",
                }
            )
            metrics["checks_failed"] += 1
        else:
            metrics["checks"].append(
                {"name": "required_columns", "status": "pass", "message": "All present"}
            )
            metrics["checks_passed"] += 1

        # Check 3: Date consistency
        dates = [row.get("date") for row in data if row.get("date")]
        if dates:
            # Check if dates are in ascending order
            try:
                is_sorted = all(
                    str(dates[i]) <= str(dates[i + 1]) for i in range(len(dates) - 1)
                )
            except TypeError:
                is_sorted = False
            metrics["checks"].append(
                {
                    "name": "date_order",
                    "status": "pass" if is_sorted else "warn",
                    "message": "Ascending" if is_sorted else "Not sorted",
                }
            )
            if is_sorted:
                metrics["checks_passed"] += 1
            else:
                metrics["checks_failed"] += 1

        # Check 4: Outlier detection in close prices
        close_prices = [
            row.get("close") for row in data if row.get("close") is not None
        ]
        # Filter to only numeric values
        close_prices = [float(p) for p in close_prices if p is not None and p != ""]
        if len(close_prices) >= 4:
            mean_val = statistics.mean(close_prices)
            stdev_val = statistics.stdev(close_prices) if len(close_prices) > 1 else 0.0
            if stdev_val > 0:
                outliers = [
                    p for p in close_prices if abs(p - mean_val) > 3 * stdev_val
                ]
                outlier_pct = len(outliers) / len(close_prices) * 100
                if outlier_pct > 5:
                    metrics["checks"].append(
                        {
                            "name": "outliers",
                            "status": "warn",
                            "message": f"{outlier_pct:.1f}% outliers detected",
                        }
                    )
                    metrics["checks_failed"] += 1
                else:
                    metrics["checks"].append(
                        {
                            "name": "outliers",
                            "status": "pass",
                            "message": f"{outlier_pct:.1f}% outliers",
                        }
                    )
                    metrics["checks_passed"] += 1

        # Check 5: Null value check
        null_counts = {}
        for row in data:
            for key, value in row.items():
                if value is None or value == "":
                    null_counts[key] = null_counts.get(key, 0) + 1

        if null_counts:
            metrics["checks"].append(
                {
                    "name": "null_values",
                    "status": "warn",
                    "message": f"Columns with nulls: {list(null_counts.keys())}",
                }
            )
            metrics["checks_failed"] += 1
        else:
            metrics["checks"].append(
                {"name": "null_values", "status": "pass", "message": "No nulls"}
            )
            metrics["checks_passed"] += 1

        # Check 6: Data type consistency
        type_issues = []
        for col in NUMERIC_COLUMNS:
            values = [row.get(col) for row in data if col in row]
            non_numeric = [
                v for v in values if v is not None and not isinstance(v, (int, float))
            ]
            if non_numeric:
                type_issues.append(col)

        if type_issues:
            metrics["checks"].append(
                {
                    "name": "data_types",
                    "status": "fail",
                    "message": f"Non-numeric in: {type_issues}",
                }
            )
            metrics["checks_failed"] += 1
        else:
            metrics["checks"].append(
                {"name": "data_types", "status": "pass", "message": "All numeric"}
            )
            metrics["checks_passed"] += 1

        return metrics


class DataTransformTool(BaseTool):
    """
    Tool for transforming raw extracted data.

    Features:
    - Schema normalization to standard format
    - Data type fixing (dates, numbers)
    - Null value handling (imputation, filtering, flagging)
    - Data quality validation and metrics
    - Full transformation audit trail
    """

    name: str = "data_transform"
    description: str = (
        "Transforms raw financial data with cleaning, normalization, "
        "and quality validation. Handles nulls, fixes types, validates quality, "
        "and produces auditable transformation logs."
    )
    args_schema: Type[BaseModel] = TransformToolInput

    def _run(
        self,
        ticker: str,
        input_file: Optional[str] = None,
        output_format: str = "json",
        null_strategy: str = "flag",
        normalize_schema: bool = True,
        validate_quality: bool = True,
    ) -> str:
        """Execute the data transformation."""
        try:
            # Determine input file
            data_file = self._resolve_input_file(input_file)
            if not data_file:
                return self._format_error(
                    "No input file provided and no raw data files found",
                    "no_input_file",
                )

            # Load raw data
            with open(data_file, "r") as f:
                artifact = json.load(f)

            raw_data = artifact.get("data", [])
            if not raw_data:
                return self._format_error("No data found in input file", "empty_data")

            # Initialize metadata
            metadata = TransformMetadata(
                input_file=str(data_file),
                ticker=ticker,
            )

            # Create transformer
            transformer = DataTransformer(
                null_strategy=NullStrategy(null_strategy),
                normalize_schema=normalize_schema,
                validate_quality=validate_quality,
            )

            # Transform data
            transformed_data, metadata = transformer.transform(raw_data, metadata)

            # Save transformed data
            output_file = self._save_transformed(
                transformed_data, metadata, output_format
            )
            metadata.output_file = str(output_file)
            metadata.status = "success"

            # Save transformation log
            self._save_transform_log(metadata)

            return self._format_success(
                ticker=ticker,
                input_rows=metadata.row_count_input,
                output_rows=metadata.row_count_output,
                nulls_handled=metadata.null_count_input,
                quality_checks=metadata.quality_metrics.get("checks_passed", 0),
                output_file=str(output_file),
                transform_id=metadata.transform_id,
            )

        except Exception as e:
            error_msg = str(e)
            logger.error(f"Transformation failed: {error_msg}")
            return self._format_error(error_msg, "transformation_failed")

    def _resolve_input_file(self, input_file: Optional[str]) -> Optional[Path]:
        """Resolve the input file path."""
        data_dir = Path("data/raw")

        if input_file:
            # Use specified file
            path = Path(input_file)
            if path.exists():
                return path
            # Check if it's just a filename
            path = data_dir / input_file
            if path.exists():
                return path
            return None

        # Use most recent raw file
        raw_files = sorted(
            data_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        return raw_files[0] if raw_files else None

    def _save_transformed(
        self,
        data: List[Dict[str, Any]],
        metadata: TransformMetadata,
        output_format: str,
    ) -> Path:
        """Save transformed data to file."""
        output_dir = Path("data/transformed")
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = (
            f"transformed_{metadata.transform_id[:8]}_{timestamp}.{output_format}"
        )
        filepath = output_dir / filename

        if output_format == "json":
            artifact = {
                "metadata": metadata.to_dict(),
                "data": data,
            }
            with open(filepath, "w") as f:
                json.dump(artifact, f, indent=2, default=str)
        elif output_format == "csv":
            import csv

            if data:
                with open(filepath, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=data[0].keys())
                    writer.writeheader()
                    writer.writerows(data)

        logger.info(f"Saved transformed data to {filepath}")
        return filepath

    def _save_transform_log(self, metadata: TransformMetadata) -> None:
        """Save transformation audit log."""
        log_dir = Path("data/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "transformations.jsonl"

        with open(log_file, "a") as f:
            f.write(json.dumps(metadata.to_dict()) + "\n")

    def _format_success(
        self,
        ticker: str,
        input_rows: int,
        output_rows: int,
        nulls_handled: int,
        quality_checks: int,
        output_file: str,
        transform_id: str,
    ) -> str:
        """Format successful transformation result."""
        return (
            f"SUCCESS: Transformed {input_rows} rows to {output_rows} rows for {ticker}. "
            f"Nulls handled: {nulls_handled}. Quality checks passed: {quality_checks}. "
            f"Output saved to: {output_file}. Transform ID: {transform_id}"
        )

    def _format_error(self, message: str, error_type: str) -> str:
        """Format error message."""
        return f"ERROR [{error_type}]: {message}"


__all__ = ["DataTransformTool", "TransformToolInput", "TransformMetadata"]
