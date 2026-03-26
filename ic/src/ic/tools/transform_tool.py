"""Data transformation tool for cleaning and preparing financial data."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import pandas as pd
from pydantic import BaseModel, Field

from crewai.tools import BaseTool

from .storage import RAW_DIR, get_store

logger = logging.getLogger("transform_agent.tool")


class TransformInput(BaseModel):
    """Input schema for data transformation."""

    ticker: str = Field(..., description="Stock ticker symbol")
    data_source: Optional[str] = Field(
        None, description="Path to raw data file (optional)"
    )
    handle_missing: str = Field(
        "forward",
        description="Strategy for missing values: forward, backward, drop, interpolate",
    )
    remove_outliers: bool = Field(
        False, description="Whether to remove statistical outliers"
    )
    outlier_std: float = Field(
        3.0, description="Number of standard deviations for outlier detection"
    )
    output_dir: Optional[str] = Field(
        None, description="Output directory for transformed data"
    )


class TransformResult(BaseModel):
    """Result of data transformation."""

    ticker: str
    original_records: int
    transformed_records: int
    columns_handled: List[str]
    missing_handled: int
    outliers_removed: int
    output_file: str


class DataTransformer:
    """Transform and clean raw financial data."""

    def __init__(self, df: pd.DataFrame, ticker: str):
        self.df = df
        self.ticker = ticker
        self.original_records = len(df)

    def standardize_columns(self) -> pd.DataFrame:
        """Standardize column names to lowercase with underscores."""
        df = self.df.copy()

        # Standardize column names
        df.columns = df.columns.str.lower().str.replace(" ", "_")

        # Common column mappings
        column_mapping = {
            "close": "close",
            "adj_close": "adj_close",
            "adj close": "adj_close",
            "open": "open",
            "high": "high",
            "low": "low",
            "volume": "volume",
            "date": "date",
        }

        for old, new in column_mapping.items():
            if old in df.columns:
                df = df.rename(columns={old: new})

        return df

    def ensure_datetime_index(self) -> pd.DataFrame:
        """Ensure DataFrame has datetime index."""
        df = self.df.copy()

        # Check if already has index
        if isinstance(df.index, pd.DatetimeIndex):
            return df

        # Try to find date column
        date_col = None
        for col in ["date", "datetime", "timestamp"]:
            if col in df.columns:
                date_col = col
                break

        if date_col:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.set_index(date_col)
        elif "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.set_index("Date")

        # Sort by date
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.sort_index()

        return df

    def handle_missing_values(self, strategy: str = "forward") -> pd.DataFrame:
        """Handle missing values in the data."""
        df = self.df.copy()
        missing_count = df.isnull().sum().sum()

        if missing_count == 0:
            return df

        if strategy == "forward":
            # Forward fill then backward fill for edges
            df = df.fillna(method="ffill").fillna(method="bfill")
        elif strategy == "backward":
            df = df.fillna(method="bfill").fillna(method="ffill")
        elif strategy == "drop":
            df = df.dropna()
        elif strategy == "interpolate":
            df = df.interpolate(method="linear")

        logger.info(f"Handled {missing_count} missing values using {strategy}")
        return df

    def remove_outliers(
        self, columns: List[str], std_threshold: float = 3.0
    ) -> pd.DataFrame:
        """Remove statistical outliers from specified columns."""
        df = self.df.copy()

        # Default to price columns if not specified
        if not columns:
            columns = ["close", "open", "high", "low"]

        columns = [c for c in columns if c in df.columns]

        if not columns:
            return df

        outlier_count = 0
        for col in columns:
            if df[col].dtype in [float, int]:
                mean = df[col].mean()
                std = df[col].std()
                before = len(df)
                df = df[
                    (df[col] >= mean - std_threshold * std)
                    & (df[col] <= mean + std_threshold * std)
                ]
                outlier_count += before - len(df)

        logger.info(f"Removed {outlier_count} outliers")
        return df

    def validate_data(self) -> Dict[str, Any]:
        """Validate transformed data and return quality report."""
        df = self.df

        report = {
            "total_records": len(df),
            "date_range": {
                "start": (
                    df.index[0].isoformat()
                    if hasattr(df.index[0], "isoformat")
                    else str(df.index[0])
                ),
                "end": (
                    df.index[-1].isoformat()
                    if hasattr(df.index[-1], "isoformat")
                    else str(df.index[-1])
                ),
            },
            "columns": list(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "duplicate_rows": df.duplicated().sum(),
            "data_types": df.dtypes.apply(str).to_dict(),
        }

        return report


class DataTransformTool(BaseTool):
    """
    Transform and clean raw financial data.

    Features:
    - Standardize column names
    - Ensure proper datetime indexing
    - Handle missing values (forward fill, interpolation, etc.)
    - Remove statistical outliers
    - Validate data quality
    - Export cleaned data
    """

    name: str = "data_transformer"
    description: str = (
        "Transforms raw financial data into clean, analysis-ready format. "
        "Handles missing values, standardizes columns, validates data quality, "
        "and exports cleaned data for metrics calculation."
    )
    args_schema: Type[BaseModel] = TransformInput

    output_dir = Path("data/transformed")

    def __init__(self, **data):
        super().__init__(**data)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _run(
        self,
        ticker: str,
        data_source: Optional[str] = None,
        handle_missing: str = "forward",
        remove_outliers: bool = False,
        outlier_std: float = 3.0,
        output_dir: Optional[str] = None,
    ) -> str:
        """Execute data transformation."""
        # Load raw data
        df = self._load_data(ticker, data_source)
        if df is None:
            return f"ERROR: No raw data found for ticker {ticker}"

        original_records = len(df)

        # Initialize transformer
        transformer = DataTransformer(df, ticker)

        # Apply transformations
        df = transformer.standardize_columns()
        df = transformer.ensure_datetime_index()
        df = transformer.handle_missing_values(handle_missing)

        if remove_outliers:
            df = transformer.remove_outliers(
                ["close", "open", "high", "low"], outlier_std
            )

        # Validate
        validation_report = transformer.validate_data()

        # Save transformed data
        output_path = Path(output_dir) if output_dir else self.output_dir
        output_path.mkdir(parents=True, exist_ok=True)

        output_file = output_path / f"{ticker}_transformed.csv"
        df.to_csv(output_file)

        # Calculate stats
        transformed_records = len(df)
        missing_handled = original_records - transformed_records
        outliers_removed = original_records - len(df) if remove_outliers else 0

        # Format result
        return self._format_result(
            ticker=ticker,
            original_records=original_records,
            transformed_records=transformed_records,
            output_file=str(output_file),
            validation_report=validation_report,
            missing_handled=missing_handled,
            outliers_removed=outliers_removed,
        )

    def _load_data(
        self, ticker: str, data_source: Optional[str] = None
    ) -> Optional[pd.DataFrame]:
        """Load raw data from storage."""
        if data_source:
            path = Path(data_source)
            if path.exists():
                return pd.read_csv(path, parse_dates=True, index_col=0)

        # Find latest raw data for ticker
        store = get_store()
        raw_files = store.list_raw_files()

        for f in raw_files:
            if ticker in f.stem:
                try:
                    artifact = store.load_raw_data(f)
                    data = artifact.get("data", [])
                    if data:
                        df = pd.DataFrame(data)
                        return df
                except Exception as e:
                    logger.warning(f"Failed to load {f}: {e}")
                    continue

        return None

    def _format_result(
        self,
        ticker: str,
        original_records: int,
        transformed_records: int,
        output_file: str,
        validation_report: Dict[str, Any],
        missing_handled: int,
        outliers_removed: int,
    ) -> str:
        """Format transformation result."""
        lines = [
            f"DATA TRANSFORMATION COMPLETE for {ticker}",
            f"Original records: {original_records}",
            f"Transformed records: {transformed_records}",
            f"Records removed: {original_records - transformed_records}",
            "",
            f"Output file: {output_file}",
            "",
            "Data Validation:",
            f"  Columns: {', '.join(validation_report['columns'])}",
            f"  Date range: {validation_report['date_range']['start']} to {validation_report['date_range']['end']}",
            f"  Missing values: {sum(validation_report['missing_values'].values())}",
            f"  Duplicates: {validation_report['duplicate_rows']}",
        ]

        return "\n".join(lines)


__all__ = ["DataTransformTool", "DataTransformer", "TransformInput"]
