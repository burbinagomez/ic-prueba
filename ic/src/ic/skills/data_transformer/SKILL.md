# Skill: Financial Data Transformer Agent

## Tool Usage

When calling the `data_transform` tool, you MUST provide the `input_file` parameter pointing to the raw data file from extraction.

### Important:
- The `extract_market_data` task output contains the file path (e.g., "File saved to: data/raw/AAPL_20260326T201148.json")
- You MUST extract this path and pass it as the `input_file` argument
- Without `input_file`, the tool will fail with "no raw data files found"

### Correct:
```python
input_file="data/raw/AAPL_20260326T201148.json"  # Path from extraction output
```

### Incorrect:
```python
input_file=None  # Will fail - no default data available
```

## Overview

This skill provides patterns and techniques for cleaning, transforming, and validating financial data. It covers data quality assurance, handling missing values, outlier detection, and schema normalization.

## When to Use This Skill

Use this skill when:
- Cleaning raw financial data from yfinance or other sources
- Handling missing values and nulls in time series data
- Detecting and handling outliers in price/volumes
- Normalizing data types and formats
- Validating data quality before analysis
- Creating audit trails for transformations

## Core Capabilities

### 1. Data Cleaning Pipeline

```python
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, List, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)

class FinancialDataTransformer:
    """Transforms and cleans financial data with full audit trail."""
    
    def __init__(self):
        self.transformation_log: List[Dict[str, Any]] = []
    
    def clean_price_data(
        self,
        df: pd.DataFrame,
        fill_method: str = "ffill"
    ) -> pd.DataFrame:
        """
        Clean and prepare price data for analysis.
        
        Args:
            df: DataFrame with OHLCV columns
            fill_method: Method for filling missing values 
                       (ffill, bfill, interpolate, drop)
        
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        initial_rows = len(df)
        
        # Log starting state
        self._log_transformation(
            "clean_price_data",
            {"initial_rows": initial_rows}
        )
        
        # Ensure datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        
        # Remove timezone from index if present
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        
        # Standardize column names (handle various formats)
        df = self._standardize_columns(df)
        
        # Handle missing values based on method
        missing_before = df.isnull().sum().sum()
        df = self._handle_missing_values(df, fill_method)
        missing_after = df.isnull().sum().sum()
        
        self._log_transformation(
            "handle_missing_values",
            {"missing_before": missing_before, "missing_after": missing_after}
        )
        
        # Remove rows where critical columns are all NaN
        critical_cols = ["Open", "High", "Low", "Close"]
        df = df.dropna(subset=critical_cols, how="all")
        
        # Final validation
        df = self._validate_price_data(df)
        
        self._log_transformation(
            "clean_complete",
            {"final_rows": len(df), "rows_removed": initial_rows - len(df)}
        )
        
        return df
    
    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names across different data sources."""
        column_mapping = {
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "adj close": "Adj_Close",
            "adj_close": "Adj_Close",
            "volume": "Volume",
            "close_adj": "Adj_Close",
        }
        
        # Handle multi-level columns from yfinance downloads
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        
        df.columns = df.columns.str.lower().str.strip()
        df = df.rename(columns=column_mapping)
        
        return df
    
    def _handle_missing_values(
        self,
        df: pd.DataFrame,
        method: str
    ) -> pd.DataFrame:
        """Handle missing values based on specified method."""
        
        if method == "ffill":
            df = df.fillna(method="ffill")
        elif method == "bfill":
            df = df.fillna(method="bfill")
        elif method == "interpolate":
            df = df.interpolate(method="linear")
        elif method == "drop":
            df = df.dropna()
        elif method == "zero":
            df = df.fillna(0)
        
        return df
```

### 2. Outlier Detection and Handling

```python
def detect_outliers(
    self,
    df: pd.DataFrame,
    column: str = "Close",
    method: str = "iqr",
    threshold: float = 3.0
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Detect outliers in price/volume data.
    
    Args:
        df: DataFrame with price data
        column: Column to check for outliers
        method: Detection method ('iqr' or 'zscore')
        threshold: Threshold for outlier detection
    
    Returns:
        Tuple of (cleaned_df, outlier_mask)
    """
    df = df.copy()
    series = df[column]
    
    if method == "iqr":
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - threshold * IQR
        upper = Q3 + threshold * IQR
        outlier_mask = (series < lower) | (series > upper)
    
    elif method == "zscore":
        mean = series.mean()
        std = series.std()
        z_scores = np.abs((series - mean) / std)
        outlier_mask = z_scores > threshold
    
    self._log_transformation(
        "outlier_detection",
        {
            "column": column,
            "method": method,
            "outliers_found": outlier_mask.sum(),
            "outlier_percentage": f"{outlier_mask.mean() * 100:.2f}%"
        }
    )
    
    return df, outlier_mask


def handle_outliers(
    self,
    df: pd.DataFrame,
    method: str = "cap",
    threshold: float = 3.0
) -> pd.DataFrame:
    """Handle outliers by capping, winsorizing, or removing."""
    df = df.copy()
    
    price_cols = ["Open", "High", "Low", "Close"]
    available_cols = [c for c in price_cols if c in df.columns]
    
    for col in available_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        if method == "cap":
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            df[col] = df[col].clip(lower, upper)
        
        elif method == "winsorize":
            lower = df[col].quantile(0.01)
            upper = df[col].quantile(0.99)
            df[col] = df[col].clip(lower, upper)
        
        elif method == "remove":
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            df = df[(df[col] >= lower) & (df[col] <= upper)]
    
    self._log_transformation("handle_outliers", {"method": method})
    
    return df
```

### 3. Data Validation

```python
def validate_price_data(self, df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate price data quality and consistency.
    
    Checks:
    - No negative prices
    - High >= Low for each row
    - High >= Open, Close
    - Low <= Open, Close
    - Volume >= 0
    """
    df = df.copy()
    issues = []
    
    price_cols = ["Open", "High", "Low", "Close"]
    available = [c for c in price_cols if c in df.columns]
    
    # Check for negative prices
    for col in available:
        neg_count = (df[col] < 0).sum()
        if neg_count > 0:
            issues.append(f"Found {neg_count} negative values in {col}")
            df.loc[df[col] < 0, col] = np.nan
    
    # Check High >= Low
    if "High" in df.columns and "Low" in df.columns:
        invalid_hl = (df["High"] < df["Low"]).sum()
        if invalid_hl > 0:
            issues.append(f"Found {invalid_hl} rows where High < Low")
    
    # Check High >= Open, Close
    for col in ["Open", "Close"]:
        if col in df.columns:
            invalid = (df["High"] < df[col]).sum()
            if invalid > 0:
                issues.append(f"Found {invalid} rows where High < {col}")
    
    # Check Low <= Open, Close  
    for col in ["Open", "Close"]:
        if col in df.columns:
            invalid = (df["Low"] > df[col]).sum()
            if invalid > 0:
                issues.append(f"Found {invalid} rows where Low > {col}")
    
    # Check non-negative volume
    if "Volume" in df.columns:
        neg_vol = (df["Volume"] < 0).sum()
        if neg_vol > 0:
            issues.append(f"Found {neg_vol} negative volume values")
            df.loc[df["Volume"] < 0, "Volume"] = 0
    
    if issues:
        logger.warning(f"Data validation issues: {issues}")
        self._log_transformation("validation_issues", {"issues": issues})
    else:
        self._log_transformation("validation_passed", {})
    
    return df
```

### 4. Data Normalization

```python
def normalize_dates(
    self,
    df: pd.DataFrame,
    frequency: Optional[str] = None
) -> pd.DataFrame:
    """Normalize dates to consistent frequency."""
    df = df.copy()
    
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    
    # Remove timezone
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    
    # Resample to specified frequency
    if frequency:
        df = df.resample(frequency).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        })
    
    # Sort by date
    df = df.sort_index()
    
    self._log_transformation("normalize_dates", {"frequency": frequency})
    
    return df


def normalize_ticker_data(
    self,
    df: pd.DataFrame,
    ticker: str
) -> pd.DataFrame:
    """Add ticker metadata to DataFrame."""
    df = df.copy()
    
    df.attrs["ticker"] = ticker.upper()
    df.attrs["last_transformed"] = datetime.now().isoformat()
    df.attrs["transformations"] = self.get_transformation_log()
    
    return df


def add_returns(
    self,
    df: pd.DataFrame,
    periods: List[int] = [1, 5, 20, 60]
) -> pd.DataFrame:
    """Add return columns for multiple periods."""
    df = df.copy()
    
    for period in periods:
        df[f"Return_{period}d"] = df["Close"].pct_change(period) * 100
        df[f"Log_Return_{period}d"] = np.log(df["Close"] / df["Close"].shift(period))
    
    self._log_transformation("add_returns", {"periods": periods})
    
    return df
```

### 5. Schema Validation

```python
def validate_schema(
    self,
    df: pd.DataFrame,
    required_columns: List[str] = None,
    dtypes: Dict[str, str] = None
) -> Tuple[bool, List[str]]:
    """
    Validate DataFrame schema.
    
    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    errors = []
    
    if required_columns is None:
        required_columns = ["Open", "High", "Low", "Close"]
    
    # Check required columns
    missing = set(required_columns) - set(df.columns)
    if missing:
        errors.append(f"Missing required columns: {missing}")
    
    # Check data types
    if dtypes:
        for col, expected_type in dtypes.items():
            if col in df.columns:
                actual = str(df[col].dtype)
                if expected_type not in actual.lower():
                    errors.append(f"Column {col} has type {actual}, expected {expected_type}")
    
    # Check for empty DataFrame
    if df.empty:
        errors.append("DataFrame is empty")
    
    # Check date index
    if not isinstance(df.index, pd.DatetimeIndex):
        errors.append("Index is not DatetimeIndex")
    
    is_valid = len(errors) == 0
    
    self._log_transformation(
        "schema_validation",
        {"valid": is_valid, "errors": errors}
    )
    
    return is_valid, errors
```

## Transformation Logging

```python
def _log_transformation(self, name: str, details: Dict[str, Any]):
    """Log transformation for audit trail."""
    self.transformation_log.append({
        "timestamp": datetime.now().isoformat(),
        "transformation": name,
        "details": details
    })

def get_transformation_log(self) -> List[Dict[str, Any]]:
    """Get full transformation audit log."""
    return self.transformation_log.copy()

def export_audit_log(self, filepath: str):
    """Export transformation log to JSON."""
    import json
    with open(filepath, "w") as f:
        json.dump(self.transformation_log, f, indent=2)
```

## Data Quality Report

```python
def generate_quality_report(self, df: pd.DataFrame) -> Dict[str, Any]:
    """Generate data quality metrics."""
    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
        "duplicates": df.index.duplicated().sum(),
        "date_range": {
            "start": df.index.min().isoformat() if not df.empty else None,
            "end": df.index.max().isoformat() if not df.empty else None,
        },
        "numeric_stats": df.describe().to_dict(),
    }
```

## Best Practices

1. **Always log transformations** - Create audit trail for compliance
2. **Validate before transforming** - Check data quality first
3. **Handle missing explicitly** - Choose appropriate method for financial data
4. **Cap outliers** - Removing data can introduce bias
5. **Use immutable operations** - Copy before modifying
6. **Validate after each step** - Catch issues early

## Related Skills

- `data_extractor`: Source of raw data to transform
- `metrics_analyst`: Consumer of cleaned data
- `reporting_analyst`: Creates reports from transformed data