"""
Utility Functions
=================
Helper functions used across the economic analysis project.
"""

import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime

# Import configuration
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import OUTPUT_DIR, DATA_OUTPUT_DIR, ensure_directories

logger = logging.getLogger(__name__)


def setup_logging(
    level: str = 'INFO',
    log_file: Optional[Path] = None
) -> None:
    """
    Setup logging configuration.
    
    Parameters
    ----------
    level : str
        Logging level (DEBUG, INFO, WARNING, ERROR)
    log_file : Path, optional
        If provided, also log to this file
    """
    handlers = [logging.StreamHandler()]
    
    if log_file:
        ensure_directories()
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


def save_dataframe(
    df: pd.DataFrame,
    filename: str,
    index: bool = True
) -> Path:
    """
    Save a DataFrame to CSV in the output directory.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save
    filename : str
        Filename (without path)
    index : bool
        Whether to save the index
    
    Returns
    -------
    Path
        Path to saved file
    """
    ensure_directories()
    filepath = DATA_OUTPUT_DIR / filename
    df.to_csv(filepath, index=index, encoding='utf-8')
    logger.info(f"Saved: {filepath}")
    return filepath


def load_processed_data(filename: str) -> Optional[pd.DataFrame]:
    """
    Load a processed data file.
    
    Parameters
    ----------
    filename : str
        Filename to load
    
    Returns
    -------
    pd.DataFrame or None
        Loaded data, or None if file doesn't exist
    """
    filepath = DATA_OUTPUT_DIR / filename
    
    if not filepath.exists():
        logger.warning(f"File not found: {filepath}")
        return None
    
    return pd.read_csv(filepath, encoding='utf-8', index_col=0)


def format_number(value: float, decimals: int = 2) -> str:
    """
    Format a number for display.
    
    Parameters
    ----------
    value : float
        Number to format
    decimals : int
        Decimal places
    
    Returns
    -------
    str
        Formatted string
    """
    if pd.isna(value):
        return 'N/A'
    return f"{value:,.{decimals}f}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """
    Format a number as percentage.
    
    Parameters
    ----------
    value : float
        Number to format (already as percentage, e.g., 5.5 for 5.5%)
    decimals : int
        Decimal places
    
    Returns
    -------
    str
        Formatted percentage string
    """
    if pd.isna(value):
        return 'N/A'
    return f"{value:.{decimals}f}%"


def calculate_yoy_change(series: pd.Series) -> pd.Series:
    """
    Calculate year-over-year change.
    
    Parameters
    ----------
    series : pd.Series
        Time series data
    
    Returns
    -------
    pd.Series
        YoY change values
    """
    return series.pct_change() * 100


def calculate_cagr(
    start_value: float,
    end_value: float,
    years: int
) -> float:
    """
    Calculate Compound Annual Growth Rate.
    
    Parameters
    ----------
    start_value : float
        Initial value
    end_value : float
        Final value
    years : int
        Number of years
    
    Returns
    -------
    float
        CAGR as percentage
    """
    if start_value <= 0 or end_value <= 0 or years <= 0:
        return np.nan
    
    return ((end_value / start_value) ** (1 / years) - 1) * 100


def get_latest_year(df: pd.DataFrame) -> int:
    """
    Get the most recent year in the data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'Year' column
    
    Returns
    -------
    int
        Latest year
    """
    return int(df['Year'].max())


def get_year_range(df: pd.DataFrame) -> tuple:
    """
    Get the year range in the data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'Year' column
    
    Returns
    -------
    tuple
        (min_year, max_year)
    """
    return (int(df['Year'].min()), int(df['Year'].max()))


def summarize_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Create a summary of a DataFrame.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to summarize
    
    Returns
    -------
    Dict
        Summary statistics
    """
    return {
        'rows': len(df),
        'columns': len(df.columns),
        'memory_mb': df.memory_usage(deep=True).sum() / 1024 / 1024,
        'null_count': df.isnull().sum().sum(),
        'dtypes': df.dtypes.value_counts().to_dict()
    }


def timer(func):
    """
    Decorator to time function execution.
    
    Usage
    -----
    @timer
    def my_function():
        pass
    """
    def wrapper(*args, **kwargs):
        start = datetime.now()
        result = func(*args, **kwargs)
        elapsed = datetime.now() - start
        logger.info(f"{func.__name__} completed in {elapsed.total_seconds():.2f}s")
        return result
    return wrapper


def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """
    Split a list into chunks.
    
    Parameters
    ----------
    lst : List
        List to split
    chunk_size : int
        Size of each chunk
    
    Returns
    -------
    List[List]
        List of chunks
    """
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def safe_divide(numerator: float, denominator: float, default: float = 0) -> float:
    """
    Safely divide two numbers.
    
    Parameters
    ----------
    numerator : float
        Numerator
    denominator : float
        Denominator
    default : float
        Value to return if division fails
    
    Returns
    -------
    float
        Result of division or default
    """
    if denominator == 0 or pd.isna(denominator) or pd.isna(numerator):
        return default
    return numerator / denominator


def detect_anomalies(
    series: pd.Series,
    threshold: float = 2.0
) -> pd.Series:
    """
    Detect anomalies using z-score method.
    
    Parameters
    ----------
    series : pd.Series
        Time series data
    threshold : float
        Z-score threshold for anomaly detection
    
    Returns
    -------
    pd.Series
        Boolean series indicating anomalies
    """
    z_scores = (series - series.mean()) / series.std()
    return abs(z_scores) > threshold


def print_section(title: str, char: str = '=', width: int = 80) -> None:
    """
    Print a formatted section header.
    
    Parameters
    ----------
    title : str
        Section title
    char : str
        Character for border
    width : int
        Total width
    """
    print(f"\n{char * width}")
    print(f" {title}")
    print(f"{char * width}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Utility functions loaded successfully")
