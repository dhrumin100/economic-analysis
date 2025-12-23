"""
Data Loader Module
==================
Handles loading of economic data from CSV files with robust encoding detection,
validation, and caching.
"""

import pandas as pd
import logging
from pathlib import Path
from typing import Tuple, Optional, List

# Import configuration
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import (
    DATA_FILE, METADATA_FILE, FILE_ENCODINGS, 
    INDICATOR_NAMES, MAJOR_ECONOMIES
)

# Setup logging
logger = logging.getLogger(__name__)


class DataLoadError(Exception):
    """Custom exception for data loading errors."""
    pass


def load_raw_data(
    data_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load raw economic data and metadata from CSV files.
    
    Attempts multiple encodings to handle various file formats.
    
    Parameters
    ----------
    data_path : Path, optional
        Path to Data.csv file. Uses config default if not specified.
    metadata_path : Path, optional
        Path to Series_Metadata.csv file. Uses config default if not specified.
    
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (data_df, metadata_df) - Raw loaded dataframes
    
    Raises
    ------
    DataLoadError
        If data cannot be loaded with any encoding
    
    Examples
    --------
    >>> data_df, metadata_df = load_raw_data()
    >>> print(data_df.shape)
    (12345, 67)
    """
    data_path = data_path or DATA_FILE
    metadata_path = metadata_path or METADATA_FILE
    
    logger.info(f"Loading data from {data_path}")
    
    # Validate paths exist
    if not data_path.exists():
        raise DataLoadError(f"Data file not found: {data_path}")
    if not metadata_path.exists():
        raise DataLoadError(f"Metadata file not found: {metadata_path}")
    
    # Load data with encoding detection
    data_df = _load_csv_with_encoding(data_path)
    metadata_df = _load_csv_with_encoding(metadata_path)
    
    logger.info(f"Loaded data: {data_df.shape[0]} rows, {data_df.shape[1]} columns")
    logger.info(f"Loaded metadata: {metadata_df.shape[0]} rows")
    
    return data_df, metadata_df


def _load_csv_with_encoding(file_path: Path) -> pd.DataFrame:
    """
    Load CSV file trying multiple encodings.
    
    Parameters
    ----------
    file_path : Path
        Path to CSV file
    
    Returns
    -------
    pd.DataFrame
        Loaded dataframe
    
    Raises
    ------
    DataLoadError
        If file cannot be loaded with any encoding
    """
    last_error = None
    
    for encoding in FILE_ENCODINGS:
        try:
            logger.debug(f"Trying encoding: {encoding}")
            df = pd.read_csv(file_path, encoding=encoding)
            logger.debug(f"Successfully loaded with {encoding}")
            return df
        except (UnicodeDecodeError, UnicodeError) as e:
            last_error = e
            continue
        except Exception as e:
            raise DataLoadError(f"Unexpected error loading {file_path}: {e}")
    
    raise DataLoadError(
        f"Could not load {file_path} with any encoding. "
        f"Tried: {FILE_ENCODINGS}. Last error: {last_error}"
    )


def validate_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate loaded data for required columns and data quality.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data dataframe to validate
    
    Returns
    -------
    Tuple[bool, List[str]]
        (is_valid, list of validation messages)
    """
    issues = []
    warnings = []
    
    # Check required columns
    required_columns = ['Country Name', 'Country Code', 'Series Name', 'Series Code']
    for col in required_columns:
        if col not in df.columns:
            issues.append(f"Missing required column: {col}")
    
    if issues:
        return False, issues
    
    # Check for year columns
    year_columns = [col for col in df.columns if '[YR' in col]
    if not year_columns:
        issues.append("No year columns found (expected format: '1990 [YR1990]')")
    else:
        logger.info(f"Found {len(year_columns)} year columns")
    
    # Check for empty dataframe
    if df.empty:
        issues.append("Dataframe is empty")
    
    # Check for missing country names (warning only, not critical)
    missing_countries = df['Country Name'].isna().sum()
    if missing_countries > 0:
        logger.warning(f"Found {missing_countries} rows with missing country names (will be dropped)")
    
    is_valid = len(issues) == 0
    return is_valid, issues


def get_available_countries(df: pd.DataFrame) -> List[str]:
    """
    Get list of unique countries in the dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed data with 'Country Name' column
    
    Returns
    -------
    List[str]
        Sorted list of unique country names
    """
    countries = df['Country Name'].dropna().unique().tolist()
    return sorted(countries)


def get_available_indicators(df: pd.DataFrame) -> List[str]:
    """
    Get list of unique indicator codes in the dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'Series Code' column
    
    Returns
    -------
    List[str]
        List of unique indicator codes
    """
    return df['Series Code'].dropna().unique().tolist()


def filter_to_available_countries(
    requested_countries: List[str], 
    df: pd.DataFrame
) -> List[str]:
    """
    Filter a list of countries to only those available in the data.
    
    Parameters
    ----------
    requested_countries : List[str]
        List of country names to check
    df : pd.DataFrame
        Data with 'Country Name' column
    
    Returns
    -------
    List[str]
        Filtered list containing only countries present in data
    """
    available = set(get_available_countries(df))
    filtered = [c for c in requested_countries if c in available]
    
    missing = set(requested_countries) - set(filtered)
    if missing:
        logger.warning(f"Countries not found in data: {missing}")
    
    return filtered


def filter_to_available_indicators(
    requested_indicators: List[str], 
    df: pd.DataFrame
) -> List[str]:
    """
    Filter a list of indicator codes to only those available in the data.
    
    Parameters
    ----------
    requested_indicators : List[str]
        List of indicator codes to check
    df : pd.DataFrame
        Data with 'Series Code' column
    
    Returns
    -------
    List[str]
        Filtered list containing only indicators present in data
    """
    available = set(get_available_indicators(df))
    filtered = [i for i in requested_indicators if i in available]
    
    missing = set(requested_indicators) - set(filtered)
    if missing:
        logger.warning(f"Indicators not found in data: {missing}")
    
    return filtered


def get_indicator_display_options(df: pd.DataFrame) -> dict:
    """
    Get indicator codes with their display names for UI selection.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'Series Code' column
    
    Returns
    -------
    dict
        Mapping of indicator code -> display name
    """
    available = get_available_indicators(df)
    
    options = {}
    for code in available:
        if code in INDICATOR_NAMES:
            options[code] = INDICATOR_NAMES[code]
    
    # If no known indicators found, use first few from data
    if not options:
        logger.warning("No configured indicators found, using data defaults")
        for code in available[:10]:
            options[code] = code
    
    return options


# Convenience function for quick data loading
def load_economic_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to load and validate economic data.
    
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (data_df, metadata_df)
    
    Raises
    ------
    DataLoadError
        If data loading or validation fails
    """
    data_df, metadata_df = load_raw_data()
    
    is_valid, issues = validate_data(data_df)
    if not is_valid:
        raise DataLoadError(f"Data validation failed: {issues}")
    
    # Basic cleaning
    data_df = data_df.dropna(subset=['Country Name', 'Country Code']).copy()
    data_df['Country Name'] = data_df['Country Name'].astype(str)
    data_df['Country Code'] = data_df['Country Code'].astype(str)
    
    return data_df, metadata_df


if __name__ == "__main__":
    # Test data loading
    logging.basicConfig(level=logging.INFO)
    
    try:
        data_df, metadata_df = load_economic_data()
        print(f"Data loaded successfully!")
        print(f"Data shape: {data_df.shape}")
        print(f"Metadata shape: {metadata_df.shape}")
        print(f"\nAvailable countries: {len(get_available_countries(data_df))}")
        print(f"Available indicators: {len(get_available_indicators(data_df))}")
    except DataLoadError as e:
        print(f"Error: {e}")
