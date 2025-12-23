"""
Data Preprocessing Module
=========================
Handles data cleaning, transformation, and preparation for analysis.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Optional, List, Tuple

# Import configuration
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import (
    DEFAULT_START_YEAR, DEFAULT_END_YEAR, MIN_DATA_COVERAGE,
    PRIMARY_INDICATORS, INDICATOR_NAMES
)

# Setup logging
logger = logging.getLogger(__name__)


def reshape_wide_to_long(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform data from wide format (years as columns) to long format.
    
    This is essential for time series analysis and proper data manipulation.
    
    Parameters
    ----------
    df : pd.DataFrame
        Wide format data with year columns like '1990 [YR1990]'
    
    Returns
    -------
    pd.DataFrame
        Long format with columns: Country Name, Country Code, Series Name, 
        Series Code, Year, Value
    
    Examples
    --------
    >>> wide_df = pd.DataFrame({'Country Name': ['USA'], '1990 [YR1990]': [2.5]})
    >>> long_df = reshape_wide_to_long(wide_df)
    >>> print(long_df['Year'].iloc[0])
    1990
    """
    logger.info("Reshaping data from wide to long format...")
    
    # Identify year columns (format: "1990 [YR1990]")
    year_columns = [col for col in df.columns if '[YR' in col]
    
    if not year_columns:
        raise ValueError("No year columns found. Expected format: '1990 [YR1990]'")
    
    logger.info(f"Found {len(year_columns)} year columns")
    
    # Melt the dataframe
    id_vars = ['Country Name', 'Country Code', 'Series Name', 'Series Code']
    melted_df = pd.melt(
        df,
        id_vars=id_vars,
        value_vars=year_columns,
        var_name='Year',
        value_name='Value'
    )
    
    # Extract year from column name: "1990 [YR1990]" -> 1990
    melted_df['Year'] = melted_df['Year'].apply(_extract_year)
    
    # Convert Value to numeric, coercing errors to NaN
    melted_df['Value'] = pd.to_numeric(melted_df['Value'], errors='coerce')
    
    # Remove rows with missing values
    initial_count = len(melted_df)
    melted_df = melted_df.dropna(subset=['Value'])
    removed_count = initial_count - len(melted_df)
    
    logger.info(f"Removed {removed_count} rows with non-numeric values")
    logger.info(f"Reshaped data: {len(melted_df)} rows")
    
    return melted_df


def _extract_year(year_string: str) -> int:
    """Extract year number from column name like '1990 [YR1990]'."""
    try:
        # Extract from [YRXXXX] pattern
        if '[YR' in str(year_string):
            return int(year_string.split('[YR')[1].split(']')[0])
        # If already a number
        return int(year_string)
    except (ValueError, IndexError):
        logger.warning(f"Could not extract year from: {year_string}")
        return 0


def filter_by_years(
    df: pd.DataFrame,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR
) -> pd.DataFrame:
    """
    Filter data to a specific year range.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data with 'Year' column
    start_year : int
        Start year (inclusive)
    end_year : int
        End year (inclusive)
    
    Returns
    -------
    pd.DataFrame
        Filtered dataframe
    """
    mask = (df['Year'] >= start_year) & (df['Year'] <= end_year)
    filtered = df[mask].copy()
    
    logger.info(f"Filtered to years {start_year}-{end_year}: {len(filtered)} rows")
    return filtered


def filter_by_indicators(
    df: pd.DataFrame,
    indicators: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Filter data to specific economic indicators.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data with 'Series Code' column
    indicators : List[str], optional
        List of indicator codes. Uses PRIMARY_INDICATORS if not specified.
    
    Returns
    -------
    pd.DataFrame
        Filtered dataframe
    """
    if indicators is None:
        indicators = PRIMARY_INDICATORS
    
    filtered = df[df['Series Code'].isin(indicators)].copy()
    
    found = filtered['Series Code'].unique().tolist()
    missing = set(indicators) - set(found)
    if missing:
        logger.warning(f"Indicators not found in data: {missing}")
    
    logger.info(f"Filtered to {len(found)} indicators: {len(filtered)} rows")
    return filtered


def filter_by_countries(
    df: pd.DataFrame,
    countries: List[str]
) -> pd.DataFrame:
    """
    Filter data to specific countries.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'Country Name' column
    countries : List[str]
        List of country names to include
    
    Returns
    -------
    pd.DataFrame
        Filtered dataframe
    """
    filtered = df[df['Country Name'].isin(countries)].copy()
    
    found = filtered['Country Name'].unique().tolist()
    missing = set(countries) - set(found)
    if missing:
        logger.warning(f"Countries not found in data: {missing}")
    
    logger.info(f"Filtered to {len(found)} countries: {len(filtered)} rows")
    return filtered


def create_pivot_table(
    df: pd.DataFrame,
    index: str = 'Year',
    columns: str = 'Country Name',
    values: str = 'Value'
) -> pd.DataFrame:
    """
    Create a pivot table from long format data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data
    index : str
        Column to use as index
    columns : str
        Column to use as columns
    values : str
        Column containing values
    
    Returns
    -------
    pd.DataFrame
        Pivot table
    """
    pivot = df.pivot_table(
        index=index,
        columns=columns,
        values=values,
        aggfunc='first'
    )
    return pivot


def create_country_profile_matrix(
    df: pd.DataFrame,
    year: Optional[int] = None
) -> pd.DataFrame:
    """
    Create a matrix of countries x indicators for clustering.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format processed data
    year : int, optional
        Specific year to use. If None, uses year with most data.
    
    Returns
    -------
    pd.DataFrame
        Matrix with countries as rows, indicators as columns
    """
    if year is None:
        # Find year with most data points
        year_counts = df.groupby('Year').size()
        year = year_counts.idxmax()
        logger.info(f"Using year with most data: {year}")
    
    # Filter to the selected year
    year_data = df[df['Year'] == year]
    
    if year_data.empty:
        raise ValueError(f"No data available for year {year}")
    
    # Create pivot table
    profile_matrix = year_data.pivot_table(
        index='Country Name',
        columns='Series Code',
        values='Value',
        aggfunc='first'
    )
    
    # Clean infinite values
    profile_matrix = profile_matrix.replace([np.inf, -np.inf], np.nan)
    
    logger.info(f"Created profile matrix: {profile_matrix.shape[0]} countries x {profile_matrix.shape[1]} indicators")
    
    return profile_matrix


def clean_for_clustering(
    df: pd.DataFrame,
    min_coverage: float = MIN_DATA_COVERAGE
) -> pd.DataFrame:
    """
    Prepare data for clustering by handling missing values.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile matrix (countries x indicators)
    min_coverage : float
        Minimum proportion of non-null values required for a column
    
    Returns
    -------
    pd.DataFrame
        Cleaned matrix ready for clustering
    """
    # Remove columns with too many missing values
    coverage = df.notna().mean()
    valid_columns = coverage[coverage >= min_coverage].index
    cleaned = df[valid_columns].copy()
    
    logger.info(f"Kept {len(valid_columns)} columns with >{min_coverage*100:.0f}% coverage")
    
    # Fill remaining NaN with column means
    cleaned = cleaned.fillna(cleaned.mean())
    
    # Remove any remaining rows with NaN
    cleaned = cleaned.dropna()
    
    return cleaned


def add_indicator_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add human-readable indicator names to the dataframe.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'Series Code' column
    
    Returns
    -------
    pd.DataFrame
        Data with new 'Indicator Name' column
    """
    df = df.copy()
    df['Indicator Name'] = df['Series Code'].map(
        lambda x: INDICATOR_NAMES.get(x, x)
    )
    return df


def calculate_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate summary statistics for each indicator.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data with 'Series Code' and 'Value' columns
    
    Returns
    -------
    pd.DataFrame
        Summary statistics (count, mean, std, min, max, etc.)
    """
    summary = df.groupby('Series Code')['Value'].describe()
    
    # Add indicator names
    summary['Indicator'] = summary.index.map(
        lambda x: INDICATOR_NAMES.get(x, x)
    )
    
    return summary


def preprocess_pipeline(
    df: pd.DataFrame,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    indicators: Optional[List[str]] = None,
    countries: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Run the complete preprocessing pipeline.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw wide-format data
    start_year : int, optional
        Start year for filtering
    end_year : int, optional
        End year for filtering
    indicators : List[str], optional
        Indicators to include
    countries : List[str], optional
        Countries to include
    
    Returns
    -------
    pd.DataFrame
        Fully preprocessed long-format data
    """
    logger.info("Starting preprocessing pipeline...")
    
    # Step 1: Reshape to long format
    processed = reshape_wide_to_long(df)
    
    # Step 2: Filter by years (if specified)
    if start_year or end_year:
        processed = filter_by_years(
            processed,
            start_year or DEFAULT_START_YEAR,
            end_year or DEFAULT_END_YEAR
        )
    
    # Step 3: Filter by indicators (if specified)
    if indicators:
        processed = filter_by_indicators(processed, indicators)
    
    # Step 4: Filter by countries (if specified)
    if countries:
        processed = filter_by_countries(processed, countries)
    
    logger.info(f"Preprocessing complete: {len(processed)} rows")
    
    return processed


if __name__ == "__main__":
    # Test preprocessing
    logging.basicConfig(level=logging.INFO)
    
    from data_loader import load_economic_data
    
    try:
        data_df, _ = load_economic_data()
        
        # Run preprocessing
        processed = preprocess_pipeline(data_df)
        print(f"\nProcessed data shape: {processed.shape}")
        print(f"Years: {processed['Year'].min()} - {processed['Year'].max()}")
        print(f"Countries: {processed['Country Name'].nunique()}")
        print(f"Indicators: {processed['Series Code'].nunique()}")
        
    except Exception as e:
        print(f"Error: {e}")
