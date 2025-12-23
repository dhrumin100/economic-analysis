"""
Economic Indicators Analysis Module
====================================
Functions for analyzing economic indicators, comparing countries, 
and calculating correlations.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Optional, List, Dict, Tuple

# Import configuration
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import (
    INDICATOR_NAMES, PRIMARY_INDICATORS, MAJOR_ECONOMIES
)

logger = logging.getLogger(__name__)


def analyze_indicators(
    df: pd.DataFrame,
    indicators: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Analyze key economic indicators and compute statistics.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data with 'Series Code' and 'Value' columns
    indicators : List[str], optional
        Indicator codes to analyze. Uses PRIMARY_INDICATORS if not specified.
    
    Returns
    -------
    pd.DataFrame
        Summary statistics for each indicator
    """
    if indicators is None:
        indicators = PRIMARY_INDICATORS
    
    # Filter to requested indicators
    available = set(df['Series Code'].unique())
    valid_indicators = [i for i in indicators if i in available]
    
    if not valid_indicators:
        logger.warning("No valid indicators found in data")
        return pd.DataFrame()
    
    filtered = df[df['Series Code'].isin(valid_indicators)]
    
    # Calculate statistics
    stats = filtered.groupby('Series Code')['Value'].agg([
        'count', 'mean', 'std', 'min', 'max',
        lambda x: x.quantile(0.25),
        lambda x: x.quantile(0.50),
        lambda x: x.quantile(0.75)
    ])
    stats.columns = ['Count', 'Mean', 'Std', 'Min', 'Max', 'Q1', 'Median', 'Q3']
    
    # Add friendly names
    stats['Indicator'] = stats.index.map(lambda x: INDICATOR_NAMES.get(x, x))
    
    logger.info(f"Analyzed {len(valid_indicators)} indicators")
    return stats


def compare_countries(
    df: pd.DataFrame,
    countries: Optional[List[str]] = None,
    indicator: str = 'NY.GDP.MKTP.KD.ZG'
) -> pd.DataFrame:
    """
    Compare economic indicator across multiple countries.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data
    countries : List[str], optional
        Countries to compare. Uses MAJOR_ECONOMIES if not specified.
    indicator : str
        Indicator code to compare
    
    Returns
    -------
    pd.DataFrame
        Pivot table with years as index and countries as columns
    """
    if countries is None:
        countries = MAJOR_ECONOMIES.copy()
    
    # Filter to available countries
    available = set(df['Country Name'].unique())
    valid_countries = [c for c in countries if c in available]
    
    if not valid_countries:
        logger.warning("No valid countries found in data")
        # Use top countries by data availability
        valid_countries = df['Country Name'].value_counts().head(5).index.tolist()
        logger.info(f"Using top {len(valid_countries)} countries with most data")
    
    # Filter data
    filtered = df[
        (df['Country Name'].isin(valid_countries)) &
        (df['Series Code'] == indicator)
    ]
    
    if filtered.empty:
        logger.warning(f"No data for indicator {indicator} in selected countries")
        return pd.DataFrame()
    
    # Create pivot table
    pivot = filtered.pivot_table(
        index='Year',
        columns='Country Name',
        values='Value',
        aggfunc='first'
    )
    
    logger.info(f"Compared {len(valid_countries)} countries for {INDICATOR_NAMES.get(indicator, indicator)}")
    return pivot


def calculate_correlations(
    df: pd.DataFrame,
    country: str = 'United States',
    indicators: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Calculate correlation matrix between economic indicators for a country.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data
    country : str
        Country to analyze
    indicators : List[str], optional
        Indicators to include
    
    Returns
    -------
    pd.DataFrame
        Correlation matrix
    """
    if indicators is None:
        indicators = PRIMARY_INDICATORS
    
    # Filter to country and indicators
    filtered = df[
        (df['Country Name'] == country) &
        (df['Series Code'].isin(indicators))
    ]
    
    if filtered.empty:
        logger.warning(f"No data for {country}")
        return pd.DataFrame()
    
    # Create wide format
    wide = filtered.pivot_table(
        index='Year',
        columns='Series Code',
        values='Value',
        aggfunc='first'
    )
    
    # Calculate correlations
    corr = wide.corr()
    
    logger.info(f"Calculated correlations for {country}: {corr.shape[0]} indicators")
    return corr


def get_top_performing_countries(
    df: pd.DataFrame,
    indicator: str = 'NY.GDP.MKTP.KD.ZG',
    n: int = 10,
    years: Optional[Tuple[int, int]] = None
) -> pd.DataFrame:
    """
    Get top performing countries for an indicator.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data
    indicator : str
        Indicator code
    n : int
        Number of top countries
    years : Tuple[int, int], optional
        Year range (start, end)
    
    Returns
    -------
    pd.DataFrame
        Top countries with their average indicator value
    """
    filtered = df[df['Series Code'] == indicator]
    
    if years:
        filtered = filtered[(filtered['Year'] >= years[0]) & (filtered['Year'] <= years[1])]
    
    # Calculate average by country
    avg = filtered.groupby('Country Name')['Value'].mean()
    top = avg.nlargest(n)
    
    result = pd.DataFrame({
        'Country': top.index,
        'Average Value': top.values
    })
    
    logger.info(f"Top {n} countries for {INDICATOR_NAMES.get(indicator, indicator)}")
    return result


def get_indicator_trend(
    df: pd.DataFrame,
    country: str,
    indicator: str
) -> pd.Series:
    """
    Get time series trend for a specific country and indicator.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data
    country : str
        Country name
    indicator : str
        Indicator code
    
    Returns
    -------
    pd.Series
        Time series with Year as index
    """
    filtered = df[
        (df['Country Name'] == country) &
        (df['Series Code'] == indicator)
    ].sort_values('Year')
    
    ts = filtered.set_index('Year')['Value']
    return ts


def calculate_growth_rate(
    series: pd.Series,
    periods: int = 1
) -> pd.Series:
    """
    Calculate period-over-period growth rate.
    
    Parameters
    ----------
    series : pd.Series
        Time series data
    periods : int
        Number of periods for growth calculation
    
    Returns
    -------
    pd.Series
        Growth rates
    """
    return series.pct_change(periods=periods) * 100


def calculate_moving_average(
    series: pd.Series,
    window: int = 5
) -> pd.Series:
    """
    Calculate moving average.
    
    Parameters
    ----------
    series : pd.Series
        Time series data
    window : int
        Window size for moving average
    
    Returns
    -------
    pd.Series
        Moving average values
    """
    return series.rolling(window=window).mean()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with sample data
    print("Indicators analysis module loaded successfully")
