"""
Time Series Analysis Module
===========================
Functions for time series decomposition, stationarity testing, 
ARIMA modeling, and forecasting.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
from dataclasses import dataclass

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA

# Import configuration
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import TIME_SERIES_CONFIG, INDICATOR_NAMES

logger = logging.getLogger(__name__)


@dataclass
class DecompositionResult:
    """Container for time series decomposition results."""
    observed: pd.Series
    trend: pd.Series
    seasonal: pd.Series
    residual: pd.Series
    
    
@dataclass
class StationarityResult:
    """Container for stationarity test results."""
    is_stationary: bool
    adf_statistic: float
    p_value: float
    critical_values: Dict[str, float]
    message: str


@dataclass
class ForecastResult:
    """Container for ARIMA forecast results."""
    model: Any
    order: Tuple[int, int, int]
    forecast: pd.Series
    train_data: pd.Series
    test_data: pd.Series
    mse: float
    rmse: float
    mae: float


def decompose_time_series(
    series: pd.Series,
    period: Optional[int] = None,
    model: str = 'additive'
) -> Optional[DecompositionResult]:
    """
    Decompose time series into trend, seasonality, and residual.
    
    Parameters
    ----------
    series : pd.Series
        Time series data with Year as index
    period : int, optional
        Period for seasonal decomposition. Uses config default if not specified.
    model : str
        Decomposition model: 'additive' or 'multiplicative'
    
    Returns
    -------
    DecompositionResult or None
        Decomposition components, or None if decomposition fails
    """
    if period is None:
        period = TIME_SERIES_CONFIG['decomposition_period']
    
    # Clean the series
    series = series.dropna()
    
    # Check minimum length
    min_length = 2 * period
    if len(series) < min_length:
        logger.warning(f"Need at least {min_length} data points, got {len(series)}")
        return None
    
    try:
        decomposition = seasonal_decompose(series, model=model, period=period)
        
        return DecompositionResult(
            observed=decomposition.observed,
            trend=decomposition.trend,
            seasonal=decomposition.seasonal,
            residual=decomposition.resid
        )
    except Exception as e:
        logger.error(f"Decomposition failed: {e}")
        return None


def test_stationarity(series: pd.Series) -> StationarityResult:
    """
    Test if time series is stationary using Augmented Dickey-Fuller test.
    
    Parameters
    ----------
    series : pd.Series
        Time series data
    
    Returns
    -------
    StationarityResult
        Stationarity test results
    """
    series = series.dropna()
    
    if len(series) < 20:
        logger.warning(f"Only {len(series)} data points - ADF test may be unreliable")
    
    try:
        result = adfuller(series)
        
        adf_stat = result[0]
        p_value = result[1]
        critical_values = result[4]
        
        is_stationary = p_value < 0.05
        
        if is_stationary:
            message = "Series is stationary (reject H0)"
        else:
            message = "Series is non-stationary (fail to reject H0)"
        
        return StationarityResult(
            is_stationary=is_stationary,
            adf_statistic=adf_stat,
            p_value=p_value,
            critical_values=critical_values,
            message=message
        )
    except Exception as e:
        logger.error(f"Stationarity test failed: {e}")
        return StationarityResult(
            is_stationary=False,
            adf_statistic=np.nan,
            p_value=1.0,
            critical_values={},
            message=f"Test failed: {e}"
        )


def make_stationary(series: pd.Series, max_diffs: int = 2) -> Tuple[pd.Series, int]:
    """
    Make a series stationary through differencing.
    
    Parameters
    ----------
    series : pd.Series
        Original time series
    max_diffs : int
        Maximum number of differencing operations
    
    Returns
    -------
    Tuple[pd.Series, int]
        (stationary series, number of differences applied)
    """
    result = test_stationarity(series)
    
    if result.is_stationary:
        return series, 0
    
    diff_series = series
    for d in range(1, max_diffs + 1):
        diff_series = diff_series.diff().dropna()
        result = test_stationarity(diff_series)
        
        if result.is_stationary:
            logger.info(f"Series became stationary after {d} difference(s)")
            return diff_series, d
    
    logger.warning(f"Series not stationary after {max_diffs} differences")
    return diff_series, max_diffs


def build_arima_model(
    series: pd.Series,
    order: Tuple[int, int, int] = (1, 1, 1),
    train_split: Optional[float] = None
) -> Optional[ForecastResult]:
    """
    Build and train an ARIMA model.
    
    Parameters
    ----------
    series : pd.Series
        Time series data
    order : Tuple[int, int, int]
        ARIMA order (p, d, q)
    train_split : float, optional
        Train/test split ratio. Uses config default if not specified.
    
    Returns
    -------
    ForecastResult or None
        Model and forecast results
    """
    if train_split is None:
        train_split = TIME_SERIES_CONFIG['train_split']
    
    series = series.dropna()
    
    if len(series) < 10:
        logger.warning("Insufficient data for ARIMA modeling")
        return None
    
    # Train/test split
    train_size = int(len(series) * train_split)
    train = series[:train_size]
    test = series[train_size:]
    
    logger.info(f"Training ARIMA{order} on {len(train)} points, testing on {len(test)}")
    
    try:
        # Fit model
        model = ARIMA(train, order=order)
        model_fit = model.fit()
        
        # Forecast
        forecast = model_fit.forecast(steps=len(test))
        
        # Calculate metrics
        mse = np.mean((forecast - test) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(forecast - test))
        
        logger.info(f"ARIMA{order} - RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        
        return ForecastResult(
            model=model_fit,
            order=order,
            forecast=forecast,
            train_data=train,
            test_data=test,
            mse=mse,
            rmse=rmse,
            mae=mae
        )
    except Exception as e:
        logger.error(f"ARIMA{order} failed: {e}")
        return None


def find_best_arima(
    series: pd.Series,
    orders: Optional[List[Tuple[int, int, int]]] = None
) -> Optional[ForecastResult]:
    """
    Find the best ARIMA model by trying multiple orders.
    
    Parameters
    ----------
    series : pd.Series
        Time series data
    orders : List[Tuple], optional
        List of (p, d, q) orders to try. Uses config default if not specified.
    
    Returns
    -------
    ForecastResult or None
        Best model based on RMSE
    """
    if orders is None:
        orders = TIME_SERIES_CONFIG['arima_orders']
    
    best_result = None
    best_rmse = float('inf')
    
    for order in orders:
        result = build_arima_model(series, order=order)
        
        if result is not None and result.rmse < best_rmse:
            best_rmse = result.rmse
            best_result = result
    
    if best_result:
        logger.info(f"Best model: ARIMA{best_result.order} with RMSE: {best_rmse:.4f}")
    
    return best_result


def forecast_future(
    series: pd.Series,
    periods: int = 5,
    order: Optional[Tuple[int, int, int]] = None
) -> Optional[pd.Series]:
    """
    Generate future forecasts using ARIMA.
    
    Parameters
    ----------
    series : pd.Series
        Historical time series
    periods : int
        Number of periods to forecast
    order : Tuple, optional
        ARIMA order. Auto-selects if not specified.
    
    Returns
    -------
    pd.Series or None
        Forecasted values with future indices
    """
    series = series.dropna()
    
    if order is None:
        # Use auto-selection
        best = find_best_arima(series)
        if best is None:
            return None
        order = best.order
    
    try:
        # Fit on full data
        model = ARIMA(series, order=order)
        model_fit = model.fit()
        
        # Generate forecast
        forecast = model_fit.forecast(steps=periods)
        
        # Create future index
        last_year = series.index.max()
        future_years = [last_year + i + 1 for i in range(periods)]
        forecast.index = future_years
        
        logger.info(f"Generated {periods}-period forecast")
        return forecast
    
    except Exception as e:
        logger.error(f"Forecasting failed: {e}")
        return None


def get_trend_direction(series: pd.Series, window: int = 5) -> str:
    """
    Determine the recent trend direction.
    
    Parameters
    ----------
    series : pd.Series
        Time series data
    window : int
        Number of recent periods to analyze
    
    Returns
    -------
    str
        'increasing', 'decreasing', or 'stable'
    """
    recent = series.dropna().tail(window)
    
    if len(recent) < 2:
        return 'unknown'
    
    slope = np.polyfit(range(len(recent)), recent.values, 1)[0]
    
    threshold = recent.std() * 0.1  # 10% of std as threshold
    
    if slope > threshold:
        return 'increasing'
    elif slope < -threshold:
        return 'decreasing'
    else:
        return 'stable'


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Time series analysis module loaded successfully")
