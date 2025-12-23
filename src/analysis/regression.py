"""
Regression Analysis Module
==========================
Functions for linear regression, regularization comparison,
and cross-country economic modeling.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
from dataclasses import dataclass

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Import configuration
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import REGRESSION_CONFIG, INDICATOR_NAMES

logger = logging.getLogger(__name__)


@dataclass
class RegressionResult:
    """Container for regression model results."""
    model: Any
    model_name: str
    coefficients: pd.DataFrame
    mse: float
    rmse: float
    mae: float
    r2: float
    predictions: np.ndarray
    y_test: np.ndarray


@dataclass
class RegressionComparison:
    """Container for comparing multiple regression models."""
    results: Dict[str, RegressionResult]
    best_model: str
    best_r2: float
    summary: pd.DataFrame


def prepare_regression_data(
    df: pd.DataFrame,
    target_indicator: str,
    predictor_indicators: List[str],
    country: str = 'United States'
) -> Tuple[Optional[pd.DataFrame], Optional[pd.Series]]:
    """
    Prepare data for regression analysis.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format economic data
    target_indicator : str
        Indicator code to predict
    predictor_indicators : List[str]
        Indicator codes to use as features
    country : str
        Country to analyze
    
    Returns
    -------
    Tuple[pd.DataFrame, pd.Series] or (None, None)
        (X features, y target)
    """
    all_indicators = predictor_indicators + [target_indicator]
    
    # Filter data
    filtered = df[
        (df['Country Name'] == country) &
        (df['Series Code'].isin(all_indicators))
    ]
    
    if filtered.empty:
        logger.warning(f"No data for {country} with selected indicators")
        return None, None
    
    # Pivot to wide format
    wide = filtered.pivot_table(
        index='Year',
        columns='Series Code',
        values='Value',
        aggfunc='first'
    ).reset_index()
    
    # Drop rows with missing values
    wide = wide.dropna()
    
    if wide.empty or len(wide) < 10:
        logger.warning(f"Insufficient data for regression: {len(wide)} rows")
        return None, None
    
    # Check if all required columns exist
    missing_cols = [c for c in predictor_indicators if c not in wide.columns]
    if missing_cols:
        logger.warning(f"Missing predictor columns: {missing_cols}")
        predictor_indicators = [c for c in predictor_indicators if c in wide.columns]
    
    if target_indicator not in wide.columns:
        logger.warning(f"Target indicator not in data: {target_indicator}")
        return None, None
    
    X = wide[predictor_indicators]
    y = wide[target_indicator]
    
    logger.info(f"Prepared data: {len(X)} samples, {len(predictor_indicators)} features")
    return X, y


def train_regression_models(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: Optional[float] = None
) -> Optional[RegressionResult]:
    """
    Train a linear regression model.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target values
    test_size : float, optional
        Test set proportion
    
    Returns
    -------
    RegressionResult or None
        Model results
    """
    if X is None or y is None:
        return None
    
    if test_size is None:
        test_size = REGRESSION_CONFIG['test_size']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=REGRESSION_CONFIG['random_state']
    )
    
    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Evaluate
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Create coefficient dataframe
    coefficients = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_,
        'Feature Name': [INDICATOR_NAMES.get(c, c) for c in X.columns]
    }).sort_values('Coefficient', ascending=False)
    
    logger.info(f"Linear Regression - R²: {r2:.4f}, RMSE: {rmse:.4f}")
    
    return RegressionResult(
        model=model,
        model_name='Linear Regression',
        coefficients=coefficients,
        mse=mse,
        rmse=rmse,
        mae=mae,
        r2=r2,
        predictions=y_pred,
        y_test=y_test.values
    )


def compare_regularization(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: Optional[float] = None
) -> Optional[RegressionComparison]:
    """
    Compare Linear, Ridge, and Lasso regression models.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target values
    test_size : float, optional
        Test set proportion
    
    Returns
    -------
    RegressionComparison or None
        Comparison results
    """
    if X is None or y is None:
        return None
    
    if test_size is None:
        test_size = REGRESSION_CONFIG['test_size']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=REGRESSION_CONFIG['random_state']
    )
    
    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=REGRESSION_CONFIG['ridge_alpha']),
        'Lasso Regression': Lasso(alpha=REGRESSION_CONFIG['lasso_alpha'])
    }
    
    results = {}
    best_r2 = -float('inf')
    best_model = None
    
    for name, model in models.items():
        # Train
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        
        # Evaluate
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Coefficients
        coefficients = pd.DataFrame({
            'Feature': X.columns,
            'Coefficient': model.coef_,
            'Feature Name': [INDICATOR_NAMES.get(c, c) for c in X.columns]
        })
        
        results[name] = RegressionResult(
            model=model,
            model_name=name,
            coefficients=coefficients,
            mse=mse,
            rmse=rmse,
            mae=mae,
            r2=r2,
            predictions=y_pred,
            y_test=y_test.values
        )
        
        if r2 > best_r2:
            best_r2 = r2
            best_model = name
        
        logger.info(f"{name} - R²: {r2:.4f}, RMSE: {rmse:.4f}")
    
    # Create summary
    summary = pd.DataFrame([
        {
            'Model': name,
            'R² Score': result.r2,
            'RMSE': result.rmse,
            'MAE': result.mae
        }
        for name, result in results.items()
    ])
    
    logger.info(f"Best model: {best_model} with R² = {best_r2:.4f}")
    
    return RegressionComparison(
        results=results,
        best_model=best_model,
        best_r2=best_r2,
        summary=summary
    )


def cross_country_regression(
    df: pd.DataFrame,
    target_indicator: str,
    predictor_indicators: List[str],
    countries: List[str]
) -> Dict[str, RegressionResult]:
    """
    Compare regression results across multiple countries.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data
    target_indicator : str
        Target indicator code
    predictor_indicators : List[str]
        Predictor indicator codes
    countries : List[str]
        Countries to analyze
    
    Returns
    -------
    Dict[str, RegressionResult]
        Results by country
    """
    results = {}
    
    for country in countries:
        logger.info(f"Analyzing {country}")
        
        X, y = prepare_regression_data(
            df, target_indicator, predictor_indicators, country
        )
        
        if X is not None:
            result = train_regression_models(X, y)
            if result:
                results[country] = result
    
    logger.info(f"Completed regression for {len(results)} countries")
    return results


def get_feature_importance(result: RegressionResult) -> pd.DataFrame:
    """
    Get feature importance from regression coefficients.
    
    Parameters
    ----------
    result : RegressionResult
        Regression result
    
    Returns
    -------
    pd.DataFrame
        Features sorted by absolute importance
    """
    importance = result.coefficients.copy()
    importance['Abs Coefficient'] = importance['Coefficient'].abs()
    importance = importance.sort_values('Abs Coefficient', ascending=False)
    return importance


def interpret_coefficients(result: RegressionResult) -> str:
    """
    Generate interpretation of regression coefficients.
    
    Parameters
    ----------
    result : RegressionResult
        Regression result
    
    Returns
    -------
    str
        Human-readable interpretation
    """
    coefs = result.coefficients.sort_values('Coefficient', ascending=False)
    
    lines = ["Regression Coefficient Interpretation:"]
    lines.append(f"Model R² Score: {result.r2:.4f}")
    lines.append("")
    
    for _, row in coefs.iterrows():
        direction = "increases" if row['Coefficient'] > 0 else "decreases"
        lines.append(
            f"• {row['Feature Name']}: "
            f"A 1 unit increase {direction} the target by {abs(row['Coefficient']):.4f}"
        )
    
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Regression analysis module loaded successfully")
