"""
Visualization Module
====================
Functions for creating all visualizations used in the economic analysis.
Centralizes all plotting logic for consistency and maintainability.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any

# Import configuration
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import (
    PLOTS_DIR, FIGURE_SIZES, PLOT_STYLE, COLOR_PALETTE,
    GDP_HEATMAP_COLORS, INDICATOR_NAMES, RECESSION_PERIODS,
    ensure_directories
)

logger = logging.getLogger(__name__)

# Set global style
plt.style.use(PLOT_STYLE)
sns.set_palette(COLOR_PALETTE)


def save_plot(fig: plt.Figure, filename: str, dpi: int = 150) -> Path:
    """
    Save a plot to the output directory.
    
    Parameters
    ----------
    fig : plt.Figure
        Figure to save
    filename : str
        Filename (without path)
    dpi : int
        Resolution
    
    Returns
    -------
    Path
        Path to saved file
    """
    ensure_directories()
    filepath = PLOTS_DIR / filename
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Saved plot: {filepath}")
    return filepath


def plot_indicator_trends(
    df: pd.DataFrame,
    indicator: str,
    countries: List[str],
    title: Optional[str] = None,
    save: bool = True
) -> plt.Figure:
    """
    Plot indicator trends for multiple countries.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data
    indicator : str
        Indicator code to plot
    countries : List[str]
        Countries to include
    title : str, optional
        Plot title
    save : bool
        Whether to save the plot
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    indicator_name = INDICATOR_NAMES.get(indicator, indicator)
    
    fig, ax = plt.subplots(figsize=FIGURE_SIZES['default'])
    
    # Filter and plot each country
    for country in countries:
        country_data = df[
            (df['Country Name'] == country) &
            (df['Series Code'] == indicator)
        ].sort_values('Year')
        
        if not country_data.empty:
            ax.plot(
                country_data['Year'], 
                country_data['Value'],
                marker='o',
                linewidth=2,
                label=country
            )
    
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel(indicator_name, fontsize=12)
    ax.set_title(title or f'{indicator_name} Trends', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    plt.tight_layout()
    
    if save:
        save_plot(fig, f'{indicator}_trends.png')
    
    return fig


def plot_country_comparison(
    pivot_data: pd.DataFrame,
    indicator_name: str,
    chart_type: str = 'line',
    save: bool = True
) -> plt.Figure:
    """
    Create comparison chart for countries.
    
    Parameters
    ----------
    pivot_data : pd.DataFrame
        Pivot table (years as index, countries as columns)
    indicator_name : str
        Name of indicator for labels
    chart_type : str
        'line', 'bar', or 'heatmap'
    save : bool
        Whether to save the plot
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZES['wide'])
    
    if chart_type == 'line':
        pivot_data.plot(ax=ax, marker='o', linewidth=2)
        ax.set_xlabel('Year', fontsize=12)
        ax.set_ylabel(indicator_name, fontsize=12)
        
    elif chart_type == 'bar':
        # Use last 10 years for bar chart
        recent = pivot_data.tail(10)
        recent.plot(kind='bar', ax=ax)
        ax.set_xlabel('Year', fontsize=12)
        ax.set_ylabel(indicator_name, fontsize=12)
        plt.xticks(rotation=45, ha='right')
        
    elif chart_type == 'heatmap':
        sns.heatmap(
            pivot_data.T,
            cmap='RdYlGn',
            center=0,
            annot=True,
            fmt='.1f',
            ax=ax
        )
    
    ax.set_title(f'{indicator_name} Comparison', fontsize=14)
    ax.legend(loc='best')
    plt.tight_layout()
    
    if save:
        save_plot(fig, f'country_comparison_{chart_type}.png')
    
    return fig


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = 'Economic Indicator Correlations',
    save: bool = True
) -> plt.Figure:
    """
    Create correlation heatmap.
    
    Parameters
    ----------
    corr_matrix : pd.DataFrame
        Correlation matrix
    title : str
        Plot title
    save : bool
        Whether to save
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZES['square'])
    
    # Rename columns/index for readability
    display_corr = corr_matrix.copy()
    display_corr.columns = [INDICATOR_NAMES.get(c, c)[:20] for c in display_corr.columns]
    display_corr.index = [INDICATOR_NAMES.get(c, c)[:20] for c in display_corr.index]
    
    sns.heatmap(
        display_corr,
        annot=True,
        cmap='coolwarm',
        center=0,
        fmt='.2f',
        square=True,
        ax=ax
    )
    
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    
    if save:
        save_plot(fig, 'correlation_heatmap.png')
    
    return fig


def plot_clustering_pca(
    pca_data: pd.DataFrame,
    explained_variance: Optional[np.ndarray] = None,
    save: bool = True
) -> plt.Figure:
    """
    Create PCA scatter plot of country clusters.
    
    Parameters
    ----------
    pca_data : pd.DataFrame
        PCA results with PC1, PC2, and Cluster columns
    explained_variance : np.ndarray, optional
        Explained variance ratio for axis labels
    save : bool
        Whether to save
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZES['square'])
    
    # Get unique clusters
    clusters = sorted(pca_data['Cluster'].unique())
    colors = plt.cm.Set2(np.linspace(0, 1, len(clusters)))
    
    for i, cluster in enumerate(clusters):
        cluster_data = pca_data[pca_data['Cluster'] == cluster]
        ax.scatter(
            cluster_data['PC1'],
            cluster_data['PC2'],
            c=[colors[i]],
            label=f'Cluster {cluster}',
            alpha=0.7,
            s=70
        )
    
    # Labels
    xlabel = 'Principal Component 1'
    ylabel = 'Principal Component 2'
    
    if explained_variance is not None and len(explained_variance) >= 2:
        xlabel += f' ({explained_variance[0]*100:.1f}%)'
        ylabel += f' ({explained_variance[1]*100:.1f}%)'
    
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title('Country Clustering - PCA Visualization', fontsize=14)
    ax.legend(title='Cluster')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save:
        save_plot(fig, 'clustering_pca.png')
    
    return fig


def plot_time_series_decomposition(
    decomposition_result,
    title: str = 'Time Series Decomposition',
    save: bool = True
) -> plt.Figure:
    """
    Plot time series decomposition components.
    
    Parameters
    ----------
    decomposition_result : DecompositionResult
        Decomposition results
    title : str
        Plot title
    save : bool
        Whether to save
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    
    # Observed
    axes[0].plot(decomposition_result.observed)
    axes[0].set_title('Observed')
    axes[0].grid(True, alpha=0.3)
    
    # Trend
    axes[1].plot(decomposition_result.trend)
    axes[1].set_title('Trend')
    axes[1].grid(True, alpha=0.3)
    
    # Seasonal
    axes[2].plot(decomposition_result.seasonal)
    axes[2].set_title('Seasonal')
    axes[2].grid(True, alpha=0.3)
    
    # Residual
    axes[3].plot(decomposition_result.residual)
    axes[3].set_title('Residual')
    axes[3].grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save:
        save_plot(fig, 'time_series_decomposition.png')
    
    return fig


def plot_arima_forecast(
    forecast_result,
    indicator_name: str = 'Economic Indicator',
    save: bool = True
) -> plt.Figure:
    """
    Plot ARIMA forecast results.
    
    Parameters
    ----------
    forecast_result : ForecastResult
        ARIMA forecast results
    indicator_name : str
        Name for y-axis label
    save : bool
        Whether to save
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZES['default'])
    
    # Training data
    ax.plot(
        forecast_result.train_data.index,
        forecast_result.train_data.values,
        'b-',
        linewidth=2,
        label='Training Data'
    )
    
    # Test data
    ax.plot(
        forecast_result.test_data.index,
        forecast_result.test_data.values,
        'g-',
        linewidth=2,
        label='Actual Test Data'
    )
    
    # Forecast
    ax.plot(
        forecast_result.test_data.index,
        forecast_result.forecast,
        'r--',
        linewidth=2,
        label='Forecast'
    )
    
    # Confidence interval
    std = np.std(forecast_result.model.resid)
    ax.fill_between(
        forecast_result.test_data.index,
        forecast_result.forecast - 1.96 * std,
        forecast_result.forecast + 1.96 * std,
        color='red',
        alpha=0.2,
        label='95% Confidence'
    )
    
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel(indicator_name, fontsize=12)
    ax.set_title(f'ARIMA{forecast_result.order} Forecast (RMSE: {forecast_result.rmse:.2f})', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save:
        order_str = '_'.join(map(str, forecast_result.order))
        save_plot(fig, f'arima_forecast_{order_str}.png')
    
    return fig


def plot_regression_coefficients(
    coefficients: pd.DataFrame,
    target_name: str = 'Target Variable',
    save: bool = True
) -> plt.Figure:
    """
    Plot regression coefficient importance.
    
    Parameters
    ----------
    coefficients : pd.DataFrame
        Coefficients with 'Feature Name' and 'Coefficient' columns
    target_name : str
        Name of target variable
    save : bool
        Whether to save
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZES['default'])
    
    # Sort by absolute coefficient
    sorted_coef = coefficients.copy()
    sorted_coef['Abs'] = sorted_coef['Coefficient'].abs()
    sorted_coef = sorted_coef.sort_values('Abs')
    
    # Color based on positive/negative
    colors = ['green' if x > 0 else 'red' for x in sorted_coef['Coefficient']]
    
    ax.barh(sorted_coef['Feature Name'], sorted_coef['Coefficient'], color=colors)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Coefficient Value', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)
    ax.set_title(f'Feature Importance for {target_name}', fontsize=14)
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    if save:
        save_plot(fig, 'regression_coefficients.png')
    
    return fig


def plot_model_comparison(
    summary: pd.DataFrame,
    save: bool = True
) -> plt.Figure:
    """
    Plot comparison of regression models.
    
    Parameters
    ----------
    summary : pd.DataFrame
        Model comparison summary
    save : bool
        Whether to save
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZES['wide'])
    
    # R² comparison
    axes[0].bar(summary['Model'], summary['R² Score'], color='steelblue')
    axes[0].set_ylabel('R² Score', fontsize=12)
    axes[0].set_title('Model R² Comparison', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    
    # RMSE comparison
    axes[1].bar(summary['Model'], summary['RMSE'], color='coral')
    axes[1].set_ylabel('RMSE', fontsize=12)
    axes[1].set_title('Model RMSE Comparison', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save:
        save_plot(fig, 'model_comparison.png')
    
    return fig


def plot_economic_cycles(
    df: pd.DataFrame,
    country: str,
    gdp_code: str = 'NY.GDP.MKTP.KD.ZG',
    unemployment_code: str = 'SL.UEM.TOTL.ZS',
    highlight_recessions: bool = True,
    save: bool = True
) -> plt.Figure:
    """
    Plot economic cycles with recession highlighting.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data
    country : str
        Country to analyze
    gdp_code : str
        GDP growth indicator code
    unemployment_code : str
        Unemployment indicator code
    highlight_recessions : bool
        Whether to highlight recession periods
    save : bool
        Whether to save
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    fig, ax1 = plt.subplots(figsize=FIGURE_SIZES['wide'])
    
    # Filter GDP data
    gdp_data = df[
        (df['Country Name'] == country) &
        (df['Series Code'] == gdp_code)
    ].sort_values('Year')
    
    # Plot GDP
    if not gdp_data.empty:
        ax1.plot(
            gdp_data['Year'],
            gdp_data['Value'],
            'b-',
            linewidth=2,
            label='GDP Growth (%)'
        )
        ax1.set_ylabel('GDP Growth (%)', color='blue', fontsize=12)
        ax1.tick_params(axis='y', labelcolor='blue')
        ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    # Plot unemployment on secondary axis
    unemp_data = df[
        (df['Country Name'] == country) &
        (df['Series Code'] == unemployment_code)
    ].sort_values('Year')
    
    if not unemp_data.empty:
        ax2 = ax1.twinx()
        ax2.plot(
            unemp_data['Year'],
            unemp_data['Value'],
            'r-',
            linewidth=2,
            label='Unemployment (%)'
        )
        ax2.set_ylabel('Unemployment (%)', color='red', fontsize=12)
        ax2.tick_params(axis='y', labelcolor='red')
    
    # Highlight recessions
    if highlight_recessions:
        for start, end in RECESSION_PERIODS:
            ax1.axvspan(start, end, alpha=0.2, color='gray')
    
    ax1.set_xlabel('Year', fontsize=12)
    ax1.set_title(f'Economic Cycles: {country}', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    if 'ax2' in locals():
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    else:
        ax1.legend(loc='upper left')
    
    plt.tight_layout()
    
    if save:
        save_plot(fig, f'economic_cycles_{country.replace(" ", "_")}.png')
    
    return fig


def plot_gdp_heatmap(
    pivot_data: pd.DataFrame,
    title: str = 'GDP Growth Heatmap',
    save: bool = True
) -> plt.Figure:
    """
    Create GDP growth heatmap by country and year.
    
    Parameters
    ----------
    pivot_data : pd.DataFrame
        Pivot table (countries as index, years as columns)
    title : str
        Plot title
    save : bool
        Whether to save
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    from matplotlib.colors import LinearSegmentedColormap
    
    fig, ax = plt.subplots(figsize=FIGURE_SIZES['heatmap'])
    
    # Custom colormap
    cmap = LinearSegmentedColormap.from_list('gdp', GDP_HEATMAP_COLORS, N=100)
    
    sns.heatmap(
        pivot_data,
        cmap=cmap,
        center=0,
        annot=True,
        fmt='.1f',
        linewidths=0.5,
        ax=ax
    )
    
    ax.set_title(title, fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save:
        save_plot(fig, 'gdp_heatmap.png')
    
    return fig


def create_dashboard_figure(
    df: pd.DataFrame,
    country: str,
    indicators: List[str],
    save: bool = True
) -> plt.Figure:
    """
    Create a multi-panel economic dashboard.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long format data
    country : str
        Country to analyze
    indicators : List[str]
        Indicators to include
    save : bool
        Whether to save
    
    Returns
    -------
    plt.Figure
        Created figure
    """
    n_indicators = len(indicators)
    cols = 2
    rows = (n_indicators + 1) // 2
    
    fig, axes = plt.subplots(rows, cols, figsize=FIGURE_SIZES['dashboard'])
    axes = axes.flatten()
    
    for i, indicator in enumerate(indicators):
        ax = axes[i]
        
        data = df[
            (df['Country Name'] == country) &
            (df['Series Code'] == indicator)
        ].sort_values('Year')
        
        if data.empty:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
        else:
            ax.plot(data['Year'], data['Value'], marker='o', linewidth=2)
            
            # Add trend line
            if len(data) > 2:
                z = np.polyfit(data['Year'], data['Value'], 1)
                p = np.poly1d(z)
                ax.plot(data['Year'], p(data['Year']), 'r--', alpha=0.7)
        
        ax.set_title(INDICATOR_NAMES.get(indicator, indicator)[:30], fontsize=10)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(n_indicators, len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle(f'Economic Dashboard: {country}', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if save:
        save_plot(fig, f'dashboard_{country.replace(" ", "_")}.png')
    
    return fig


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Visualization module loaded successfully")
