#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Economic Data Analysis Pipeline
================================
Main entry point for running the complete economic analysis.

This script orchestrates all analysis phases:
1. Data loading and preprocessing
2. Economic indicators analysis
3. Time series analysis and forecasting
4. Country clustering and PCA
5. Regression analysis
6. Visualization generation

Usage:
    python run_analysis.py [--skip-plots] [--verbose]

After running, start the dashboard:
    streamlit run app.py
"""

import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import configuration
from config.settings import (
    ensure_directories, PRIMARY_INDICATORS, MAJOR_ECONOMIES,
    INDICATORS, DEVELOPED_COUNTRIES, DEVELOPING_COUNTRIES
)

# Import modules
from src.data_loader import load_economic_data, filter_to_available_countries
from src.preprocessing import (
    preprocess_pipeline, create_country_profile_matrix, clean_for_clustering
)
from src.analysis.indicators import (
    analyze_indicators, compare_countries, calculate_correlations
)
from src.analysis.time_series import (
    find_best_arima, decompose_time_series, test_stationarity
)
from src.analysis.clustering import cluster_countries, perform_pca
from src.analysis.regression import (
    prepare_regression_data, train_regression_models, compare_regularization
)
from src.visualization import (
    plot_indicator_trends, plot_correlation_heatmap, plot_clustering_pca,
    plot_arima_forecast, plot_regression_coefficients, plot_model_comparison,
    plot_economic_cycles, create_dashboard_figure
)
from src.utils import setup_logging, save_dataframe, print_section, timer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Run Economic Data Analysis Pipeline'
    )
    parser.add_argument(
        '--skip-plots',
        action='store_true',
        help='Skip plot generation'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    parser.add_argument(
        '--country',
        type=str,
        default='United States',
        help='Primary country for detailed analysis'
    )
    return parser.parse_args()


@timer
def phase_1_load_data():
    """Phase 1: Load and preprocess data."""
    print_section("Phase 1: Data Loading and Preprocessing")
    
    # Load raw data
    logging.info("Loading raw data...")
    data_df, metadata_df = load_economic_data()
    
    logging.info(f"  Raw data: {data_df.shape[0]} rows, {data_df.shape[1]} columns")
    logging.info(f"  Metadata: {metadata_df.shape[0]} series definitions")
    
    # Preprocess data
    logging.info("Preprocessing data...")
    processed_df = preprocess_pipeline(data_df)
    
    logging.info(f"  Processed: {len(processed_df)} records")
    logging.info(f"  Years: {processed_df['Year'].min()} - {processed_df['Year'].max()}")
    logging.info(f"  Countries: {processed_df['Country Name'].nunique()}")
    logging.info(f"  Indicators: {processed_df['Series Code'].nunique()}")
    
    # Save processed data
    save_dataframe(processed_df, 'processed_data.csv', index=False)
    
    return processed_df


@timer
def phase_2_indicators_analysis(df, country='United States', generate_plots=True):
    """Phase 2: Economic indicators analysis."""
    print_section("Phase 2: Economic Indicators Analysis")
    
    # Get available countries
    available_countries = filter_to_available_countries(MAJOR_ECONOMIES, df)
    logging.info(f"  Analyzing {len(available_countries)} major economies")
    
    # Analyze indicators
    stats = analyze_indicators(df, PRIMARY_INDICATORS)
    logging.info("  Indicator statistics calculated")
    
    if not stats.empty:
        print("\n  Summary Statistics:")
        print(stats[['Count', 'Mean', 'Std', 'Min', 'Max']].to_string())
    
    # Calculate correlations
    corr = calculate_correlations(df, country, PRIMARY_INDICATORS)
    
    if generate_plots and not corr.empty:
        plot_correlation_heatmap(corr, f'Economic Correlations: {country}')
        
        # Plot trends for first indicator
        if available_countries:
            plot_indicator_trends(
                df, 
                PRIMARY_INDICATORS[0], 
                available_countries[:5],
                'GDP Growth Trends - Major Economies'
            )
    
    return stats, corr


@timer
def phase_3_time_series(df, country='United States', generate_plots=True):
    """Phase 3: Time series analysis and forecasting."""
    print_section("Phase 3: Time Series Analysis")
    
    # Get GDP growth time series for the country
    indicator = INDICATORS['GDP_GROWTH']
    
    ts_data = df[
        (df['Country Name'] == country) &
        (df['Series Code'] == indicator)
    ].sort_values('Year')
    
    if ts_data.empty:
        logging.warning(f"  No GDP data for {country}")
        return None
    
    ts = ts_data.set_index('Year')['Value'].dropna()
    logging.info(f"  Time series for {country}: {len(ts)} years")
    
    # Test stationarity
    stationarity = test_stationarity(ts)
    logging.info(f"  Stationarity: {stationarity.message}")
    logging.info(f"  ADF Statistic: {stationarity.adf_statistic:.4f}")
    logging.info(f"  p-value: {stationarity.p_value:.4f}")
    
    # Decompose time series
    decomposition = decompose_time_series(ts, period=10)
    if decomposition:
        logging.info("  Decomposition: Complete")
    
    # Build ARIMA model
    best_model = find_best_arima(ts)
    
    if best_model:
        logging.info(f"  Best ARIMA: {best_model.order}")
        logging.info(f"  RMSE: {best_model.rmse:.4f}")
        logging.info(f"  MAE: {best_model.mae:.4f}")
        
        if generate_plots:
            plot_arima_forecast(best_model, 'GDP Growth (%)')
    
    return best_model


@timer
def phase_4_clustering(df, generate_plots=True):
    """Phase 4: Country clustering and PCA."""
    print_section("Phase 4: Country Clustering")
    
    # Create country profiles
    logging.info("  Creating country profiles...")
    profile_matrix = create_country_profile_matrix(df)
    
    if profile_matrix.empty:
        logging.error("  Could not create profile matrix")
        return None, None
    
    logging.info(f"  Profile matrix: {profile_matrix.shape[0]} countries x {profile_matrix.shape[1]} indicators")
    
    # Save profiles
    save_dataframe(profile_matrix, 'country_profiles.csv')
    
    # Clean for clustering
    clean_profiles = clean_for_clustering(profile_matrix)
    
    # Cluster countries
    logging.info("  Running K-Means clustering...")
    clustering_result = cluster_countries(clean_profiles, n_clusters=5)
    
    if clustering_result is None:
        logging.error("  Clustering failed")
        return None, None
    
    logging.info(f"  Clusters: {clustering_result.n_clusters}")
    logging.info(f"  Silhouette Score: {clustering_result.silhouette:.4f}")
    
    # Save clustered profiles
    save_dataframe(clustering_result.clustered_data, 'clustered_profiles.csv')
    
    # Print cluster sizes
    cluster_sizes = clustering_result.clustered_data['Cluster'].value_counts().sort_index()
    logging.info("  Cluster sizes: " + str(cluster_sizes.to_dict()))
    
    # Perform PCA
    logging.info("  Running PCA...")
    pca_result = perform_pca(clustering_result.clustered_data)
    
    if pca_result:
        logging.info(f"  PCA Variance Explained: {pca_result.total_variance_explained:.2f}%")
        save_dataframe(pca_result.transformed_data, 'pca_results.csv')
        
        if generate_plots:
            plot_clustering_pca(pca_result.transformed_data, pca_result.explained_variance)
    
    return clustering_result, pca_result


@timer
def phase_5_regression(df, country='United States', generate_plots=True):
    """Phase 5: Regression analysis."""
    print_section("Phase 5: Regression Analysis")
    
    # Define target and predictors
    target = INDICATORS['GDP_GROWTH']
    predictors = [
        INDICATORS['INVESTMENT'],
        INDICATORS['EXPORTS'],
        INDICATORS['IMPORTS'],
    ]
    
    # Prepare data
    X, y = prepare_regression_data(df, target, predictors, country)
    
    if X is None or y is None:
        logging.warning(f"  Insufficient data for regression in {country}")
        return None
    
    logging.info(f"  Data prepared: {len(X)} samples, {len(predictors)} features")
    
    # Compare models
    comparison = compare_regularization(X, y)
    
    if comparison:
        logging.info(f"  Best model: {comparison.best_model}")
        logging.info(f"  Best R²: {comparison.best_r2:.4f}")
        
        print("\n  Model Comparison:")
        print(comparison.summary.to_string())
        
        if generate_plots:
            # Plot best model coefficients
            best_result = comparison.results[comparison.best_model]
            plot_regression_coefficients(best_result.coefficients, 'GDP Growth')
            plot_model_comparison(comparison.summary)
    
    return comparison


def main():
    """Main execution function."""
    args = parse_args()
    
    # Setup
    log_level = 'DEBUG' if args.verbose else 'INFO'
    setup_logging(level=log_level)
    ensure_directories()
    
    start_time = datetime.now()
    
    print("=" * 80)
    print("  GLOBAL ECONOMIC DATA ANALYSIS PIPELINE")
    print(f"  Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    generate_plots = not args.skip_plots
    country = args.country
    
    try:
        # Phase 1: Load and preprocess
        processed_df = phase_1_load_data()
        
        # Check if country is available
        available = processed_df['Country Name'].unique().tolist()
        if country not in available:
            logging.warning(f"{country} not in data, using first available")
            country = available[0] if available else 'United States'
        
        # Phase 2: Indicators analysis
        stats, corr = phase_2_indicators_analysis(
            processed_df, country, generate_plots
        )
        
        # Phase 3: Time series
        arima_result = phase_3_time_series(
            processed_df, country, generate_plots
        )
        
        # Phase 4: Clustering
        clustering_result, pca_result = phase_4_clustering(
            processed_df, generate_plots
        )
        
        # Phase 5: Regression
        regression_result = phase_5_regression(
            processed_df, country, generate_plots
        )
        
        # Additional visualizations
        if generate_plots:
            print_section("Generating Additional Visualizations")
            
            # Economic cycles
            plot_economic_cycles(processed_df, country)
            logging.info("  Generated economic cycles plot")
            
            # Dashboard
            create_dashboard_figure(processed_df, country, PRIMARY_INDICATORS)
            logging.info("  Generated dashboard figure")
        
        # Summary
        elapsed = datetime.now() - start_time
        
        print("\n" + "=" * 80)
        print("  ANALYSIS COMPLETE")
        print("=" * 80)
        print(f"\n  Total time: {elapsed.total_seconds():.2f} seconds")
        print("\n  Output files saved to: output/data/")
        print("  Plots saved to: output/plots/")
        print("\n  To view the interactive dashboard, run:")
        print("    streamlit run app.py")
        print("=" * 80)
        
        return 0
        
    except Exception as e:
        logging.error(f"Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
