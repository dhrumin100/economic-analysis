"""Analysis package initialization."""
from src.analysis.indicators import analyze_indicators, compare_countries
from src.analysis.time_series import build_arima_model, decompose_time_series
from src.analysis.clustering import cluster_countries, perform_pca
from src.analysis.regression import train_regression_models, compare_regularization
