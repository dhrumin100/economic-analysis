"""
Centralized Configuration for Economic Data Analysis
=====================================================
All configurable parameters in one place.
Modify this file to change analysis behavior without touching core code.
"""

from pathlib import Path

# ============================================================================
# PATH CONFIGURATION
# ============================================================================

# Base directory (project root)
BASE_DIR = Path(__file__).parent.parent

# Data directories
DATA_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "output"
PLOTS_DIR = OUTPUT_DIR / "plots"
DATA_OUTPUT_DIR = OUTPUT_DIR / "data"

# Data file paths
DATA_FILE = DATA_DIR / "Data.csv"
METADATA_FILE = DATA_DIR / "Series_Metadata.csv"

# Output file paths
PROCESSED_DATA_FILE = DATA_OUTPUT_DIR / "processed_data.csv"
COUNTRY_PROFILES_FILE = DATA_OUTPUT_DIR / "country_profiles.csv"
CLUSTERED_PROFILES_FILE = DATA_OUTPUT_DIR / "clustered_profiles.csv"
PCA_RESULTS_FILE = DATA_OUTPUT_DIR / "pca_results.csv"


# ============================================================================
# ECONOMIC INDICATORS CONFIGURATION
# ============================================================================

# Key economic indicators used throughout the analysis
INDICATORS = {
    # GDP Indicators
    'GDP_GROWTH': 'NY.GDP.MKTP.KD.ZG',           # GDP growth (annual %)
    'GDP_PCAP_GROWTH': 'NY.GDP.PCAP.KD.ZG',      # GDP per capita growth (annual %)
    'GDP_PCAP_PPP': 'NY.GDP.PCAP.PP.KD',         # GDP per capita, PPP
    
    # Trade Indicators
    'EXPORTS': 'NE.EXP.GNFS.ZS',                 # Exports of goods and services (% of GDP)
    'IMPORTS': 'NE.IMP.GNFS.ZS',                 # Imports of goods and services (% of GDP)
    
    # Investment Indicators
    'INVESTMENT': 'NE.GDI.TOTL.ZS',              # Gross capital formation (% of GDP)
    'CONSUMPTION': 'NE.CON.TOTL.ZS',             # Final consumption expenditure (% of GDP)
    'SAVINGS': 'NY.GNS.ICTR.ZS',                 # Gross savings (% of GDP)
    'FDI': 'BX.KLT.DINV.WD.GD.ZS',              # Foreign direct investment (% of GDP)
    
    # Other Indicators
    'INFLATION': 'FP.CPI.TOTL.ZG',               # Inflation, consumer prices (annual %)
    'UNEMPLOYMENT': 'SL.UEM.TOTL.ZS',            # Unemployment, total (% of labor force)
    'DEBT': 'GC.DOD.TOTL.GD.ZS',                # Central government debt (% of GDP)
}

# Reverse mapping: code -> friendly name
INDICATOR_NAMES = {
    'NY.GDP.MKTP.KD.ZG': 'GDP Growth (%)',
    'NY.GDP.PCAP.KD.ZG': 'GDP per Capita Growth (%)',
    'NY.GDP.PCAP.PP.KD': 'GDP per Capita (PPP)',
    'NE.EXP.GNFS.ZS': 'Exports (% of GDP)',
    'NE.IMP.GNFS.ZS': 'Imports (% of GDP)',
    'NE.GDI.TOTL.ZS': 'Gross Capital Formation (% of GDP)',
    'NE.CON.TOTL.ZS': 'Final Consumption (% of GDP)',
    'NY.GNS.ICTR.ZS': 'Gross Savings (% of GDP)',
    'BX.KLT.DINV.WD.GD.ZS': 'FDI Inflows (% of GDP)',
    'FP.CPI.TOTL.ZG': 'Inflation Rate (%)',
    'SL.UEM.TOTL.ZS': 'Unemployment Rate (%)',
    'GC.DOD.TOTL.GD.ZS': 'Government Debt (% of GDP)',
}

# Primary indicators for analysis (subset most commonly used)
PRIMARY_INDICATORS = [
    'NY.GDP.MKTP.KD.ZG',   # GDP Growth
    'NY.GDP.PCAP.KD.ZG',   # GDP per Capita Growth
    'NE.EXP.GNFS.ZS',      # Exports
    'NE.IMP.GNFS.ZS',      # Imports
    'NE.GDI.TOTL.ZS',      # Investment
]


# ============================================================================
# COUNTRY CONFIGURATION
# ============================================================================

# Major economies for comparison and visualization
MAJOR_ECONOMIES = [
    'United States',
    'China',
    'Japan',
    'Germany',
    'United Kingdom',
    'France',
    'India',
    'Italy',
    'Brazil',
    'Canada',
]

# Developed vs Developing country classification
DEVELOPED_COUNTRIES = [
    'United States', 'Germany', 'United Kingdom', 'France', 
    'Japan', 'Canada', 'Italy', 'Australia'
]

DEVELOPING_COUNTRIES = [
    'China', 'India', 'Brazil', 'Russia', 
    'Mexico', 'Indonesia', 'Turkey', 'South Africa'
]

# Known recession periods (for visualization)
RECESSION_PERIODS = [
    (1980, 1982),   # Early 80s recession
    (1990, 1991),   # Early 90s recession
    (2001, 2001),   # Dot-com bust
    (2007, 2009),   # Global Financial Crisis
    (2020, 2020),   # COVID-19
]


# ============================================================================
# ANALYSIS PARAMETERS
# ============================================================================

# Clustering configuration
CLUSTERING_CONFIG = {
    'n_clusters': 5,            # Number of K-Means clusters
    'random_state': 42,         # For reproducibility
    'n_init': 10,               # Number of K-Means initializations
    'max_iter': 300,            # Maximum iterations
}

# Time series configuration
TIME_SERIES_CONFIG = {
    'decomposition_period': 10,          # Period for seasonal decomposition
    'arima_orders': [(1,1,1), (2,1,2), (0,1,1)],  # ARIMA orders to try
    'train_split': 0.8,                  # Train/test split ratio
    'forecast_confidence': 0.95,         # Confidence level for forecasts
}

# Regression configuration
REGRESSION_CONFIG = {
    'test_size': 0.2,           # Test set proportion
    'random_state': 42,         # For reproducibility
    'ridge_alpha': 1.0,         # Ridge regularization strength
    'lasso_alpha': 0.1,         # Lasso regularization strength
}

# PCA configuration
PCA_CONFIG = {
    'n_components': 2,          # Number of principal components
}


# ============================================================================
# DATA PROCESSING CONFIGURATION
# ============================================================================

# File encoding options (tried in order)
FILE_ENCODINGS = ['utf-8', 'latin1', 'cp1252', 'iso-8859-1']

# Year range for analysis
DEFAULT_START_YEAR = 1990
DEFAULT_END_YEAR = 2022

# Minimum data threshold (countries with less data are excluded)
MIN_DATA_COVERAGE = 0.7  # Require at least 70% of years to have data


# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================

# Plot style
PLOT_STYLE = 'ggplot'
COLOR_PALETTE = 'Set2'

# Figure sizes
FIGURE_SIZES = {
    'default': (12, 6),
    'wide': (16, 8),
    'square': (10, 10),
    'dashboard': (16, 12),
    'heatmap': (16, 10),
}

# Color scheme for GDP growth heatmap
GDP_HEATMAP_COLORS = [
    '#d73027', '#f46d43', '#fdae61', '#fee08b', '#ffffbf',
    '#d9ef8b', '#a6d96a', '#66bd63', '#1a9850'
]


# ============================================================================
# DASHBOARD CONFIGURATION
# ============================================================================

# Streamlit page configuration
DASHBOARD_CONFIG = {
    'page_title': 'Global Economic Analysis Dashboard',
    'page_icon': '📊',
    'layout': 'wide',
    'initial_sidebar_state': 'expanded',
}

# Default number of top countries to display
DEFAULT_TOP_N_COUNTRIES = 10


# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_LEVEL = 'INFO'


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_indicator_name(code: str) -> str:
    """Get human-readable name for an indicator code."""
    return INDICATOR_NAMES.get(code, code)


def get_indicator_code(name: str) -> str:
    """Get indicator code from friendly name."""
    for code, friendly_name in INDICATOR_NAMES.items():
        if friendly_name == name:
            return code
    return name


def ensure_directories():
    """Create output directories if they don't exist."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
