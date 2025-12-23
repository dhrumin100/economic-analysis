# 🌍 Global Economic Data Analysis Dashboard

A Python-based data science project that analyzes **World Bank economic indicators** using machine learning and statistical methods, with an interactive Streamlit dashboard for visualization.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📖 Table of Contents

1. [What This Project Does](#-what-this-project-does)
2. [How to Run (Step-by-Step)](#-how-to-run-step-by-step)
3. [Analysis Explained](#-analysis-explained)
4. [Project Structure](#-project-structure)
5. [Technology Stack](#-technology-stack)
6. [Screenshots](#-screenshots)
7. [For Academic Submission](#-for-academic-submission)

---

## 🎯 What This Project Does

This project performs **comprehensive economic analysis** on World Bank data to understand global economic trends and patterns.

### Key Features

| Feature | What It Does |
|---------|--------------|
| **Economic Indicators Analysis** | Analyzes GDP growth, exports, imports, inflation, unemployment across countries |
| **Country Comparison** | Compares economic performance of multiple countries over time |
| **Time Series Forecasting** | Uses ARIMA models to predict future economic trends |
| **Country Clustering** | Groups similar countries using K-Means algorithm |
| **Regression Analysis** | Identifies relationships between economic factors |
| **Interactive Dashboard** | Web-based visualization with filters and charts |

### What Questions Does It Answer?

- 📈 How has GDP growth changed over the last 30 years?
- 🌎 Which countries have similar economic profiles?
- 📊 What factors influence GDP growth the most?
- 🔮 What are the predicted economic trends for next 5 years?
- 📉 How did recessions affect different economies?

---

## 🚀 How to Run (Step-by-Step)

### Prerequisites

- Python 3.8 or higher installed
- Git installed
- Internet connection (to clone repository)

### Complete Installation Commands

Open your terminal/command prompt and run these commands one by one:

```bash
# Step 1: Clone the repository
git clone https://github.com/dhrumin100/economic-analysis.git

# Step 2: Go into the project folder
cd economic-analysis

# Step 3: Install all required packages
pip install -r requirements.txt

# Step 4: Run the complete analysis pipeline
python run_analysis.py

# Step 5: Launch the interactive dashboard
streamlit run app.py
```

### What Happens at Each Step?

| Step | Command | What It Does |
|------|---------|--------------|
| 1 | `git clone ...` | Downloads all project files to your computer |
| 2 | `cd economic-analysis` | Enters the project folder |
| 3 | `pip install -r requirements.txt` | Installs: pandas, numpy, scikit-learn, statsmodels, streamlit, plotly, etc. |
| 4 | `python run_analysis.py` | Loads data → Cleans data → Runs ML models → Saves results |
| 5 | `streamlit run app.py` | Opens web dashboard at `http://localhost:8501` |

### Expected Output from Step 4

```
================================================================================
  GLOBAL ECONOMIC DATA ANALYSIS PIPELINE
================================================================================

Phase 1: Data Loading and Preprocessing
  - Loaded 11,784 rows of economic data
  - Processed into 2,500,000+ data points

Phase 2: Economic Indicators Analysis
  - Calculated statistics for 12 indicators
  - Generated correlation matrices

Phase 3: Time Series Analysis  
  - Built ARIMA(1,1,1) forecasting model
  - RMSE: 2.34

Phase 4: Country Clustering
  - Clustered 33 countries into 5 groups
  - Silhouette Score: 0.35

Phase 5: Regression Analysis
  - Best model: Linear Regression
  - R² Score: 0.58

================================================================================
  ANALYSIS COMPLETE - Dashboard ready!
================================================================================
```

---

## 📊 Analysis Explained

### 1. Data Source

- **Source**: [World Bank Development Indicators](https://data.worldbank.org/)
- **Time Period**: 1960 - 2022
- **Countries**: 200+ countries and regions
- **Indicators**: 1,400+ economic indicators

### 2. Economic Indicators Analyzed

| Indicator | Code | What It Measures |
|-----------|------|------------------|
| GDP Growth | `NY.GDP.MKTP.KD.ZG` | Annual % change in country's economic output |
| GDP per Capita | `NY.GDP.PCAP.KD.ZG` | Economic output divided by population |
| Exports | `NE.EXP.GNFS.ZS` | Goods & services sold to other countries (% of GDP) |
| Imports | `NE.IMP.GNFS.ZS` | Goods & services bought from other countries (% of GDP) |
| Investment | `NE.GDI.TOTL.ZS` | Money invested in economy (% of GDP) |
| Savings | `NY.GNS.ICTR.ZS` | Money saved by households & businesses (% of GDP) |
| Inflation | `FP.CPI.TOTL.ZG` | Rate of price increase (%) |
| Unemployment | `SL.UEM.TOTL.ZS` | % of workforce without jobs |

### 3. Machine Learning Techniques Used

#### K-Means Clustering
- **Purpose**: Group countries with similar economic profiles
- **How it works**: 
  1. Takes economic indicators for each country
  2. Finds 5 clusters of similar countries
  3. Example: USA, Germany, Japan in one cluster (developed); India, Brazil in another (emerging)

#### PCA (Principal Component Analysis)
- **Purpose**: Visualize high-dimensional data in 2D
- **How it works**:
  1. Reduces 12 economic indicators to 2 dimensions
  2. Plots countries on a scatter plot
  3. Countries close together have similar economies

#### ARIMA Time Series Forecasting
- **Purpose**: Predict future economic values
- **How it works**:
  1. Learns patterns from historical data
  2. Uses Auto-Regressive (past values) + Moving Average (past errors)
  3. Forecasts next 5 years

#### Linear Regression
- **Purpose**: Find relationships between economic factors
- **How it works**:
  1. Predicts GDP growth using other factors
  2. Shows which factors influence GDP most
  3. Compares Linear, Ridge, and Lasso regression

### 4. Data Processing Pipeline

```
Raw Data (CSV)
     ↓
Load with encoding detection (UTF-8, Latin1)
     ↓
Reshape: Wide format → Long format
     ↓
Clean: Remove nulls, convert types
     ↓
Analyze: Statistics, correlations
     ↓
ML Models: Clustering, Regression, ARIMA
     ↓
Visualize: Charts, Dashboard
     ↓
Output: CSV files, PNG plots
```

---

## 📁 Project Structure

```
economic-analysis/
│
├── 📂 config/
│   └── settings.py          # All configuration (indicators, parameters)
│
├── 📂 src/                   # Source code modules
│   ├── data_loader.py        # Load CSV with encoding detection
│   ├── preprocessing.py      # Clean and reshape data
│   ├── visualization.py      # Create all charts
│   ├── utils.py              # Helper functions
│   └── 📂 analysis/
│       ├── indicators.py     # GDP, exports analysis
│       ├── time_series.py    # ARIMA forecasting
│       ├── clustering.py     # K-Means, PCA
│       └── regression.py     # Linear, Ridge, Lasso
│
├── 📂 dataset/               # Input data
│   ├── Data.csv              # World Bank economic data
│   └── Series_Metadata.csv   # Indicator descriptions
│
├── 📂 output/                # Generated outputs
│   ├── 📂 data/              # Processed CSV files
│   └── 📂 plots/             # Generated charts (PNG)
│
├── app.py                    # Streamlit dashboard
├── run_analysis.py           # Main entry point
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

### Key Files Explained

| File | Purpose |
|------|---------|
| `run_analysis.py` | Main script - runs everything in sequence |
| `app.py` | Interactive web dashboard |
| `config/settings.py` | Change parameters without editing code |
| `src/data_loader.py` | Handles different file encodings |
| `src/analysis/clustering.py` | K-Means + PCA implementation |
| `src/analysis/time_series.py` | ARIMA forecasting |

---

## 🛠️ Technology Stack

| Category | Technologies |
|----------|--------------|
| **Language** | Python 3.8+ |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn (K-Means, PCA, Regression) |
| **Time Series** | Statsmodels (ARIMA, ADF test) |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Dashboard** | Streamlit |
| **Version Control** | Git, GitHub |

### Dependencies (requirements.txt)

```
pandas>=2.0.0          # Data manipulation
numpy>=1.24.0          # Numerical computing
matplotlib>=3.7.0      # Static plotting
seaborn>=0.12.0        # Statistical visualization
plotly>=5.15.0         # Interactive charts
scikit-learn>=1.3.0    # Machine learning
statsmodels>=0.14.0    # Time series analysis
streamlit>=1.28.0      # Web dashboard
openpyxl>=3.1.0        # Excel file support
```

---

## 📷 Screenshots

### Dashboard Preview

The dashboard has 4 main pages:

| Page | Description |
|------|-------------|
| **📈 Economic Indicators** | Line charts showing indicator trends over time |
| **🌎 Country Comparison** | Compare multiple countries side-by-side |
| **📊 Time Series** | Trend lines, moving averages, recession highlighting |
| **🔍 Clustering** | PCA visualization of country clusters |

---

## 🎓 For Academic Submission

This project is designed for **diploma/degree final year submission**.

### Documentation Available

- **ACADEMIC_README.md** - Detailed academic documentation with:
  - Problem Statement
  - Objectives
  - System Architecture
  - Methodology
  - Results & Analysis
  - Limitations
  - Future Scope
  - Viva Preparation Guide

### Key Points for Viva

1. **What ML techniques are used?**
   - K-Means Clustering, PCA, ARIMA, Linear/Ridge/Lasso Regression

2. **What is the data source?**
   - World Bank Development Indicators (1960-2022)

3. **What are the limitations?**
   - Missing data for some countries, static dataset, fixed cluster count

4. **How is the data preprocessed?**
   - Encoding detection → Wide-to-long reshape → Type conversion → Null handling

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/NewFeature`)
3. Commit changes (`git commit -m 'Add NewFeature'`)
4. Push to branch (`git push origin feature/NewFeature`)
5. Open Pull Request

---

## 📝 License

MIT License - Free for educational and research purposes.

---

## 📧 Contact

- **GitHub**: [dhrumin100](https://github.com/dhrumin100)
- **Repository**: [economic-analysis](https://github.com/dhrumin100/economic-analysis)

---

**Built with ❤️ for global economic analysis**
