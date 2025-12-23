# 🌍 Global Economic Data Analysis Dashboard

A comprehensive Python-based data science application for analyzing World Bank economic indicators with interactive visualization.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/economic-analysis-dashboard.git
cd economic-analysis-dashboard
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Analysis

```bash
python run_analysis.py
```

### 4. Launch the Dashboard

```bash
streamlit run app.py
```

The dashboard will open at: `http://localhost:8501`

---

## 📸 Screenshots

| Economic Indicators | Country Comparison |
|:---:|:---:|
| Line charts over time | Multi-country comparison |

| Time Series | Clustering |
|:---:|:---:|
| Trend analysis with MA | PCA visualization |

---

## ✨ Features

### 📊 Analysis Capabilities

| Feature | Description |
|---------|-------------|
| **Economic Indicators** | GDP, exports, imports, investment, inflation analysis |
| **Country Comparison** | Compare performance across multiple countries |
| **Time Series** | Trend lines, moving averages, ARIMA forecasting |
| **Clustering** | K-Means clustering with PCA visualization |
| **Regression** | Linear, Ridge, and Lasso regression comparison |

### 🎛️ Dashboard Pages

1. **📈 Economic Indicators** - Interactive line charts with country filtering
2. **🌎 Country Comparison** - Multi-country comparison (line/bar/heatmap)
3. **📊 Time Series Analysis** - Trend lines, moving averages, recession highlighting
4. **🔍 Clustering Insights** - PCA visualization and cluster profiling

---

## 📁 Project Structure

```
├── config/
│   └── settings.py          # Centralized configuration
├── src/
│   ├── data_loader.py       # Data loading with encoding detection
│   ├── preprocessing.py     # Data transformation
│   ├── visualization.py     # Plotting functions
│   ├── utils.py             # Helper utilities
│   └── analysis/
│       ├── indicators.py    # Economic indicators
│       ├── time_series.py   # ARIMA forecasting
│       ├── clustering.py    # K-Means + PCA
│       └── regression.py    # Regression models
├── dataset/
│   ├── Data.csv             # World Bank data
│   └── Series_Metadata.csv  # Indicator metadata
├── output/
│   ├── data/                # Processed outputs
│   └── plots/               # Visualizations
├── app.py                   # Streamlit dashboard
├── run_analysis.py          # Main entry point
└── requirements.txt         # Dependencies
```

---

## 🛠️ Technology Stack

| Component | Technology |
|-----------|------------|
| **Language** | Python 3.8+ |
| **Data** | Pandas, NumPy |
| **ML** | Scikit-learn |
| **Statistics** | Statsmodels |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Dashboard** | Streamlit |

---

## 📦 Dependencies

```txt
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.15.0
scikit-learn>=1.3.0
statsmodels>=0.14.0
streamlit>=1.28.0
openpyxl>=3.1.0
```

---

## 🌐 Deploy to Streamlit Cloud

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Set main file: `app.py`
5. Click Deploy!

---

## 📊 Data Source

- **Source**: [World Bank Development Indicators](https://data.worldbank.org/)
- **License**: Open Data (CC BY 4.0)

---

## 🎓 Academic Usage

See [ACADEMIC_README.md](ACADEMIC_README.md) for:
- Detailed problem statement
- Methodology and objectives
- Limitations and future scope
- Viva preparation guide

---

## 📝 License

MIT License - Free for educational and research purposes.

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

**Built with ❤️ for global economic analysis**