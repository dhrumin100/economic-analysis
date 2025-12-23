"""
Global Economic Analysis Dashboard
===================================
Interactive Streamlit dashboard for exploring economic data analysis results.

Usage:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from pathlib import Path

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="Global Economic Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CONFIGURATION
# =============================================================================

# Indicator names mapping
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

MAJOR_ECONOMIES = [
    'United States', 'China', 'Japan', 'Germany', 'United Kingdom',
    'France', 'India', 'Italy', 'Brazil', 'Canada',
]

RECESSION_PERIODS = [
    (1980, 1982), (1990, 1991), (2001, 2001), (2007, 2009), (2020, 2020),
]

# =============================================================================
# DATA LOADING
# =============================================================================

@st.cache_data
def load_dashboard_data():
    """Load all required data files for the dashboard."""
    try:
        # Try new location first, then old location
        data_paths = [
            ('output/data/processed_data.csv', 'output/data/country_profiles.csv', 
             'output/data/clustered_profiles.csv', 'output/data/pca_results.csv'),
            ('processed_data.csv', 'country_profiles.csv', 
             'clustered_profiles.csv', 'pca_results.csv'),
        ]
        
        data = {}
        
        for paths in data_paths:
            processed_path, profiles_path, clustered_path, pca_path = paths
            
            if os.path.exists(processed_path):
                # Load with multiple encoding attempts
                for encoding in ['utf-8', 'latin1', 'cp1252']:
                    try:
                        data['processed'] = pd.read_csv(processed_path, encoding=encoding)
                        break
                    except:
                        continue
                
                if 'processed' in data:
                    data['processed']['Country Name'] = data['processed']['Country Name'].astype(str)
                    
                    if os.path.exists(profiles_path):
                        data['profiles'] = pd.read_csv(profiles_path, index_col=0)
                    if os.path.exists(clustered_path):
                        data['clustered'] = pd.read_csv(clustered_path, index_col=0)
                    if os.path.exists(pca_path):
                        data['pca'] = pd.read_csv(pca_path, index_col=0)
                    
                    return data, None
        
        return None, "Data files not found. Run 'python run_analysis.py' first."
        
    except Exception as e:
        return None, str(e)


def get_indicator_options(df):
    """Get available indicators with display names."""
    available = set(df['Series Code'].unique())
    options = {code: name for code, name in INDICATOR_NAMES.items() if code in available}
    if not options:
        options = {code: code for code in list(available)[:10]}
    return options


def get_countries(df):
    """Get sorted list of countries."""
    return sorted(df['Country Name'].dropna().unique().tolist())


# =============================================================================
# DASHBOARD PAGES
# =============================================================================

def page_economic_indicators(data):
    """Economic Indicators Analysis page."""
    st.header("📈 Economic Indicators Analysis")
    
    df = data['processed']
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        st.markdown("### Filters")
        
        indicators = get_indicator_options(df)
        selected_indicator = st.selectbox(
            "Indicator", list(indicators.keys()),
            format_func=lambda x: indicators[x]
        )
        
        top_n = st.slider("Number of Countries", 5, 20, 10)
        
        years = sorted(df['Year'].unique())
        year_range = st.slider(
            "Year Range",
            int(min(years)), int(max(years)),
            (int(min(years)), int(max(years)))
        )
    
    with col1:
        # Filter data
        mask = (
            (df['Series Code'] == selected_indicator) &
            (df['Year'].between(year_range[0], year_range[1]))
        )
        plot_data = df[mask]
        
        if plot_data.empty:
            st.warning("No data available for selection")
            return
        
        # Top countries by data availability
        top_countries = plot_data.groupby('Country Name')['Value'].count().nlargest(top_n).index.tolist()
        filtered_data = plot_data[plot_data['Country Name'].isin(top_countries)]
        
        # Create plot
        fig = px.line(
            filtered_data, x='Year', y='Value', color='Country Name',
            title=f"{indicators[selected_indicator]} Over Time",
            labels={'Value': indicators[selected_indicator]},
            template="plotly_dark"
        )
        fig.update_layout(height=500, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
        
        # Summary
        st.subheader("Summary Statistics")
        summary = filtered_data.groupby('Country Name')['Value'].describe()
        st.dataframe(summary)


def page_country_comparison(data):
    """Country Comparison page."""
    st.header("🌎 Country Comparison")
    
    df = data['processed']
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Options")
        
        countries = get_countries(df)
        default = [c for c in MAJOR_ECONOMIES if c in countries][:4]
        if not default and countries:
            default = countries[:4]
        
        selected = st.multiselect("Countries", countries, default=default)
        
        indicators = get_indicator_options(df)
        indicator = st.selectbox(
            "Indicator", list(indicators.keys()),
            format_func=lambda x: indicators[x], key="comp_ind"
        )
        
        chart_type = st.radio("Chart Type", ["Line", "Bar", "Heatmap"])
    
    with col2:
        if not selected:
            st.info("Please select at least one country")
            return
        
        filtered = df[(df['Series Code'] == indicator) & (df['Country Name'].isin(selected))]
        
        if filtered.empty:
            st.warning("No data available")
            return
        
        pivot = filtered.pivot(index='Year', columns='Country Name', values='Value')
        
        if chart_type == "Line":
            fig = px.line(pivot, template="plotly_dark",
                         title=f"{indicators[indicator]} Comparison")
        elif chart_type == "Bar":
            fig = px.bar(pivot.tail(10), barmode='group', template="plotly_dark",
                        title=f"{indicators[indicator]} - Last 10 Years")
        else:
            fig = px.imshow(pivot.T, color_continuous_scale='RdBu_r', template="plotly_dark",
                           title=f"{indicators[indicator]} Heatmap")
        
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)


def page_time_series(data):
    """Time Series Analysis page."""
    st.header("📊 Time Series Analysis")
    
    df = data['processed']
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Options")
        
        countries = get_countries(df)
        default_idx = countries.index("United States") if "United States" in countries else 0
        country = st.selectbox("Country", countries, index=default_idx)
        
        indicators = get_indicator_options(df)
        indicator = st.selectbox(
            "Indicator", list(indicators.keys()),
            format_func=lambda x: indicators[x], key="ts_ind"
        )
        
        show_trend = st.checkbox("Show Trend", value=True)
        ma_window = st.slider("Moving Average Window", 3, 10, 5)
        show_recession = st.checkbox("Highlight Recessions", value=False)
    
    with col2:
        ts_data = df[
            (df['Country Name'] == country) & (df['Series Code'] == indicator)
        ].sort_values('Year').copy()
        
        if ts_data.empty:
            st.warning("No data available")
            return
        
        ts_data['MA'] = ts_data['Value'].rolling(window=ma_window, min_periods=1).mean()
        
        fig = go.Figure()
        
        # Actual values
        fig.add_trace(go.Scatter(
            x=ts_data['Year'], y=ts_data['Value'],
            mode='lines+markers', name='Actual',
            line=dict(color='#00b4d8', width=2)
        ))
        
        # Moving average
        fig.add_trace(go.Scatter(
            x=ts_data['Year'], y=ts_data['MA'],
            mode='lines', name=f'{ma_window}-Year MA',
            line=dict(color='#f72585', width=2, dash='dash')
        ))
        
        # Trend line
        if show_trend:
            x = ts_data['Year'].values
            y = ts_data['Value'].values
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            fig.add_trace(go.Scatter(
                x=ts_data['Year'], y=p(x),
                mode='lines', name='Trend',
                line=dict(color='#fb8500', width=2)
            ))
        
        # Recessions
        if show_recession:
            for start, end in RECESSION_PERIODS:
                fig.add_vrect(x0=start, x1=end, fillcolor="gray", opacity=0.2, line_width=0)
        
        fig.update_layout(
            title=f"{indicators[indicator]} in {country}",
            xaxis_title="Year", yaxis_title=indicators[indicator],
            height=500, template="plotly_dark", hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Stats
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Average", f"{ts_data['Value'].mean():.2f}")
        col_b.metric("Minimum", f"{ts_data['Value'].min():.2f}")
        col_c.metric("Maximum", f"{ts_data['Value'].max():.2f}")


def page_clustering(data):
    """Clustering Insights page."""
    st.header("🔍 Economic Clustering Insights")
    
    if 'pca' not in data or 'clustered' not in data:
        st.warning("Clustering data not available. Run 'python run_analysis.py' first.")
        return
    
    pca_data = data['pca']
    clustered_data = data['clustered']
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        st.markdown("### View")
        mode = st.radio("Display", ["PCA Plot", "Cluster Stats", "Cluster Members"])
    
    with col1:
        if mode == "PCA Plot":
            fig = px.scatter(
                pca_data, x='PC1', y='PC2', color='Cluster',
                hover_data=[pca_data.index],
                title='Country Clustering (PCA)',
                template="plotly_dark"
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            st.info("Each point is a country. Countries close together have similar economic profiles.")
        
        elif mode == "Cluster Stats":
            sizes = clustered_data['Cluster'].value_counts().sort_index()
            fig = px.bar(x=sizes.index, y=sizes.values,
                        labels={'x': 'Cluster', 'y': 'Countries'},
                        title='Countries per Cluster', template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        
        else:
            clusters = sorted(clustered_data['Cluster'].unique())
            selected = st.selectbox("Select Cluster", clusters)
            countries = clustered_data[clustered_data['Cluster'] == selected].index.tolist()
            st.write(f"**Cluster {selected}** ({len(countries)} countries):")
            st.write(", ".join(countries))


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application entry point."""
    st.title("🌍 Global Economic Analysis Dashboard")
    st.markdown("Interactive dashboard for analyzing global economic indicators.")
    
    # Load data
    with st.spinner("Loading data..."):
        data, error = load_dashboard_data()
    
    if error or data is None:
        st.error(f"❌ {error}")
        st.markdown("""
        ### Setup Instructions
        
        Run the analysis pipeline first:
        ```bash
        python run_analysis.py
        ```
        Then refresh this page.
        """)
        return
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Choose Page",
        ["📈 Economic Indicators", "🌎 Country Comparison", 
         "📊 Time Series", "🔍 Clustering"]
    )
    
    # Render page
    if "Indicators" in page:
        page_economic_indicators(data)
    elif "Comparison" in page:
        page_country_comparison(data)
    elif "Time Series" in page:
        page_time_series(data)
    else:
        page_clustering(data)
    
    # Footer
    st.markdown("---")
    st.markdown("Data source: World Bank Development Indicators | Built with Streamlit")


if __name__ == "__main__":
    main()