
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import ta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Stock Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better appearance
st.markdown("""
    <style>
    .main > div {
        padding-top: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
        margin-bottom: 10px;
    }
    .uploadedFile {
        display: none;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'symbols_history' not in st.session_state:
    st.session_state.symbols_history = []

@st.cache_data(ttl=300)  # Cache for 5 minutes
def fetch_stock_data(symbol, period):
    """Fetch stock data with caching"""
    try:
        stock = yf.Ticker(symbol)
        data = stock.history(period=period)
        info = stock.info
        return data, info
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return None, None

@st.cache_data(ttl=300)
def calculate_indicators(data):
    """Calculate all technical indicators with caching"""
    df = data.copy()
    
    # Moving Averages
    df['MA20'] = ta.trend.sma_indicator(df['Close'], window=20)
    df['MA50'] = ta.trend.sma_indicator(df['Close'], window=50)
    df['MA200'] = ta.trend.sma_indicator(df['Close'], window=200)
    
    # RSI
    df['RSI'] = ta.momentum.RSIIndicator(df['Close']).rsi()
    
    # MACD
    macd = ta.trend.MACD(df['Close'])
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    df['MACD_Diff'] = macd.macd_diff()
    
    # Bollinger Bands
    bollinger = ta.volatility.BollingerBands(df['Close'])
    df['BB_Upper'] = bollinger.bollinger_hband()
    df['BB_Middle'] = bollinger.bollinger_mavg()
    df['BB_Lower'] = bollinger.bollinger_lband()
    
    # Volume indicators
    df['Volume_MA'] = ta.trend.sma_indicator(df['Volume'], window=20)
    
    # Returns
    df['Daily_Return'] = df['Close'].pct_change()
    df['Cumulative_Return'] = (1 + df['Daily_Return']).cumprod() - 1
    
    # Volatility
    df['Volatility'] = df['Daily_Return'].rolling(window=20).std() * np.sqrt(252)
    
    return df

def create_candlestick_chart(data, symbol):
    """Create interactive candlestick chart"""
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.5, 0.15, 0.15, 0.2],
        subplot_titles=(f'{symbol} Stock Price', 'Volume', 'RSI (14)', 'MACD')
    )
    
    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='OHLC',
            showlegend=True
        ),
        row=1, col=1
    )
    
    # Add Moving Averages
    colors = {'MA20': 'blue', 'MA50': 'orange', 'MA200': 'red'}
    for ma, color in colors.items():
        if ma in data.columns and data[ma].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=data.index,
                    y=data[ma],
                    name=ma,
                    line=dict(color=color, width=1),
                    opacity=0.7
                ),
                row=1, col=1
            )
    
    # Bollinger Bands
    if 'BB_Upper' in data.columns:
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data['BB_Upper'],
                name='BB Upper',
                line=dict(color='gray', width=0.5),
                opacity=0.3,
                showlegend=False
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data['BB_Lower'],
                name='BB Lower',
                line=dict(color='gray', width=0.5),
                opacity=0.3,
                fill='tonexty',
                fillcolor='rgba(128,128,128,0.1)',
                showlegend=False
            ),
            row=1, col=1
        )
    
    # Volume
    colors = ['red' if row['Open'] > row['Close'] else 'green' 
              for _, row in data.iterrows()]
    fig.add_trace(
        go.Bar(
            x=data.index,
            y=data['Volume'],
            marker_color=colors,
            showlegend=False,
            opacity=0.5
        ),
        row=2, col=1
    )
    
    # RSI
    if 'RSI' in data.columns:
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data['RSI'],
                line=dict(color='purple', width=1),
                showlegend=False
            ),
            row=3, col=1
        )
        
        # RSI Levels
        fig.add_hline(y=70, line_dash="dash", line_color="red", 
                     opacity=0.5, row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", 
                     opacity=0.5, row=3, col=1)
    
    # MACD
    if 'MACD' in data.columns:
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data['MACD'],
                name='MACD',
                line=dict(color='blue', width=1)
            ),
            row=4, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data['MACD_Signal'],
                name='Signal',
                line=dict(color='red', width=1)
            ),
            row=4, col=1
        )
        
        fig.add_trace(
            go.Bar(
                x=data.index,
                y=data['MACD_Diff'],
                name='Histogram',
                marker_color='gray',
                opacity=0.3
            ),
            row=4, col=1
        )
    
    # Update layout
    fig.update_layout(
        height=800,
        showlegend=True,
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        margin=dict(l=0, r=10, t=40, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Update y-axis labels
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", row=3, col=1)
    fig.update_yaxes(title_text="MACD", row=4, col=1)
    fig.update_xaxes(title_text="Date", row=4, col=1)
    
    return fig

def calculate_metrics(data):
    """Calculate key performance metrics"""
    if data is None or data.empty:
        return None
    
    current_price = data['Close'].iloc[-1]
    prev_close = data['Close'].iloc[-2] if len(data) > 1 else current_price
    change = current_price - prev_close
    change_pct = (change / prev_close) * 100 if prev_close != 0 else 0
    
    # 52-week metrics
    one_year_ago = datetime.now() - timedelta(days=365)
    year_data = data[data.index >= one_year_ago] if len(data) > 252 else data
    high_52w = year_data['High'].max()
    low_52w = year_data['Low'].min()
    
    # Performance metrics
    total_return = data['Cumulative_Return'].iloc[-1] * 100 if 'Cumulative_Return' in data else 0
    
    # Volatility (annualized)
    if 'Daily_Return' in data:
        volatility = data['Daily_Return'].std() * np.sqrt(252) * 100
    else:
        volatility = 0
    
    # Sharpe Ratio
    risk_free_rate = 0.02  # 2% annual risk-free rate
    if 'Daily_Return' in data and data['Daily_Return'].std() != 0:
        excess_returns = data['Daily_Return'].mean() - (risk_free_rate / 252)
        sharpe_ratio = np.sqrt(252) * excess_returns / data['Daily_Return'].std()
    else:
        sharpe_ratio = 0
    
    return {
        'current_price': current_price,
        'change': change,
        'change_pct': change_pct,
        'high_52w': high_52w,
        'low_52w': low_52w,
        'total_return': total_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'volume': data['Volume'].iloc[-1],
        'avg_volume': data['Volume'].mean(),
        'rsi': data['RSI'].iloc[-1] if 'RSI' in data and not data['RSI'].isna().iloc[-1] else 50
    }

def display_metrics(metrics):
    """Display metrics in a formatted way"""
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            "Current Price",
            f"${metrics['current_price']:.2f}",
            f"{metrics['change']:.2f} ({metrics['change_pct']:.2f}%)"
        )
    
    with col2:
        st.metric(
            "52W High",
            f"${metrics['high_52w']:.2f}",
            f"{((metrics['current_price']/metrics['high_52w'])-1)*100:.1f}%" if metrics['high_52w'] != 0 else "N/A"
        )
    
    with col3:
        st.metric(
            "52W Low",
            f"${metrics['low_52w']:.2f}",
            f"{((metrics['current_price']/metrics['low_52w'])-1)*100:.1f}%" if metrics['low_52w'] != 0 else "N/A"
        )
    
    with col4:
        rsi_value = metrics['rsi']
        rsi_status = "Overbought" if rsi_value > 70 else "Oversold" if rsi_value < 30 else "Neutral"
        st.metric(
            "RSI (14)",
            f"{rsi_value:.1f}",
            rsi_status
        )
    
    with col5:
        st.metric(
            "Volatility",
            f"{metrics['volatility']:.1f}%",
            "Annualized"
        )

def main():
    # Sidebar configuration
    with st.sidebar:
        st.title("📈 Stock Analysis Dashboard")
        st.markdown("---")
        
        # Stock symbol input
        symbol = st.text_input(
            "Enter Stock Symbol",
            value="AAPL",
            key="symbol_input",
            help="Enter a valid stock ticker symbol (e.g., AAPL, MSFT, GOOGL)"
        ).upper()
        
        # Add to history
        if symbol and symbol not in st.session_state.symbols_history:
            st.session_state.symbols_history.append(symbol)
            if len(st.session_state.symbols_history) > 5:
                st.session_state.symbols_history.pop(0)
        
        # Time period selection
        period_options = {
            "1 Day": "1d",
            "5 Days": "5d",
            "1 Month": "1mo",
            "3 Months": "3mo",
            "6 Months": "6mo",
            "1 Year": "1y",
            "2 Years": "2y",
            "5 Years": "5y",
            "Max": "max"
        }
        
        selected_period = st.selectbox(
            "Select Time Period",
            options=list(period_options.keys()),
            index=5  # Default to 1 Year
        )
        period = period_options[selected_period]
        
        # Analysis button
        analyze_button = st.button("🔍 Analyze Stock", type="primary", use_container_width=True)
        
        st.markdown("---")
        
        # Quick access to popular stocks
        st.subheader("📌 Popular Stocks")
        popular_stocks = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "JPM"]
        
        cols = st.columns(4)
        for idx, stock in enumerate(popular_stocks):
            if cols[idx % 4].button(stock, key=f"quick_{stock}", use_container_width=True):
                st.session_state.symbol_input = stock
                st.rerun()
        
        # Recent searches
        if st.session_state.symbols_history:
            st.markdown("---")
            st.subheader("🕒 Recent Searches")
            for recent_symbol in reversed(st.session_state.symbols_history[-5:]):
                if st.button(f"{recent_symbol}", key=f"recent_{recent_symbol}", use_container_width=True):
                    st.session_state.symbol_input = recent_symbol
                    st.rerun()
        
        st.markdown("---")
        st.caption("💡 **Tips:**")
        st.caption("• Data updates every 5 minutes")
        st.caption("• Use ticker symbols (e.g., AAPL for Apple)")
        st.caption("• Charts are interactive - zoom and pan!")
        
        st.markdown("---")
        st.caption("**Data Source:** Yahoo Finance")
        st.caption("**Last Update:** " + datetime.now().strftime("%Y-%m-%d %H:%M"))
    
    # Main content area
    if symbol and analyze_button:
        # Show loading spinner
        with st.spinner(f"📊 Fetching data for {symbol}..."):
            data, info = fetch_stock_data(symbol, period)
        
        if data is not None and not data.empty:
            # Calculate indicators
            with st.spinner("🔧 Calculating indicators..."):
                data = calculate_indicators(data)
            
            # Extract company information
            company_name = info.get('longName', symbol) if info else symbol
            sector = info.get('sector', 'N/A') if info else 'N/A'
            industry = info.get('industry', 'N/A') if info else 'N/A'
            market_cap = info.get('marketCap', 0) if info else 0
            
            # Header with company info
            st.title(f"{company_name}")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.caption(f"**Symbol:** {symbol}")
            with col2:
                st.caption(f"**Sector:** {sector}")
            with col3:
                st.caption(f"**Industry:** {industry}")
            with col4:
                if market_cap > 0:
                    st.caption(f"**Market Cap:** ${market_cap/1e9:.1f}B")
                else:
                    st.caption("**Market Cap:** N/A")
            
            st.markdown("---")
            
            # Calculate and display metrics
            metrics = calculate_metrics(data)
            if metrics:
                display_metrics(metrics)
            
            st.markdown("---")
            
            # Create tabs for different views
            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "📈 Technical Chart", 
                "📊 Performance", 
                "📉 Returns Analysis",
                "📋 Historical Data",
                "ℹ️ Company Info"
            ])
            
            with tab1:
                st.plotly_chart(
                    create_candlestick_chart(data, symbol),
                    use_container_width=True,
                    config={'displayModeBar': True, 'displaylogo': False}
                )
            
            with tab2:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("📊 Performance Metrics")
                    
                    perf_metrics = {
                        "Total Return": f"{metrics['total_return']:.2f}%",
                        "Sharpe Ratio": f"{metrics['sharpe_ratio']:.2f}",
                        "Average Volume": f"{metrics['avg_volume']:,.0f}",
                        "Current Volume": f"{metrics['volume']:,.0f}",
                        "Volume Ratio": f"{metrics['volume']/metrics['avg_volume']:.2f}x" if metrics['avg_volume'] > 0 else "N/A"
                    }
                    
                    for key, value in perf_metrics.items():
                        st.write(f"**{key}:** {value}")
                
                with col2:
                    st.subheader("📈 Current Indicators")
                    
                    latest_indicators = {
                        "MA20": data['MA20'].iloc[-1] if 'MA20' in data and not data['MA20'].isna().iloc[-1] else None,
                        "MA50": data['MA50'].iloc[-1] if 'MA50' in data and not data['MA50'].isna().iloc[-1] else None,
                        "MA200": data['MA200'].iloc[-1] if 'MA200' in data and not data['MA200'].isna().iloc[-1] else None,
                        "MACD": data['MACD'].iloc[-1] if 'MACD' in data and not data['MACD'].isna().iloc[-1] else None,
                        "Signal": data['MACD_Signal'].iloc[-1] if 'MACD_Signal' in data and not data['MACD_Signal'].isna().iloc[-1] else None
                    }
                    
                    for key, value in latest_indicators.items():
                        if value is not None:
                            st.write(f"**{key}:** ${value:.2f}")
                
                # Returns distribution
                st.markdown("---")
                st.subheader("📊 Returns Distribution")
                
                if 'Daily_Return' in data:
                    fig_dist = px.histogram(
                        data['Daily_Return'].dropna(),
                        nbins=50,
                        title="Daily Returns Distribution",
                        labels={'value': 'Daily Return', 'count': 'Frequency'},
                        color_discrete_sequence=['#636EFA']
                    )
                    fig_dist.add_vline(x=0, line_dash="dash", line_color="red", opacity=0.7)
                    fig_dist.add_vline(x=data['Daily_Return'].mean(), line_dash="dash", 
                                      line_color="green", opacity=0.7,
                                      annotation_text="Mean")
                    st.plotly_chart(fig_dist, use_container_width=True)
            
            with tab3:
                st.subheader("📈 Cumulative Returns")
                
                if 'Cumulative_Return' in data:
                    fig_returns = go.Figure()
                    fig_returns.add_trace(
                        go.Scatter(
                            x=data.index,
                            y=data['Cumulative_Return'] * 100,
                            mode='lines',
                            name='Cumulative Return',
                            line=dict(color='#00CC96', width=2),
                            fill='tozeroy',
                            fillcolor='rgba(0,204,150,0.1)'
                        )
                    )
                    fig_returns.update_layout(
                        title="Cumulative Returns Over Time",
                        xaxis_title="Date",
                        yaxis_title="Cumulative Return (%)",
                        hovermode='x unified',
                        height=400,
                        showlegend=False
                    )
                    st.plotly_chart(fig_returns, use_container_width=True)
                
                # Volatility chart
                st.subheader("📊 Rolling Volatility (20-day)")
                
                if 'Volatility' in data:
                    fig_vol = go.Figure()
                    fig_vol.add_trace(
                        go.Scatter(
                            x=data.index,
                            y=data['Volatility'] * 100,
                            mode='lines',
                            name='Volatility',
                            line=dict(color='#FFA15A', width=2)
                        )
                    )
                    fig_vol.update_layout(
                        title="20-Day Rolling Volatility (Annualized)",
                        xaxis_title="Date",
                        yaxis_title="Volatility (%)",
                        hovermode='x unified',
                        height=400,
                        showlegend=False
                    )
                    st.plotly_chart(fig_vol, use_container_width=True)
            
            with tab4:
                st.subheader("📋 Historical Data")
                
                # Select columns to display
                display_cols = st.multiselect(
                    "Select columns to display",
                    options=['Open', 'High', 'Low', 'Close', 'Volume', 'Daily_Return', 'RSI', 'MACD'],
                    default=['Open', 'High', 'Low', 'Close', 'Volume', 'Daily_Return']
                )
                
                if display_cols:
                    # Prepare display data
                    display_data = data[display_cols].tail(50)
                    
                    # Format percentage columns
                    if 'Daily_Return' in display_cols:
                        display_data['Daily_Return'] = display_data['Daily_Return'].apply(
                            lambda x: f"{x*100:.2f}%" if pd.notna(x) else "N/A"
                        )
                    
                    # Display the data
                    st.dataframe(
                        display_data.round(2),
                        use_container_width=True,
                        height=400
                    )
                
                # Download button
                csv = data.to_csv()
                st.download_button(
                    label="📥 Download Full Dataset (CSV)",
                    data=csv,
                    file_name=f"{symbol}_stock_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with tab5:
                st.subheader("ℹ️ Company Information")
                
                if info:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Basic Information**")
                        basic_info = {
                            "Company Name": info.get('longName', 'N/A'),
                            "Exchange": info.get('exchange', 'N/A'),
                            "Currency": info.get('currency', 'N/A'),
                            "Country": info.get('country', 'N/A'),
                            "Website": info.get('website', 'N/A'),
                            "Employees": f"{info.get('fullTimeEmployees', 0):,}" if info.get('fullTimeEmployees') else 'N/A'
                        }
                        for key, value in basic_info.items():
                            st.write(f"• **{key}:** {value}")
                    
                    with col2:
                        st.write("**Financial Metrics**")
                        financial_info = {
                            "P/E Ratio": f"{info.get('trailingPE', 0):.2f}" if info.get('trailingPE') else 'N/A',
                            "Forward P/E": f"{info.get('forwardPE', 0):.2f}" if info.get('forwardPE') else 'N/A',
                            "PEG Ratio": f"{info.get('pegRatio', 0):.2f}" if info.get('pegRatio') else 'N/A',
                            "Dividend Yield": f"{info.get('dividendYield', 0)*100:.2f}%" if info.get('dividendYield') else 'N/A',
                            "Beta": f"{info.get('beta', 0):.2f}" if info.get('beta') else 'N/A',
                            "EPS": f"${info.get('trailingEps', 0):.2f}" if info.get('trailingEps') else 'N/A'
                        }
                        for key, value in financial_info.items():
                            st.write(f"• **{key}:** {value}")
                    
                    if info.get('longBusinessSummary'):
                        st.write("**Business Summary**")
                        st.write(info.get('longBusinessSummary'))
                else:
                    st.info("Company information not available for this symbol.")
        
        else:
            st.error(f"❌ Unable to fetch data for '{symbol}'. Please check the symbol and try again.")
            st.info("💡 **Tip:** Make sure you're using a valid stock ticker symbol (e.g., AAPL for Apple Inc.)")
    
    else:
        # Welcome screen
        st.title("📈 Welcome to Stock Analysis Dashboard")
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("**📊 Real-Time Data**\n\nGet up-to-date stock prices and market data")
        
        with col2:
            st.info("**📈 Technical Analysis**\n\nAdvanced indicators including RSI, MACD, and Bollinger Bands")
        
        with col3:
            st.info("**📉 Performance Metrics**\n\nComprehensive returns analysis and risk metrics")
        
        st.markdown("---")
        st.markdown("### 🚀 Getting Started")
        st.markdown("""
        1. Enter a stock symbol in the sidebar (e.g., AAPL, MSFT, GOOGL)
        2. Select your preferred time period for analysis
        3. Click **'Analyze Stock'** to generate comprehensive analysis
        4. Explore different tabs for various insights
        5. Download data for offline analysis
        """)
        
        st.markdown("---")
        st.markdown("### 📚 Available Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Technical Indicators:**
            - Moving Averages (20, 50, 200-day)
            - Relative Strength Index (RSI)
            - MACD with Signal line
            - Bollinger Bands
            - Volume Analysis
            """)
        
        with col2:
            st.markdown("""
            **Performance Metrics:**
            - Total & Cumulative Returns
            - Volatility Analysis
            - Sharpe Ratio
            - 52-Week High/Low
            - Real-time Price Updates
            """)

if __name__ == "__main__":
    main()
```

## **2. `requirements.txt` - Minimal Dependencies for Streamlit Cloud**

```txt
streamlit==1.28.2
yfinance==0.2.33
pandas==2.1.3
numpy==1.24.3
plotly==5.18.0
ta==0.11.0
```

## **3. `.streamlit/config.toml` - Streamlit Configuration**

```toml
[theme]
primaryColor = "#00CC96"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"

[server]
maxUploadSize = 10
maxMessageSize = 200
enableCORS = false
enableXsscrotection = true

[browser]
gatherUsageStats = false
serverAddress = "localhost"
serverPort = 8501
```

## **4. `README.md` - GitHub Repository Documentation**

```markdown
# 📈 Stock Analysis Dashboard

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive stock analysis dashboard built with Streamlit that provides real-time market data, technical indicators, and performance metrics.

## 🌟 Features

- **Real-time Stock Data**: Live market data from Yahoo Finance
- **Technical Analysis**: RSI, MACD, Moving Averages, Bollinger Bands
- **Interactive Charts**: Candlestick charts with Plotly
- **Performance Metrics**: Returns, volatility, Sharpe ratio
- **Company Information**: Detailed company profiles and financials
- **Data Export**: Download historical data as CSV

## 🚀 Live Demo

Access the live application here: [Stock Analysis Dashboard](https://your-app-name.streamlit.app)

## 📸 Screenshots

![Dashboard Overview](https://via.placeholder.com/800x400?text=Dashboard+Screenshot)

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Local Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/stock-analysis-dashboard.git
cd stock-analysis-dashboard
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.py
```

4. Open your browser and navigate to `http://localhost:8501`

## 📊 Usage

1. **Enter Stock Symbol**: Input any valid stock ticker (e.g., AAPL, MSFT, GOOGL)
2. **Select Time Period**: Choose from 1 day to maximum available data
3. **Analyze**: Click the "Analyze Stock" button
4. **Explore**: Navigate through different tabs for various analyses
5. **Export**: Download data for offline analysis

## 🔧 Configuration

The app can be configured through `.streamlit/config.toml`:
- Theme colors
- Server settings
- Upload limits

## 📈 Technical Indicators

| Indicator | Description |
|-----------|-------------|
| SMA | Simple Moving Average (20, 50, 200 days) |
| RSI | Relative Strength Index (14-period) |
| MACD | Moving Average Convergence Divergence |
| Bollinger Bands | Price volatility bands |
| Volume | Trading volume with 20-day MA |

## 🌐 Deployment

This app is deployed on Streamlit Cloud. To deploy your own instance:

1. Fork this repository
2. Sign up for [Streamlit Cloud](https://streamlit.io/cloud)
3. Connect your GitHub account
4. Deploy from your forked repository

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Data provided by [Yahoo Finance](https://finance.yahoo.com/)
- Built with [Streamlit](https://streamlit.io/)
- Charts powered by [Plotly](https://plotly.com/)
- Technical indicators from [TA-Lib](https://github.com/bukosabino/ta)

## ⚠️ Disclaimer

This tool is for educational and informational purposes only. It should not be considered as financial advice. Always do your own research and consult with a qualified financial advisor before making investment decisions.

## 📧 Contact

Your Name - [@yourusername](https://twitter.com/yourusername)

Project Link: [https://github.com/yourusername/stock-analysis-dashboard](https://github.com/yourusername/stock-analysis-dashboard)

## 🔮 Future Enhancements

- [ ] Portfolio tracking
- [ ] Multiple stock comparison
- [ ] News sentiment analysis
- [ ] Price predictions with ML
- [ ] Custom technical indicators
- [ ] Email alerts for price movements
- [ ] Dark mode theme
- [ ] Mobile responsiveness improvements

---

Made with ❤️ using Streamlit
```

## **5. `LICENSE` - MIT License**

```
MIT License

Copyright (c) 2024 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## **6. `.gitignore`**

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
.venv

# Streamlit
.streamlit/secrets.toml
*.log

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Data
*.csv
*.xlsx
data/
cache/
```

## **📝 Steps to Deploy on Streamlit Cloud:**

1. **Push to GitHub:**
```bash
git init
git add .
git commit -m "Initial commit - Stock Analysis Dashboard"
git branch -M main
git remote add origin https://github.com/yourusername/stock-analysis-dashboard.git
git push -u origin main
```

2. **Deploy on Streamlit Cloud:**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Click "New app"
   - Connect your GitHub account
   - Select repository: `yourusername/stock-analysis-dashboard`
   - Branch: `main`
   - Main file path: `app.py`
   - Click "Deploy"

3. **Optional - Custom Domain:**
   - In Streamlit Cloud settings, you can configure a custom subdomain
   - Your app will be available at: `https://your-app-name.streamlit.app`

## **🎯 Key Optimizations for Streamlit Cloud:**

1. **Efficient Caching**: Uses `@st.cache_data` with TTL for API calls
2. **Minimal Dependencies**: Only essential packages included
3. **Memory Management**: Efficient data handling for cloud constraints
4. **Responsive Design**: Works well on different screen sizes
5. **Error Handling**: Graceful error messages for better UX
6. **Session State**: Maintains user context across interactions

The app is now fully optimized for GitHub and Streamlit Cloud deployment with clean code, proper documentation, and efficient performance!
