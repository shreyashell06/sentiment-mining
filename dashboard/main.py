"""Streamlit dashboard for feedback analysis."""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.database.postgres_connector import PostgreSQLConnector
from src.utils.config_loader import get_config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="E-Consultation Feedback Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'db_connector' not in st.session_state:
    try:
        config = get_config()
        st.session_state.db_connector = PostgreSQLConnector(config)
    except Exception as e:
        st.error(f"Database connection error: {e}")
        st.stop()

# Initialize NLP pipeline in session state (cache it)
if 'nlp_pipeline' not in st.session_state:
    try:
        with st.spinner("Loading AI models (this may take a minute on first load)..."):
            from src.nlp.pipeline import NLPPipeline
            st.session_state.nlp_pipeline = NLPPipeline()
            st.success("✅ Models loaded successfully!")
    except Exception as e:
        st.error(f"❌ Failed to load AI models: {e}")
        st.error("Please check the console for detailed error messages.")
        logger.exception("Failed to initialize NLP pipeline")
        st.session_state.nlp_pipeline = None


@st.cache_data(ttl=60)
def load_feedback_data(limit: int = 1000):
    """Load feedback analysis data from database."""
    try:
        connector = st.session_state.db_connector
        
        # SQLite compatible query - try to execute, return empty if table doesn't exist
        query = f"""
            SELECT 
                feedback_id,
                raw_text,
                overall_sentiment,
                sentiment_score,
                urgency_level,
                urgency_score,
                aspect_sentiments,
                created_at,
                source,
                category
            FROM feedback_analysis
            ORDER BY created_at DESC
            LIMIT {limit}
        """
        try:
            results = connector.execute_query(query)
        except Exception as table_error:
            # Table might not exist yet
            logger.info(f"Table might not exist: {table_error}")
            return pd.DataFrame()
        
        if not results:
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame(results)
        
        # Ensure proper column types
        if 'created_at' in df.columns:
            df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')
        if 'sentiment_score' in df.columns:
            df['sentiment_score'] = pd.to_numeric(df['sentiment_score'], errors='coerce')
        if 'urgency_score' in df.columns:
            df['urgency_score'] = pd.to_numeric(df['urgency_score'], errors='coerce')
        
        return df
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        import traceback
        logger.exception("Full traceback:")
        return pd.DataFrame()


@st.cache_data(ttl=60)
def load_aspect_data():
    """Load aspect sentiment data."""
    try:
        connector = st.session_state.db_connector
        
        query = """
            SELECT 
                aspect,
                sentiment,
                confidence,
                COUNT(*) as count
            FROM aspect_sentiment
            GROUP BY aspect, sentiment
        """
        try:
            results = connector.execute_query(query)
        except Exception as table_error:
            logger.info(f"Table might not exist: {table_error}")
            return pd.DataFrame()
        
        if not results:
            return pd.DataFrame()
        
        return pd.DataFrame(results)
    except Exception as e:
        logger.error(f"Error loading aspect data: {e}")
        import traceback
        logger.exception("Full traceback:")
        return pd.DataFrame()


@st.cache_data(ttl=60)
def load_urgency_stats():
    """Load urgency statistics."""
    try:
        connector = st.session_state.db_connector
        
        query = """
            SELECT 
                urgency_level,
                COUNT(*) as count,
                AVG(urgency_score) as avg_score
            FROM urgency_classification
            GROUP BY urgency_level
        """
        try:
            results = connector.execute_query(query)
        except Exception as table_error:
            logger.info(f"Table might not exist: {table_error}")
            return pd.DataFrame()
        
        if not results:
            return pd.DataFrame()
        
        df = pd.DataFrame(results)
        
        # Ensure numeric types
        if 'avg_score' in df.columns:
            df['avg_score'] = pd.to_numeric(df['avg_score'], errors='coerce')
        if 'count' in df.columns:
            df['count'] = pd.to_numeric(df['count'], errors='coerce')
        
        return df
    except Exception as e:
        logger.error(f"Error loading urgency stats: {e}")
        import traceback
        logger.exception("Full traceback:")
        return pd.DataFrame()


def analyze_text_input(text: str):
    """Analyze a single text input through the NLP pipeline."""
    try:
        if 'nlp_pipeline' not in st.session_state or st.session_state.nlp_pipeline is None:
            st.error("❌ NLP pipeline not initialized. Please refresh the page.")
            return None
        
        pipeline = st.session_state.nlp_pipeline
        result = pipeline.process_feedback(text, metadata={"source": "dashboard_input", "category": "manual"})
        return result
    except Exception as e:
        error_msg = str(e)
        logger.exception(f"Error analyzing text: {error_msg}")
        st.error(f"❌ Analysis failed: {error_msg}")
        return None


def main():
    """Main dashboard function."""
    st.title("📊 E-Consultation Feedback Analysis Dashboard")
    
    # Tabs for different views
    tab1, tab2 = st.tabs(["🔍 Analyze Text", "📈 View Analytics"])
    
    # Tab 1: Interactive Text Analysis
    with tab1:
        st.header("Real-Time Sentiment & Urgency Analysis")
        st.markdown("Enter a comment or statement below to get instant sentiment analysis and urgency detection.")
        
        # Text input area
        user_input = st.text_area(
            "Enter your feedback or comment:",
            height=150,
            placeholder="Example: The service was excellent but the response time was too slow. This needs urgent attention!"
        )
        
        if st.button("Analyze", type="primary", use_container_width=True):
            if user_input.strip():
                # Check if pipeline is ready
                if 'nlp_pipeline' not in st.session_state or st.session_state.nlp_pipeline is None:
                    st.error("❌ AI models are not loaded. Please refresh the page and wait for models to initialize.")
                else:
                    with st.spinner("Analyzing sentiment and urgency..."):
                        result = analyze_text_input(user_input.strip())
                        
                        if result:
                            # Display results in columns
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                sentiment = result['sentiment']['sentiment']
                                score = result['sentiment']['score']
                                
                                # Color based on sentiment
                                if sentiment == "positive":
                                    color = "🟢"
                                    delta_color = "normal"
                                elif sentiment == "negative":
                                    color = "🔴"
                                    delta_color = "inverse"
                                else:
                                    color = "🟡"
                                    delta_color = "off"
                                
                                st.metric(
                                    f"{color} Sentiment",
                                    sentiment.upper(),
                                    delta=f"Confidence: {score:.2%}",
                                    delta_color=delta_color
                                )
                                
                                # Sentiment probabilities
                                with st.expander("View Sentiment Probabilities"):
                                    probs = result['sentiment']['probabilities']
                                    st.progress(probs['positive'], text=f"Positive: {probs['positive']:.2%}")
                                    st.progress(probs['negative'], text=f"Negative: {probs['negative']:.2%}")
                                    st.progress(probs['neutral'], text=f"Neutral: {probs['neutral']:.2%}")
                            
                            with col2:
                                urgency = result['urgency']['urgency_level']
                                urgency_score = result['urgency'].get('score', result['urgency'].get('urgency_score', 0))
                                
                                # Urgency indicators
                                urgency_icons = {
                                    "critical": "🔴",
                                    "high": "🟠",
                                    "medium": "🟡",
                                    "low": "🟢"
                                }
                                
                                st.metric(
                                    f"{urgency_icons.get(urgency, '⚪')} Urgency",
                                    urgency.upper(),
                                    delta=f"Score: {urgency_score:.2%}",
                                    delta_color="inverse" if urgency in ["critical", "high"] else "normal"
                                )
                                
                                # Urgency keywords found
                                if result['urgency']['keywords']:
                                    with st.expander("Urgency Keywords Detected"):
                                        for keyword in result['urgency']['keywords']:
                                            st.write(f"• {keyword}")
                            
                            with col3:
                                # Overall confidence
                                urgency_score_val = result['urgency'].get('score', result['urgency'].get('urgency_score', 0))
                                overall_confidence = (result['sentiment']['score'] + urgency_score_val) / 2
                                st.metric(
                                    "📊 Overall Confidence",
                                    f"{overall_confidence:.2%}",
                                    delta="Analysis Complete"
                                )
                            
                            # Aspect-Based Sentiment Analysis
                            st.divider()
                            st.subheader("📋 Aspect-Based Sentiment Analysis")
                            
                            aspect_results = result['absa']['aspects']
                            
                            # Create columns for aspects
                            aspect_cols = st.columns(3)
                            col_idx = 0
                            
                            for aspect, aspect_data in aspect_results.items():
                                with aspect_cols[col_idx % 3]:
                                    aspect_sentiment = aspect_data['sentiment']
                                    aspect_score = aspect_data['score']
                                    
                                    # Format aspect name
                                    aspect_name = aspect.replace('_', ' ').title()
                                    
                                    # Color coding
                                    if aspect_sentiment == "positive":
                                        icon = "✅"
                                    elif aspect_sentiment == "negative":
                                        icon = "❌"
                                    else:
                                        icon = "➖"
                                    
                                    st.markdown(f"**{icon} {aspect_name}**")
                                    st.markdown(f"*{aspect_sentiment.upper()}* ({aspect_score:.2%})")
                                    
                                    # Progress bar
                                    if aspect_sentiment == "positive":
                                        st.progress(aspect_score, text=f"{aspect_score:.1%}")
                                    elif aspect_sentiment == "negative":
                                        st.progress(aspect_score, text=f"{aspect_score:.1%}")
                                    else:
                                        st.progress(0.5, text="Neutral")
                                    
                                    # Show extracted text if available
                                    if aspect_data.get('extracted_text'):
                                        with st.expander("View extracted text"):
                                            st.caption(aspect_data['extracted_text'][:200])
                                
                                col_idx += 1
                            
                            # Raw text display
                            st.divider()
                            with st.expander("📝 View Original Text"):
                                st.text_area("Input Text", user_input, height=100, disabled=True)
                            
                            # JSON output (for developers)
                            with st.expander("🔧 View Raw Analysis (JSON)"):
                                st.json(result)
                        else:
                            st.error("Failed to analyze text. Please try again.")
            else:
                st.warning("Please enter some text to analyze.")
    
    # Tab 2: Analytics Dashboard (existing functionality)
    with tab2:
        st.header("📈 Historical Analytics")
        
        # Sidebar filters
        st.sidebar.header("Filters")
        
        # Date range filter
        date_range = st.sidebar.date_input(
            "Date Range",
            value=(datetime.now() - timedelta(days=30), datetime.now()),
            max_value=datetime.now()
        )
        
        # Sentiment filter
        sentiment_filter = st.sidebar.multiselect(
            "Sentiment",
            options=["positive", "negative", "neutral"],
            default=["positive", "negative", "neutral"]
        )
        
        # Urgency filter
        urgency_filter = st.sidebar.multiselect(
            "Urgency Level",
            options=["low", "medium", "high", "critical"],
            default=["low", "medium", "high", "critical"]
        )
        
        # Load data
        df = load_feedback_data(limit=5000)
    
        if df.empty:
            st.warning("📊 No data available in the database yet.")
            st.info("""
            **To populate the analytics dashboard:**
            1. Use the **"Analyze Text"** tab to analyze individual comments
            2. Or run the data processing script:
               ```bash
               python quick_process.py 200
               ```
            3. Or process your dataset:
               ```bash
               python process_twitter_dataset_simple.py 300
               ```
            """)
            
            # Add button to initialize database if needed
            if st.button("🔧 Initialize Database Tables"):
                try:
                    from src.database.init_db import init_database
                    with st.spinner("Initializing database..."):
                        init_database()
                    st.success("✅ Database initialized! You can now analyze text or process data.")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to initialize database: {e}")
        else:
            # Convert created_at to datetime
            if 'created_at' in df.columns:
                df['created_at'] = pd.to_datetime(df['created_at'])
            
            # Apply filters
            if len(date_range) == 2:
                # Convert date objects to datetime for comparison
                start_date = pd.to_datetime(date_range[0])
                end_date = pd.to_datetime(date_range[1])
                df = df[df['created_at'].between(start_date, end_date)]
            
            if sentiment_filter:
                df = df[df['overall_sentiment'].isin(sentiment_filter)]
            
            total_count = len(df)
            
            # Key Metrics
            st.header("Key Metrics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Feedback", total_count)
            
            with col2:
                positive_count = len(df[df['overall_sentiment'] == 'positive']) if not df.empty else 0
                positive_pct = (positive_count/total_count*100) if total_count > 0 else 0
                st.metric("Positive", positive_count, delta=f"{positive_pct:.1f}%")
            
            with col3:
                negative_count = len(df[df['overall_sentiment'] == 'negative']) if not df.empty else 0
                negative_pct = (negative_count/total_count*100) if total_count > 0 else 0
                st.metric("Negative", negative_count, delta=f"{negative_pct:.1f}%")
            
            with col4:
                if not df.empty and 'sentiment_score' in df.columns:
                    avg_sentiment = df['sentiment_score'].mean()
                else:
                    avg_sentiment = 0
                st.metric("Avg Sentiment Score", f"{avg_sentiment:.2f}")
            
            # Charts Row 1
            st.header("Sentiment Analysis")
            col1, col2 = st.columns(2)
            
            with col1:
                # Sentiment distribution
                if not df.empty and 'overall_sentiment' in df.columns:
                    sentiment_counts = df['overall_sentiment'].value_counts()
                    if len(sentiment_counts) > 0:
                        fig = px.pie(
                            values=sentiment_counts.values,
                            names=sentiment_counts.index,
                            title="Sentiment Distribution",
                            color_discrete_map={
                                "positive": "#2ecc71",
                                "negative": "#e74c3c",
                                "neutral": "#95a5a6"
                            }
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No sentiment data to display")
                else:
                    st.info("No sentiment data available")
            
            with col2:
                # Sentiment over time
                if not df.empty and 'created_at' in df.columns and 'overall_sentiment' in df.columns:
                    try:
                        df_time = df.groupby([df['created_at'].dt.date, 'overall_sentiment']).size().reset_index(name='count')
                        df_time.columns = ['date', 'sentiment', 'count']
                        if not df_time.empty:
                            fig = px.line(
                                df_time,
                                x='date',
                                y='count',
                                color='sentiment',
                                title="Sentiment Trend Over Time",
                                color_discrete_map={
                                    "positive": "#2ecc71",
                                    "negative": "#e74c3c",
                                    "neutral": "#95a5a6"
                                }
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("No time series data to display")
                    except Exception as e:
                        st.warning(f"Could not generate time series chart: {e}")
                else:
                    st.info("No time series data available")
            
            # Urgency Analysis
            st.header("Urgency Analysis")
            urgency_stats = load_urgency_stats()
            
            if not urgency_stats.empty:
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = px.bar(
                        urgency_stats,
                        x='urgency_level',
                        y='count',
                        title="Urgency Level Distribution",
                        color='urgency_level',
                        color_discrete_sequence=px.colors.sequential.Reds_r
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    fig = px.bar(
                        urgency_stats,
                        x='urgency_level',
                        y='avg_score',
                        title="Average Urgency Score by Level",
                        color='urgency_level',
                        color_discrete_sequence=px.colors.sequential.Reds_r
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Aspect-Based Sentiment Analysis
            st.header("Aspect-Based Sentiment Analysis")
            aspect_data = load_aspect_data()
            
            if not aspect_data.empty:
                # Pivot table for aspect sentiment
                aspect_pivot = aspect_data.pivot_table(
                    index='aspect',
                    columns='sentiment',
                    values='count',
                    fill_value=0
                )
                
                fig = go.Figure()
                for sentiment in aspect_pivot.columns:
                    fig.add_trace(go.Bar(
                        name=sentiment,
                        x=aspect_pivot.index,
                        y=aspect_pivot[sentiment],
                        marker_color={
                            "positive": "#2ecc71",
                            "negative": "#e74c3c",
                            "neutral": "#95a5a6"
                        }.get(sentiment, "#3498db")
                    ))
                
                fig.update_layout(
                    title="Sentiment by Aspect",
                    xaxis_title="Aspect",
                    yaxis_title="Count",
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Recent Feedback Table
            st.header("Recent Feedback")
            if not df.empty:
                # Select available columns
                available_cols = ['feedback_id', 'raw_text', 'overall_sentiment', 'urgency_level', 'created_at']
                display_cols = [col for col in available_cols if col in df.columns]
                if display_cols:
                    display_df = df[display_cols].head(100)
                    st.dataframe(display_df, use_container_width=True, height=400)
                else:
                    st.warning("No columns available to display")
            else:
                st.warning("No data to display after filtering")
            
            # Export option
            if not df.empty:
                if st.button("Export Data"):
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=f"feedback_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
            else:
                st.info("No data available to export")


if __name__ == "__main__":
    main()

