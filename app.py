
import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import datetime

from utils.preprocessing import clean_text
from utils.prediction import (
    load_model,
    predict_sentiment
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Movie Sentiment AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# 2. LOAD PROFESSIONAL CSS
# ==========================================

css_path = BASE_DIR / "assets" / "style.css"

with open(css_path, encoding="utf-8") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# ==========================================
# 4. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "review_text" not in st.session_state:
    st.session_state.review_text = ""

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# ==========================================
# 5. HEADER
# ==========================================

st.markdown(
    """
    <div class="main-title">
        🎬 Movie Sentiment AI
    </div>
    <div class="subtitle">
        Intelligent Movie Review Analysis
        Powered by Deep Learning
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🎬 Movie Sentiment AI")

    st.markdown("### About Project")

    st.write(
        "This application analyzes movie reviews "
        "using a trained SimpleRNN deep learning model."
    )

    st.markdown("### Technologies")

    st.write("Python")
    st.write("TensorFlow / Keras")
    st.write("SimpleRNN")
    st.write("Streamlit")
    st.write("Pandas")

    st.divider()

    st.info(
        "Predictions are generated using "
        "your existing trained model."
    )

# ==========================================
# 7. PROJECT INFORMATION
# ==========================================

st.subheader("📌 Model Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Deep Learning Model",
        value="SimpleRNN"
    )

with col2:
    st.metric(
        label="Framework",
        value="TensorFlow"
    )

with col3:
    st.metric(
        label="Classification",
        value="Binary"
    )

st.divider()

# ==========================================
# 8. DASHBOARD ANALYTICS
# ==========================================

st.subheader("📊 Sentiment Dashboard")

history = st.session_state.history

total_reviews = len(history)

positive_reviews = sum(
    item["Sentiment"] == "Positive"
    for item in history
)

negative_reviews = sum(
    item["Sentiment"] == "Negative"
    for item in history
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Reviews",
        total_reviews
    )

with col2:
    st.metric(
        "😊 Positive Reviews",
        positive_reviews
    )

with col3:
    st.metric(
        "😞 Negative Reviews",
        negative_reviews
    )

# ==========================================
# 9. PREDICTION HISTORY
# ==========================================

st.divider()

st.subheader("📋 Recent Prediction History")

if history:

    history_df = pd.DataFrame(history)

    # Show latest predictions first
    st.dataframe(
        history_df.iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            label="📥 Download History",
            data=history_df.to_csv(index=False),
            file_name="movie_sentiment_history.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:
        if st.button(
            "🗑️ Clear History",
            use_container_width=True
        ):
            st.session_state.history = []
            st.session_state.last_prediction = None
            st.rerun()

else:
    st.info(
        "No predictions yet. Analyze a review "
        "to see your history here."
    )

# ==========================================
# 10. MOVIE REVIEW INPUT
# ==========================================

st.divider()

st.subheader("📝 Enter Your Movie Review")

st.text_area(
    label="Write your movie review",
    placeholder=(
        "Example: This movie was amazing. "
        "The acting and story were excellent..."
    ),
    height=170,
    key="review_text"
)

# ==========================================
# 11. ACTION BUTTONS
# ==========================================

col1, col2 = st.columns([3, 1])

with col1:
    analyze_button = st.button(
        "🚀 Analyze Sentiment",
        type="primary",
        use_container_width=True
    )

with col2:
    clear_button = st.button(
        "Clear Review",
        use_container_width=True
    )

if clear_button:
    st.session_state.review_text = ""
    st.session_state.last_prediction = None
    st.rerun()

# ==========================================
# 12. SENTIMENT PREDICTION
# ==========================================

if analyze_button:

    review = st.session_state.review_text

    if not review.strip():
        st.warning(
            "Please enter a movie review first."
        )

    else:

        cleaned_review = clean_text(review)

        try:

            with st.spinner(
                "Analyzing movie sentiment..."
            ):

                sentiment, confidence = predict_sentiment(
                    model,
                    cleaned_review
                )

            # Save prediction
            result = {
                "Time": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Review": review,
                "Sentiment": sentiment,
                "Confidence (%)": round(
                    confidence, 2
                )
            }

            # Add to history
            st.session_state.history.append(result)

            # Save last result
            st.session_state.last_prediction = result

            # Refresh dashboard metrics
            st.rerun()

        except Exception as e:
            st.error(
                f"Prediction failed: {e}"
            )

# ==========================================
# 13. DISPLAY PREDICTION RESULT
# ==========================================

if st.session_state.last_prediction:

    result = st.session_state.last_prediction

    sentiment = result["Sentiment"]
    confidence = result["Confidence (%)"]

    st.divider()

    st.subheader("🎯 Prediction Result")

    if sentiment == "Positive":

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-title"
                     style="color:#4ade80;">
                    😊 Positive Review
                </div>
                <p class="confidence-text">
                    Confidence: {confidence:.2f}%
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.success(
            "This review expresses positive sentiment!"
        )

    else:

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-title"
                     style="color:#fb7185;">
                    😞 Negative Review
                </div>
                <p class="confidence-text">
                    Confidence: {confidence:.2f}%
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.error(
            "This review expresses negative sentiment!"
        )

    st.progress(
        min(max(confidence / 100, 0.0), 1.0)
    )

    st.caption(
        "Confidence is based on the model output "
        "and is not a guarantee of correctness."
    )

# ==========================================
# 14. SENTIMENT DISTRIBUTION
# ==========================================

if total_reviews > 0:

    st.divider()

    st.subheader("📈 Sentiment Distribution")

    chart_df = pd.DataFrame({
        "Sentiment": [
            "Positive",
            "Negative"
        ],
        "Reviews": [
            positive_reviews,
            negative_reviews
        ]
    })

    st.bar_chart(
        chart_df.set_index("Sentiment")
    )

# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div class="footer">
        🎬 Movie Review Sentiment Analysis
        <br>
        Built with Python, TensorFlow,
        SimpleRNN & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
