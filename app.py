
import html
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.language import detect_language


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ReviewSense",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #090a0c;
        --surface: #141619;
        --surface-raised: #1a1d21;
        --border: rgba(255,255,255,0.09);
        --text: #f5f5f7;
        --muted: #92979f;
        --accent: #a5b4fc;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 50% -25%, rgba(105,116,160,.13), transparent 55%),
            var(--bg);
        color: var(--text);
    }

    .block-container {
        max-width: 1050px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    #MainMenu, footer, header {
        visibility: hidden;
    }

    /* Main navigation / brand */

    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 5px 0 28px 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 45px;
    }

    .brand {
        color: #f5f5f7;
        font-size: 17px;
        font-weight: 700;
        letter-spacing: -.5px;
    }

    .brand-symbol {
        color: #a5b4fc;
        margin-right: 8px;
        font-size: 20px;
    }

    .top-label {
        color: #9da3ad;
        font-size: 11px;
        letter-spacing: 1.3px;
        font-weight: 600;
    }

    /* Hero */

    .hero {
        text-align: center;
        margin: 0 auto 38px auto;
        max-width: 700px;
    }

    .eyebrow {
        color: #a5b4fc;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 17px;
    }

    .hero h1 {
        color: #f5f5f7;
        font-size: clamp(34px, 5vw, 52px);
        font-weight: 700;
        letter-spacing: -2.4px;
        line-height: 1.12;
        margin: 0 0 17px 0;
    }

    .hero p {
        color: #969ca6;
        font-size: 15px;
        line-height: 1.8;
        margin: 0 auto;
        max-width: 570px;
    }

    /* Glass surfaces */

    .glass-card {
        background: rgba(23, 25, 29, .78);
        border: 1px solid rgba(255,255,255,.10);
        border-radius: 19px;
        padding: 25px;
        box-shadow:
            0 18px 50px rgba(0,0,0,.22),
            inset 0 1px 0 rgba(255,255,255,.035);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }

    .card-heading {
        color: #f5f5f7;
        font-size: 17px;
        font-weight: 650;
        letter-spacing: -.4px;
        margin-bottom: 6px;
    }

    .card-subtitle {
        color: #9298a2;
        font-size: 12px;
        line-height: 1.6;
        margin-bottom: 20px;
    }

    .section-heading {
        color: #f5f5f7;
        font-size: 21px;
        font-weight: 650;
        letter-spacing: -.7px;
        margin: 12px 0 5px 0;
    }

    .section-description {
        color: #9298a2;
        font-size: 12px;
        margin-bottom: 18px;
    }

    /* Streamlit input */

    .stTextArea label {
        color: #d6d8dd !important;
        font-weight: 600 !important;
        font-size: 13px !important;
    }

    .stTextArea textarea {
        background: #0e1013 !important;
        color: #f5f5f7 !important;
        border: 1px solid rgba(255,255,255,.13) !important;
        border-radius: 12px !important;
        min-height: 180px !important;
        font-size: 14px !important;
        line-height: 1.7 !important;
        padding: 15px !important;
        transition: border .2s ease, box-shadow .2s ease;
    }

    .stTextArea textarea:focus {
        border-color: #818cf8 !important;
        box-shadow: 0 0 0 3px rgba(129,140,248,.12) !important;
    }

    .stTextArea textarea::placeholder {
        color: #656b75 !important;
    }

    /* Buttons */

    .stButton button,
    .stFormSubmitButton button {
        border-radius: 11px !important;
        min-height: 45px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        transition: all .2s ease !important;
    }

    .stFormSubmitButton button[kind="primary"] {
        background: #dfe3ff !important;
        color: #11131b !important;
        border: 1px solid #dfe3ff !important;
    }

    .stFormSubmitButton button[kind="primary"]:hover {
        background: #c7ceff !important;
        border-color: #c7ceff !important;
        transform: translateY(-1px);
    }

    .stButton button[kind="secondary"] {
        background: rgba(255,255,255,.055) !important;
        color: #f5f5f7 !important;
        border: 1px solid rgba(255,255,255,.13) !important;
    }

    .stButton button[kind="secondary"]:hover {
        background: rgba(255,255,255,.10) !important;
        border-color: rgba(255,255,255,.24) !important;
    }

    /* Result */

    .result-card {
        background: linear-gradient(
            145deg,
            rgba(31,34,41,.96),
            rgba(18,20,24,.96)
        );
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 20px;
        padding: 29px;
        box-shadow: 0 20px 55px rgba(0,0,0,.25);
        animation: appear .45s ease both;
    }

    .result-label {
        color: #9298a2;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }

    .result-value {
        font-size: 38px;
        font-weight: 750;
        letter-spacing: -1.5px;
        margin: 12px 0 8px 0;
    }

    .positive { color: #71d5a5; }
    .negative { color: #ff8585; }
    .neutral { color: #e9c779; }

    .result-description {
        color: #a0a5ae;
        font-size: 13px;
        line-height: 1.7;
    }

    .result-meta {
        display: flex;
        justify-content: space-between;
        border-top: 1px solid var(--border);
        margin-top: 22px;
        padding-top: 17px;
        gap: 15px;
    }

    .meta-value {
        color: #f5f5f7;
        font-size: 14px;
        font-weight: 600;
        margin-top: 6px;
    }

    .confidence-value {
        color: #f5f5f7;
        font-size: 32px;
        font-weight: 700;
        letter-spacing: -1px;
        margin-top: 12px;
    }

    /* Processing */

    .processing {
        background: rgba(24,27,33,.88);
        border: 1px solid rgba(165,180,252,.18);
        border-radius: 14px;
        padding: 17px 19px;
        color: #e5e7eb;
        animation: softPulse 1.5s ease-in-out infinite;
    }

    .processing-small {
        color: #999fab;
        font-size: 12px;
        margin-top: 5px;
    }

    .processing-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #a5b4fc;
        margin-right: 10px;
        animation: blink 1s infinite;
    }

    /* History */

    .history-item {
        background: rgba(23,25,29,.78);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 14px 16px;
        margin: 9px 0;
    }

    .history-sentiment {
        color: #e5e7eb;
        font-size: 13px;
        font-weight: 650;
    }

    .history-review {
        color: #9298a2;
        font-size: 12px;
        line-height: 1.6;
        margin-top: 7px;
    }

    .footer {
        text-align: center;
        color: #686e78;
        font-size: 11px;
        padding: 30px 0 8px 0;
        border-top: 1px solid var(--border);
        margin-top: 45px;
    }

    /* Streamlit chart and metric styling */

    [data-testid="stMetric"] {
        background: rgba(23,25,29,.75);
        border: 1px solid var(--border);
        padding: 15px;
        border-radius: 13px;
    }

    [data-testid="stMetricLabel"] {
        color: #999fab !important;
    }

    [data-testid="stMetricValue"] {
        color: #f5f5f7 !important;
    }

    [data-testid="stProgressBar"] > div {
        background: #30343d;
        border-radius: 20px;
    }

    [data-testid="stProgressBar"] > div > div {
        background: #a5b4fc;
        border-radius: 20px;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    @keyframes appear {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes softPulse {
        0%, 100% { border-color: rgba(165,180,252,.12); }
        50% { border-color: rgba(165,180,252,.34); }
    }

    @keyframes blink {
        0%, 100% { opacity: 1; }
        50% { opacity: .25; }
    }

    @media (max-width: 700px) {
        .block-container {
            padding: 1.2rem 1rem 2rem 1rem;
        }

        .topbar {
            margin-bottom: 32px;
        }

        .hero h1 {
            letter-spacing: -1.5px;
        }

        .glass-card {
            padding: 19px;
        }

        .result-card {
            padding: 22px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# MODEL
# =========================================================

@st.cache_resource
def load_model(language):
    filenames = {
        "English": "english_sentiment_pipeline.pkl",
        "Hindi": "hindi_sentiment_pipeline.pkl",
    }

    model_path = MODEL_DIR / filenames[language]

    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")

    return joblib.load(model_path)


# =========================================================
# SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "result" not in st.session_state:
    st.session_state.result = None

if "review_input" not in st.session_state:
    st.session_state.review_input = ""


# =========================================================
# SMALL HELPERS
# =========================================================

def scroll_to(element_id):
    components.html(
        f"""
        <script>
        const target = window.parent.document.getElementById("{element_id}");
        if (target) {{
            target.scrollIntoView({{
                behavior: "smooth",
                block: "start"
            }});
        }}
        </script>
        """,
        height=0,
    )


def analyze_review(review):
    language = detect_language(review)

    if language == "Unknown":
        return None, (
            "Please enter a review written in English or Hindi "
            "using Devanagari script. Hinglish and other languages "
            "are not supported."
        )

    model = load_model(language)

    prediction = model.predict([review])[0]
    probabilities = model.predict_proba([review])[0]
    classes = model.named_steps["classifier"].classes_

    probability_data = {
        str(label): float(probability) * 100
        for label, probability in zip(classes, probabilities)
    }

    return {
        "review": review,
        "language": language,
        "prediction": prediction,
        "confidence": probability_data[prediction],
        "probabilities": probability_data,
    }, None


# =========================================================
# TOP BAR
# =========================================================

st.markdown(
    """
    <div class="topbar">
        <div class="brand">
            <span class="brand-symbol">◈</span>ReviewSense
        </div>
        <div class="top-label">SENTIMENT INTELLIGENCE</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HERO
# =========================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">PRODUCT REVIEW ANALYSIS</div>
        <h1>Every review has<br>something to say.</h1>
        <p>
            Understand customer opinions with intelligent
            sentiment analysis. Simple, clear insights from
            reviews written in English and Hindi.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# INPUT SECTION
# =========================================================

st.markdown('<div id="review-input"></div>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="glass-card">
        <div class="card-heading">Analyze a review</div>
        <div class="card-subtitle">
            Paste a product review to discover its sentiment.
            Language detection happens automatically.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("review_form"):
    review = st.text_area(
        "Product review",
        value=st.session_state.review_input,
        placeholder=(
            "Write or paste your review here...\n\n"
            "Example: The product quality is excellent!\n"
            "उदाहरण: यह प्रोडक्ट बहुत अच्छा है।"
        ),
        height=165,
        max_chars=5000,
    )

    submitted = st.form_submit_button(
        "Analyze review  →",
        type="primary",
        use_container_width=True,
    )


# =========================================================
# ANALYSIS
# =========================================================

if submitted:

    st.session_state.result = None
    st.session_state.review_input = review

    if not review.strip():
        st.warning("Please enter a review first.")

    else:
        detected_language = detect_language(review)

        if detected_language == "Unknown":
            st.error(
                "Unsupported language. Please use English or Hindi "
                "(Devanagari script)."
            )

        else:
            try:
                st.markdown("#### Processing")

                status = st.empty()
                progress = st.progress(0)

                status.markdown(
                    """
                    <div class="processing">
                        <span class="processing-dot"></span>
                        <b>Preparing your review</b>
                        <div class="processing-small">
                            Getting the text ready for analysis.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                progress.progress(20)

                status.markdown(
                    f"""
                    <div class="processing">
                        <span class="processing-dot"></span>
                        <b>Language detected: {html.escape(detected_language)}</b>
                        <div class="processing-small">
                            Loading the appropriate sentiment model.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                progress.progress(45)

                model = load_model(detected_language)

                status.markdown(
                    """
                    <div class="processing">
                        <span class="processing-dot"></span>
                        <b>Analyzing sentiment</b>
                        <div class="processing-small">
                            Extracting text features and generating predictions.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                progress.progress(75)

                prediction = model.predict([review])[0]
                probabilities = model.predict_proba([review])[0]
                classes = model.named_steps["classifier"].classes_

                probability_data = {
                    str(label): float(probability) * 100
                    for label, probability in zip(classes, probabilities)
                }

                result = {
                    "review": review,
                    "language": detected_language,
                    "prediction": prediction,
                    "confidence": probability_data[prediction],
                    "probabilities": probability_data,
                }

                progress.progress(100)
                status.empty()
                progress.empty()

                st.session_state.result = result

                st.session_state.history.insert(0, result.copy())
                st.session_state.history = st.session_state.history[:10]

                st.rerun()

            except Exception as error:
                st.error(f"Unable to analyze this review: {error}")


# =========================================================
# RESULT SECTION
# =========================================================

result = st.session_state.result

if result:

    st.markdown('<div id="analysis-results"></div>', unsafe_allow_html=True)
    scroll_to("analysis-results")

    st.markdown(
        """
        <div class="section-heading">Analysis result</div>
        <div class="section-description">
            Your review has been successfully analyzed.
        </div>
        """,
        unsafe_allow_html=True,
    )

    sentiment = result["prediction"]
    sentiment_class = sentiment.lower()

    descriptions = {
        "Positive": "The review expresses a positive customer experience.",
        "Negative": "The review expresses a negative customer experience.",
        "Neutral": "The review expresses a neutral or mixed customer experience.",
    }

    icons = {
        "Positive": "↗",
        "Negative": "↘",
        "Neutral": "—",
    }

    col1, col2 = st.columns([1.15, 0.85], gap="medium")

    with col1:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Predicted sentiment</div>
                <div class="result-value {sentiment_class}">
                    {icons.get(sentiment, "")} {html.escape(sentiment)}
                </div>
                <div class="result-description">
                    {descriptions.get(sentiment, "")}
                </div>
                <div class="result-meta">
                    <div>
                        <div class="result-label">Language</div>
                        <div class="meta-value">
                            {html.escape(result["language"])}
                        </div>
                    </div>
                    <div>
                        <div class="result-label">Categories</div>
                        <div class="meta-value">3 classes</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Predicted-class probability</div>
                <div class="confidence-value">
                    {result["confidence"]:.1f}%
                </div>
                <div class="result-description">
                    Probability assigned by the model to the predicted class.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Sentiment distribution")

    probability_df = pd.DataFrame(
        {
            "Sentiment": ["Negative", "Neutral", "Positive"],
            "Probability": [
                result["probabilities"].get("Negative", 0),
                result["probabilities"].get("Neutral", 0),
                result["probabilities"].get("Positive", 0),
            ],
        }
    ).set_index("Sentiment")

    st.bar_chart(
        probability_df,
        horizontal=True,
        height=190,
    )

    st.markdown("#### Your review")

    st.markdown(
        f"""
        <div class="glass-card">
            <div style="color:#d9dce2;font-size:13px;line-height:1.8">
                {html.escape(result["review"]).replace(chr(10), "<br>")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    if st.button(
        "＋  Analyze another review",
        type="primary",
        use_container_width=True,
    ):
        st.session_state.result = None
        st.session_state.review_input = ""
        st.rerun()


# =========================================================
# SESSION HISTORY
# =========================================================

if st.session_state.history:

    st.markdown("---")
    st.markdown("#### Recent analyses")
    st.caption("Only available during the current session.")

    for index, item in enumerate(st.session_state.history, start=1):

        short_review = item["review"].replace("\n", " ").strip()

        if len(short_review) > 115:
            short_review = short_review[:115] + "..."

        st.markdown(
            f"""
            <div class="history-item">
                <div class="history-sentiment">
                    {index:02d} &nbsp; {html.escape(item["prediction"])}
                    <span style="float:right;color:#9298a2;font-weight:400">
                        {html.escape(item["language"])}
                        · {item["confidence"]:.1f}%
                    </span>
                </div>
                <div class="history-review">
                    {html.escape(short_review)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        <b style="color:#aeb4c0">ReviewSense</b><br>
        NLP · TF-IDF · Logistic Regression<br>
        English & Hindi sentiment analysis
    </div>
    """,
    unsafe_allow_html=True,
)
