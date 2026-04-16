
"""
Auto Text Summarizer — Streamlit Application
A professional NLP-powered text summarization tool with keyword extraction,
statistics, visualizations, and multi-format report export.
"""

# Suppress all library warnings before any imports
import warnings
import logging
import os
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
except Exception:
    pass

import streamlit as st
import sys
from datetime import datetime

# Add the project directory to path so modules can be imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ─────────────────────────────────────────────
# PAGE CONFIGURATION (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Auto Text Summarizer",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS — Premium Modern UI
# Palette: deep navy-slate · violet-rose accents · white text
# Animations: fade-in, slide-up, shimmer, pulse glow
# Font: Inter 300-900
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ════ FONTS ════ */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ════ ANIMATIONS ════ */
@keyframes fadeInUp {
    from { opacity:0; transform:translateY(22px); }
    to   { opacity:1; transform:translateY(0); }
}
@keyframes fadeIn {
    from { opacity:0; } to { opacity:1; }
}
@keyframes shimmer {
    0%   { background-position:-200% center; }
    100% { background-position:200% center; }
}
@keyframes slideInLeft {
    from { opacity:0; transform:translateX(-14px); }
    to   { opacity:1; transform:translateX(0); }
}
@keyframes pulseRing {
    0%,100% { box-shadow:0 0 0 0 rgba(139,92,246,0.25); }
    50%      { box-shadow:0 0 0 8px rgba(139,92,246,0); }
}

/* ════ BASE ════ */
html, body, [class*="css"], .stApp {
    font-family:'Inter',system-ui,-apple-system,sans-serif !important;
    background-color:#080a12 !important;
    color:#dde1f0 !important;
}
.main .block-container {
    background-color:#080a12 !important;
    padding-top:1.8rem !important;
    padding-bottom:3rem !important;
    max-width:1260px !important;
    animation:fadeIn 0.45s ease;
}

/* ════ HEADER ════ */
.header-banner {
    background:linear-gradient(135deg,#12102a 0%,#1a1535 45%,#1e1040 100%);
    border:1px solid rgba(139,92,246,0.22);
    border-radius:22px;
    padding:2.6rem 3.2rem;
    margin-bottom:2.4rem;
    position:relative;
    overflow:hidden;
    animation:fadeInUp 0.55s ease;
    box-shadow:0 24px 64px rgba(0,0,0,0.65),inset 0 1px 0 rgba(255,255,255,0.04);
}
.header-banner::before {
    content:'';
    position:absolute;
    top:0;left:0;right:0;height:2px;
    background:linear-gradient(90deg,#8b5cf6,#ec4899,#f43f5e,#f97316,#8b5cf6);
    background-size:300% auto;
    animation:shimmer 4s linear infinite;
}
.header-banner::after {
    content:'';
    position:absolute;
    top:-80px;right:-80px;
    width:280px;height:280px;
    background:radial-gradient(circle,rgba(139,92,246,0.1) 0%,transparent 70%);
    border-radius:50%;
    pointer-events:none;
}
.header-banner h1 {
    color:#fff !important;
    font-size:2.7rem !important;
    font-weight:900 !important;
    margin:0 !important;
    letter-spacing:-1.2px;
    line-height:1.15;
    background:linear-gradient(135deg,#fff 0%,#c4b5fd 55%,#f9a8d4 100%);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
    background-clip:text;
}
.header-banner p {
    color:#8890b0 !important;
    font-size:0.97rem;
    margin:0.7rem 0 0 0;
    font-weight:400;
    letter-spacing:0.15px;
}

/* ════ SIDEBAR ════ */
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#0c0e1c 0%,#080a12 100%) !important;
    border-right:1px solid rgba(139,92,246,0.13) !important;
}
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color:#a0a8c4 !important;
    font-family:'Inter',sans-serif !important;
    font-size:0.87rem !important;
}
[data-testid="stSidebar"] h2 {
    color:#c4b5fd !important;
    font-weight:800 !important;
    font-size:1.05rem !important;
    letter-spacing:-0.3px;
}
[data-testid="stSidebar"] h3 {
    color:#7c6faa !important;
    font-weight:700 !important;
    font-size:0.75rem !important;
    text-transform:uppercase;
    letter-spacing:1.2px;
}
[data-testid="stSidebar"] hr {
    border-color:rgba(139,92,246,0.1) !important;
    margin:0.7rem 0 !important;
}

/* ════ TYPOGRAPHY ════ */
h1,h2,h3,h4,h5,h6 {
    color:#eef0ff !important;
    font-family:'Inter',sans-serif !important;
    font-weight:700 !important;
    letter-spacing:-0.3px;
}
p,li { color:#a0a8c4; font-family:'Inter',sans-serif !important; }

/* ════ METRIC CARDS ════ */
[data-testid="stMetric"] {
    background:linear-gradient(135deg,rgba(255,255,255,0.035) 0%,rgba(139,92,246,0.055) 100%) !important;
    border:1px solid rgba(255,255,255,0.065) !important;
    border-top:2px solid #7c3aed !important;
    border-radius:16px !important;
    padding:1.1rem 1.3rem !important;
    backdrop-filter:blur(12px) !important;
    transition:transform 0.25s ease,box-shadow 0.25s ease !important;
    animation:fadeInUp 0.5s ease both;
}
[data-testid="stMetric"]:hover {
    transform:translateY(-4px) !important;
    box-shadow:0 16px 40px rgba(124,58,237,0.22) !important;
    border-top-color:#a78bfa !important;
}
[data-testid="stMetricLabel"] {
    color:#5a6080 !important;
    font-size:0.68rem !important;
    font-weight:600 !important;
    text-transform:uppercase;
    letter-spacing:1.1px;
}
[data-testid="stMetricValue"] {
    color:#eef0ff !important;
    font-size:1.8rem !important;
    font-weight:800 !important;
    letter-spacing:-0.5px;
}
[data-testid="stMetricDelta"] { color:#a78bfa !important; }

/* ════ SUMMARY BOX ════ */
.summary-box {
    background:linear-gradient(135deg,rgba(124,58,237,0.07) 0%,rgba(236,72,153,0.04) 100%);
    border:1px solid rgba(139,92,246,0.18);
    border-left:4px solid #8b5cf6;
    border-radius:16px;
    padding:1.6rem 2rem;
    font-size:1.04rem;
    line-height:1.9;
    color:#dde1f0;
    font-family:'Inter',sans-serif;
    box-shadow:0 8px 36px rgba(0,0,0,0.35);
    animation:fadeInUp 0.4s ease;
}

/* ════ BADGES ════ */
.method-badge {
    display:inline-flex;
    align-items:center;
    gap:7px;
    background:linear-gradient(135deg,#7c3aed,#5b21b6);
    color:#fff;
    padding:0.38rem 1.15rem;
    border-radius:50px;
    font-size:0.81rem;
    font-weight:600;
    margin-bottom:1.2rem;
    font-family:'Inter',sans-serif;
    letter-spacing:0.3px;
    box-shadow:0 4px 18px rgba(124,58,237,0.42);
    animation:fadeIn 0.4s ease;
}
.topic-badge {
    display:inline-block;
    background:rgba(139,92,246,0.1);
    border:1px solid rgba(139,92,246,0.32);
    color:#c4b5fd;
    padding:0.3rem 1rem;
    border-radius:50px;
    font-size:0.82rem;
    font-weight:600;
    margin:0.2rem;
    font-family:'Inter',sans-serif;
    transition:all 0.2s ease;
}
.topic-badge:hover {
    background:rgba(139,92,246,0.2);
    border-color:#8b5cf6;
    color:#e9d5ff;
}

/* ════ HISTORY ITEM ════ */
.history-item {
    background:rgba(255,255,255,0.025);
    border:1px solid rgba(255,255,255,0.055);
    border-left:3px solid #7c3aed;
    padding:0.65rem 1.1rem;
    border-radius:0 12px 12px 0;
    margin-bottom:0.5rem;
    font-size:0.86rem;
    color:#8890b0;
    font-family:'Inter',sans-serif;
    transition:background 0.2s ease;
    animation:slideInLeft 0.3s ease;
}
.history-item:hover { background:rgba(124,58,237,0.07); }

/* ════ BUTTONS ════ */
.stButton > button[kind="primary"] {
    background:linear-gradient(135deg,#7c3aed 0%,#6d28d9 60%,#5b21b6 100%) !important;
    color:#fff !important;
    border:none !important;
    border-radius:12px !important;
    font-weight:700 !important;
    font-size:0.94rem !important;
    padding:0.7rem 1.8rem !important;
    font-family:'Inter',sans-serif !important;
    letter-spacing:0.2px;
    box-shadow:0 4px 22px rgba(124,58,237,0.42) !important;
    transition:all 0.25s ease !important;
}
.stButton > button[kind="primary"]:hover {
    background:linear-gradient(135deg,#8b5cf6 0%,#7c3aed 60%,#6d28d9 100%) !important;
    box-shadow:0 8px 32px rgba(139,92,246,0.58) !important;
    transform:translateY(-2px) !important;
}
.stButton > button[kind="primary"]:active {
    transform:translateY(0) !important;
    box-shadow:0 2px 10px rgba(124,58,237,0.3) !important;
}
.stButton > button {
    background:rgba(255,255,255,0.04) !important;
    color:#c4b5fd !important;
    border:1px solid rgba(139,92,246,0.28) !important;
    border-radius:12px !important;
    font-weight:500 !important;
    font-family:'Inter',sans-serif !important;
    transition:all 0.22s ease !important;
}
.stButton > button:hover {
    background:rgba(139,92,246,0.11) !important;
    border-color:#8b5cf6 !important;
    color:#e9d5ff !important;
    transform:translateY(-1px) !important;
    box-shadow:0 4px 16px rgba(139,92,246,0.2) !important;
}

/* ════ TABS ════ */
.stTabs [data-baseweb="tab-list"] {
    gap:5px;
    background:rgba(255,255,255,0.025);
    border-radius:14px;
    padding:5px;
    border:1px solid rgba(255,255,255,0.055);
}
.stTabs [data-baseweb="tab"] {
    border-radius:10px !important;
    font-weight:500 !important;
    color:#5a6080 !important;
    font-family:'Inter',sans-serif !important;
    background:transparent !important;
    padding:0.46rem 1.05rem !important;
    font-size:0.87rem !important;
    transition:all 0.2s ease !important;
    border:none !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color:#c4b5fd !important;
    background:rgba(139,92,246,0.08) !important;
}
.stTabs [aria-selected="true"] {
    background:linear-gradient(135deg,#7c3aed,#6d28d9) !important;
    color:#fff !important;
    font-weight:700 !important;
    box-shadow:0 4px 16px rgba(124,58,237,0.42) !important;
}

/* ════ INPUTS ════ */
.stTextArea textarea {
    background:rgba(255,255,255,0.035) !important;
    color:#dde1f0 !important;
    border:1px solid rgba(255,255,255,0.08) !important;
    border-radius:12px !important;
    font-family:'Inter',sans-serif !important;
    font-size:0.94rem !important;
    line-height:1.65 !important;
    transition:border-color 0.2s,box-shadow 0.2s !important;
}
.stTextArea textarea:focus {
    border-color:rgba(139,92,246,0.5) !important;
    box-shadow:0 0 0 3px rgba(139,92,246,0.11) !important;
    background:rgba(124,58,237,0.04) !important;
}
.stTextArea label {
    color:#8890b0 !important;
    font-family:'Inter',sans-serif !important;
    font-size:0.84rem !important;
    font-weight:500 !important;
}
[data-testid="stFileUploader"] {
    background:rgba(255,255,255,0.025) !important;
    border:1.5px dashed rgba(139,92,246,0.32) !important;
    border-radius:12px !important;
    transition:all 0.2s ease !important;
}
[data-testid="stFileUploader"]:hover {
    border-color:rgba(139,92,246,0.55) !important;
    background:rgba(124,58,237,0.04) !important;
}
.stSelectbox > div > div {
    background:rgba(255,255,255,0.035) !important;
    color:#dde1f0 !important;
    border:1px solid rgba(255,255,255,0.08) !important;
    border-radius:10px !important;
}
.stCheckbox span { color:#a0a8c4 !important; }

/* ════ DATAFRAME ════ */
[data-testid="stDataFrame"] {
    background:rgba(255,255,255,0.025) !important;
    border:1px solid rgba(255,255,255,0.065) !important;
    border-radius:12px !important;
    overflow:hidden !important;
}

/* ════ ALERTS ════ */
.stAlert {
    background:rgba(255,255,255,0.035) !important;
    border-radius:12px !important;
    border:1px solid rgba(255,255,255,0.065) !important;
    font-family:'Inter',sans-serif !important;
}

/* ════ EXPANDERS ════ */
.streamlit-expanderHeader {
    background:rgba(255,255,255,0.035) !important;
    color:#dde1f0 !important;
    border:1px solid rgba(255,255,255,0.065) !important;
    border-radius:12px !important;
    font-family:'Inter',sans-serif !important;
    font-weight:600 !important;
    transition:background 0.2s ease !important;
}
.streamlit-expanderHeader:hover {
    background:rgba(139,92,246,0.08) !important;
}
.streamlit-expanderContent {
    background:rgba(255,255,255,0.018) !important;
    border:1px solid rgba(255,255,255,0.055) !important;
    border-top:none !important;
    border-radius:0 0 12px 12px !important;
}

/* ════ PROGRESS ════ */
.stProgress > div > div {
    background:linear-gradient(90deg,#7c3aed,#a78bfa,#ec4899) !important;
    border-radius:99px !important;
}
.stProgress > div {
    background:rgba(255,255,255,0.06) !important;
    border-radius:99px !important;
}

/* ════ DOWNLOAD BUTTONS ════ */
.stDownloadButton > button {
    background:rgba(255,255,255,0.035) !important;
    color:#c4b5fd !important;
    border:1px solid rgba(139,92,246,0.32) !important;
    border-radius:12px !important;
    font-weight:600 !important;
    font-family:'Inter',sans-serif !important;
    transition:all 0.22s ease !important;
}
.stDownloadButton > button:hover {
    background:linear-gradient(135deg,#7c3aed,#6d28d9) !important;
    color:#fff !important;
    border-color:transparent !important;
    box-shadow:0 6px 22px rgba(124,58,237,0.42) !important;
    transform:translateY(-2px) !important;
}

/* ════ MISC ════ */
hr { border-color:rgba(255,255,255,0.055) !important; }
.stCaption,caption {
    color:#404460 !important;
    font-family:'Inter',sans-serif !important;
    font-size:0.77rem !important;
}
.stSpinner > div { border-top-color:#8b5cf6 !important; }
.gradient-divider {
    height:1px;
    background:linear-gradient(90deg,transparent,rgba(139,92,246,0.4),rgba(236,72,153,0.3),transparent);
    margin:1.6rem 0;
    border:none;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SESSION STATE INITIALIZATION
# ─────────────────────────────────────────────
if "input_text" not in st.session_state:
    st.session_state.input_text = ""
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "history" not in st.session_state:
    st.session_state.history = []  # List of past analysis dicts, max 10


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def run_analysis(text: str, preprocess_config, method: str, length: str) -> dict:
    """
    Run the full analysis pipeline on the input text.
    
    Calls preprocess, summarize, extract_keywords, and compute_stats
    and bundles results into a single analysis dictionary.
    
    Args:
        text: Input text to analyze
        preprocess_config: PreprocessConfig object from sidebar settings
        method: Summarization method string
        length: Summary length string
        
    Returns:
        Dictionary with keys: input_text, summary_result, keyword_result,
        stats, preprocess_result, preprocess_steps, timestamp
    """
    from preprocess import preprocess
    from summarizer import summarize
    from keywords import extract_keywords
    from utils import compute_stats

    # Step 1: Preprocess the text
    preprocess_result = preprocess(text, preprocess_config)

    # Step 2: Summarize
    summary_result = summarize(text, method=method, length=length)

    # Step 3: Extract keywords
    keyword_result = extract_keywords(
        text,
        preprocess_result,
        use_keybert=True  # Will fall back to TF-IDF if KeyBERT unavailable
    )

    # Step 4: Compute text statistics
    stats = compute_stats(text)

    return {
        "input_text": text,
        "summary_result": summary_result,
        "keyword_result": keyword_result,
        "stats": stats,
        "preprocess_result": preprocess_result,
        "preprocess_steps": preprocess_result.steps_applied,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": method,
        "length": length,
    }


def add_to_history(analysis: dict):
    """
    Add an analysis result to the session history.
    Caps history at 10 entries (removes oldest if exceeded).
    
    Args:
        analysis: Analysis dictionary to add
    """
    # Create a lightweight history entry (avoid storing large objects)
    entry = {
        "timestamp": analysis.get("timestamp", ""),
        "preview": analysis.get("input_text", "")[:80],
        "compression": analysis.get("summary_result").compression_ratio
            if analysis.get("summary_result") else 0,
        "method": analysis.get("method", ""),
        "full": analysis,  # Store full analysis for reload
    }
    st.session_state.history.insert(0, entry)
    # Keep only the 10 most recent
    if len(st.session_state.history) > 10:
        st.session_state.history = st.session_state.history[:10]


def make_wordcloud_figure(text: str):
    """Generate a word cloud — deep navy background, violet-rose colormap."""
    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        wc = WordCloud(
            width=900, height=400,
            background_color='#0d0f1e',
            colormap='cool',
            max_words=100,
            collocations=False,
        ).generate(text)
        fig, ax = plt.subplots(figsize=(11, 4.5), facecolor='#0d0f1e')
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        ax.set_facecolor('#0d0f1e')
        plt.tight_layout(pad=0)
        return fig
    except Exception:
        return None


def make_frequency_bar_chart(top_words: list, title: str = "Top 15 Most Frequent Words"):
    """Horizontal bar chart — deep navy bg, violet gradient bars."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np
    if not top_words:
        return None
    words  = [w for w, _ in top_words[:15]]
    counts = [c for _, c in top_words[:15]]
    colors = plt.cm.cool(np.linspace(0.3, 0.85, len(words)))
    fig, ax = plt.subplots(figsize=(8, 5), facecolor='#0d0f1e')
    ax.set_facecolor('#0d0f1e')
    bars = ax.barh(words[::-1], counts[::-1], color=colors[::-1], height=0.62)
    ax.set_xlabel('Frequency', fontsize=10, color='#5a6080')
    ax.set_title(title, fontsize=12, fontweight='bold', color='#eef0ff', pad=12)
    ax.tick_params(colors='#5a6080', labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#1e2038')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for bar, count in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + 0.08, bar.get_y() + bar.get_height() / 2,
                str(count), va='center', fontsize=9, color='#8890b0')
    plt.tight_layout()
    return fig


def make_compression_chart(original: int, summary: int):
    """Bar chart: original vs summary — deep navy bg, violet/pink bars."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    fig, ax = plt.subplots(figsize=(5, 4), facecolor='#0d0f1e')
    ax.set_facecolor('#0d0f1e')
    categories = ['Original', 'Summary']
    values     = [original, summary]
    colors     = ['#7c3aed', '#ec4899']
    bars = ax.bar(categories, values, color=colors, width=0.42,
                  edgecolor='#0d0f1e', linewidth=1.5, zorder=3)
    ax.set_ylabel('Word Count', fontsize=10, color='#5a6080')
    ax.set_title('Compression', fontsize=12, fontweight='bold',
                 color='#eef0ff', pad=12)
    ax.tick_params(colors='#5a6080')
    ax.yaxis.grid(True, color='#1e2038', linestyle='--', alpha=0.7, zorder=0)
    for spine in ax.spines.values():
        spine.set_color('#1e2038')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(val), ha='center', va='bottom',
                fontweight='bold', fontsize=11, color='#eef0ff')
    plt.tight_layout()
    return fig


def make_ngram_chart(ngrams: list, title: str):
    """Horizontal bar chart for n-grams — deep navy bg, cool colormap."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np
    if not ngrams:
        return None
    labels = [ng for ng, _ in ngrams[:10]]
    counts = [c  for _, c  in ngrams[:10]]
    colors = plt.cm.cool(np.linspace(0.25, 0.8, len(labels)))
    fig, ax = plt.subplots(figsize=(8, 4), facecolor='#0d0f1e')
    ax.set_facecolor('#0d0f1e')
    bars = ax.barh(labels[::-1], counts[::-1], color=colors[::-1], height=0.58)
    ax.set_xlabel('Count', fontsize=10, color='#5a6080')
    ax.set_title(title, fontsize=12, fontweight='bold', color='#eef0ff', pad=12)
    ax.tick_params(colors='#5a6080', labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#1e2038')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for bar, count in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                str(count), va='center', fontsize=9, color='#8890b0')
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# HEADER SECTION
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
    <h1>📝 Automatic Text Summarizer</h1>
    <p>NLP-powered summarization &nbsp;·&nbsp; keyword extraction &nbsp;·&nbsp; statistics &nbsp;·&nbsp; visualizations</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR — Settings
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    # ── Preprocessing Options ──
    st.markdown("### 🔧 Preprocessing")
    do_lowercase = st.checkbox("Lowercase", value=True,
                               help="Convert all text to lowercase")
    do_remove_punct = st.checkbox("Remove Punctuation", value=True,
                                  help="Strip punctuation marks")
    do_remove_stopwords = st.checkbox("Remove Stopwords", value=True,
                                      help="Remove common words (the, is, at...)")
    do_lemmatize = st.checkbox("Lemmatization", value=True,
                               help="Reduce words to base form (running → run)")

    st.markdown("---")

    # ── Summary Settings ──
    st.markdown("### 📋 Summary Settings")
    length_option = st.selectbox(
        "Summary Length",
        options=["Short (20%)", "Medium (35%)", "Long (50%)"],
        index=1,
        help="Percentage of original sentences to include"
    )
    # Map display option to internal key
    length_map = {
        "Short (20%)":  "short",
        "Medium (35%)": "medium",
        "Long (50%)":   "long",
    }
    selected_length = length_map[length_option]

    method_option = st.selectbox(
        "Summarization Method",
        options=["Frequency-based", "Extractive (Sumy)", "Transformer"],
        index=0,
        help="Algorithm used to generate the summary"
    )
    method_map = {
        "Frequency-based":  "frequency",
        "Extractive (Sumy)": "sumy",
        "Transformer":       "transformer",
    }
    selected_method = method_map[method_option]

    st.markdown("---")

    # ── About Section ──
    st.markdown("### ℹ️ About")
    st.markdown("""
    <div style="color:#8890b0; font-size:0.84rem; line-height:2; font-family:'Inter',sans-serif;">
    <b style="color:#c4b5fd; font-size:0.9rem;">Auto Text Summarizer</b><br><br>
    <b style="color:#a0a8c4;">Methods:</b><br>
    • Frequency-based TF<br>
    • LexRank (Sumy)<br>
    • DistilBART Transformer<br><br>
    <b style="color:#a0a8c4;">Libraries:</b><br>
    NLTK · scikit-learn<br>
    Sumy · WordCloud<br>
    Streamlit · fpdf2
    </div>
    """, unsafe_allow_html=True)

# Build PreprocessConfig from sidebar selections
from preprocess import PreprocessConfig
preprocess_config = PreprocessConfig(
    lowercase=do_lowercase,
    remove_punctuation=do_remove_punct,
    remove_stopwords=do_remove_stopwords,
    lemmatization=do_lemmatize,
)

# ─────────────────────────────────────────────
# MAIN AREA — Two columns (3:2 ratio)
# ─────────────────────────────────────────────
col_left, col_right = st.columns([3, 2])

# ── LEFT COLUMN: Input ──
with col_left:
    st.markdown("### 📄 Input Text")

    # File uploader
    uploaded_file = st.file_uploader(
        "Upload a file (optional)",
        type=["txt", "pdf", "docx"],
        help="Upload a .txt, .pdf, or .docx file to extract text automatically"
    )
    if uploaded_file is not None:
        from utils import extract_text_from_file
        extracted = extract_text_from_file(uploaded_file)
        if extracted:
            # Set BEFORE widget renders so it picks up the new value
            st.session_state["text_input_area"] = extracted
            st.session_state.input_text = extracted
            st.success(f"✅ Extracted {len(extracted.split())} words from {uploaded_file.name}")
        else:
            st.error("Could not extract text from the uploaded file.")

    # Sample text buttons — set session key BEFORE text_area widget renders
    btn_col1, btn_col2, btn_col3 = st.columns(3)
    with btn_col1:
        if st.button("📋 Sample Review", use_container_width=True):
            from utils import load_sample_text
            _txt = load_sample_text("PRODUCT_REVIEW")
            st.session_state["text_input_area"] = _txt
            st.session_state.input_text = _txt
    with btn_col2:
        if st.button("📰 Sample Article", use_container_width=True):
            from utils import load_sample_text
            _txt = load_sample_text("NEWS_ARTICLE")
            st.session_state["text_input_area"] = _txt
            st.session_state.input_text = _txt
    with btn_col3:
        if st.button("🎬 Sample Movie", use_container_width=True):
            from utils import load_sample_text
            _txt = load_sample_text("MOVIE_REVIEW")
            st.session_state["text_input_area"] = _txt
            st.session_state.input_text = _txt

    # Clear button — must also be BEFORE the text_area widget
    if st.button("🗑️ Clear Text", use_container_width=False):
        st.session_state["text_input_area"] = ""
        st.session_state.input_text = ""
        st.session_state.analysis_result = None

    # Main text area — Streamlit reads its value from st.session_state["text_input_area"]
    # All buttons above set that key before this widget renders, so it always shows the right value
    input_text = st.text_area(
        "Enter or paste your text here:",
        height=300,
        placeholder="Paste any article, review, or document here (minimum 30 words)...",
        key="text_input_area"
    )
    # Keep input_text and session state in sync
    st.session_state.input_text = input_text

    # Live stats row
    if input_text.strip():
        words = input_text.split()
        sentences_live = len([s for s in input_text.replace('!', '.').replace('?', '.').split('.') if s.strip()])
        read_time_live = round(len(words) / 200, 1)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Characters", f"{len(input_text):,}")
        m2.metric("Words", f"{len(words):,}")
        m3.metric("Sentences", f"{sentences_live:,}")
        m4.metric("Read Time", f"{read_time_live} min")

# ── RIGHT COLUMN: Analysis Controls ──
with col_right:
    st.markdown("### 🚀 Analysis")

    # Primary analyze button
    analyze_clicked = st.button(
        "🔍 Analyze Text",
        type="primary",
        use_container_width=True,
        help="Run full analysis: summarize, extract keywords, compute statistics"
    )

    # Summarize only button
    summarize_only_clicked = st.button(
        "📝 Summarize Only",
        use_container_width=True,
        help="Generate summary without full keyword/statistics analysis"
    )

    # Info box
    st.info(
        "**Full Analysis includes:**\n"
        "- Text summarization\n"
        "- Keyword & topic extraction\n"
        "- Text statistics\n"
        "- Visualizations (word cloud, charts)\n"
        "- Export reports (TXT, PDF, JSON, CSV)"
    )

    # Show preprocessing steps after analysis
    if st.session_state.analysis_result:
        steps = st.session_state.analysis_result.get("preprocess_steps", [])
        if steps:
            st.markdown("**✅ Preprocessing Steps Applied:**")
            for step in steps:
                st.markdown(f"  - {step}")

# ─────────────────────────────────────────────
# ANALYSIS EXECUTION
# ─────────────────────────────────────────────
if analyze_clicked or summarize_only_clicked:
    text_to_analyze = st.session_state.input_text.strip()

    if not text_to_analyze:
        st.warning("⚠️ Please enter some text or load a sample before analyzing.")
    elif len(text_to_analyze.split()) < 30:
        st.error(f"⚠️ Text too short ({len(text_to_analyze.split())} words). Please provide at least 30 words.")
    else:
        with st.spinner("🔄 Analyzing text... please wait"):
            try:
                if summarize_only_clicked:
                    # Summarize only — skip keyword extraction and stats
                    from preprocess import preprocess
                    from summarizer import summarize as do_summarize
                    from utils import compute_stats
                    preprocess_result = preprocess(text_to_analyze, preprocess_config)
                    summary_result = do_summarize(
                        text_to_analyze,
                        method=selected_method,
                        length=selected_length
                    )
                    stats = compute_stats(text_to_analyze)
                    analysis = {
                        "input_text": text_to_analyze,
                        "summary_result": summary_result,
                        "keyword_result": None,
                        "stats": stats,
                        "preprocess_result": preprocess_result,
                        "preprocess_steps": preprocess_result.steps_applied,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "method": selected_method,
                        "length": selected_length,
                    }
                else:
                    # Full analysis
                    analysis = run_analysis(
                        text_to_analyze,
                        preprocess_config,
                        method=selected_method,
                        length=selected_length
                    )

                st.session_state.analysis_result = analysis
                add_to_history(analysis)
                st.success("✅ Analysis complete!")

            except ValueError as ve:
                st.error(f"⚠️ {ve}")
            except Exception as e:
                st.error(f"❌ Analysis failed: {e}")
                import traceback
                st.code(traceback.format_exc())

# ─────────────────────────────────────────────
# RESULTS SECTION — shown only after analysis
# ─────────────────────────────────────────────
if st.session_state.analysis_result:
    analysis = st.session_state.analysis_result
    summary_result  = analysis.get("summary_result")
    keyword_result  = analysis.get("keyword_result")
    stats           = analysis.get("stats")

    st.markdown("---")
    st.markdown("## 📊 Analysis Results")

    # Five result tabs
    tab_summary, tab_keywords, tab_stats, tab_viz, tab_export = st.tabs([
        "📝 Summary",
        "🔑 Keywords & Insights",
        "📊 Statistics",
        "📈 Visualizations",
        "💾 Export",
    ])

    # ══════════════════════════════════════════
    # TAB 1 — SUMMARY
    # ══════════════════════════════════════════
    with tab_summary:
        if summary_result:
            # Method badge
            st.markdown(
                f'<span class="method-badge">🤖 Method: {summary_result.method}</span>',
                unsafe_allow_html=True
            )

            # Three compression metrics
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("📄 Original Words",  summary_result.original_word_count)
            mc2.metric("📝 Summary Words",   summary_result.summary_word_count)
            reduction = 100 - summary_result.compression_ratio
            mc3.metric("📉 Reduced By",      f"{reduction:.1f}%",
                       delta=f"-{reduction:.1f}%", delta_color="normal")

            st.markdown("#### 📋 Generated Summary")
            st.markdown(
                f'<div class="summary-box">{summary_result.summary}</div>',
                unsafe_allow_html=True
            )
            st.markdown("")

            # Bullet-point vs Paragraph sub-tabs
            view_tab1, view_tab2 = st.tabs(["📌 Bullet Points", "📄 Paragraph View"])
            with view_tab1:
                for bp in summary_result.bullet_points:
                    st.markdown(bp)
            with view_tab2:
                st.write(summary_result.summary)

            # Side-by-side comparison
            with st.expander("🔍 Side-by-Side Comparison: Original vs Summary"):
                orig_col, summ_col = st.columns(2)
                with orig_col:
                    st.markdown("**📄 Original Text**")
                    st.text_area(
                        "Original",
                        value=analysis.get("input_text", ""),
                        height=250,
                        disabled=True,
                        label_visibility="collapsed"
                    )
                with summ_col:
                    st.markdown("**📝 Summary**")
                    st.text_area(
                        "Summary",
                        value=summary_result.summary,
                        height=250,
                        disabled=True,
                        label_visibility="collapsed"
                    )

            # Key sentences
            with st.expander("🔑 Key Sentences Extracted"):
                for i, sent in enumerate(summary_result.key_sentences[:5], 1):
                    st.markdown(
                        f'<div class="history-item"><b>{i}.</b> {sent}</div>',
                        unsafe_allow_html=True
                    )
        else:
            st.info("Run analysis to see the summary.")

    # ══════════════════════════════════════════
    # TAB 2 — KEYWORDS & INSIGHTS
    # ══════════════════════════════════════════
    with tab_keywords:
        if keyword_result:
            # Topic tags as colored badges
            st.markdown("#### 🏷️ Topic Tags")
            tags_html = " ".join(
                f'<span class="topic-badge">{tag}</span>'
                for tag in keyword_result.topic_tags
            )
            st.markdown(tags_html, unsafe_allow_html=True)
            st.markdown("")

            # Keywords table + N-grams side by side
            kw_col, ng_col = st.columns(2)

            with kw_col:
                st.markdown("#### 🔑 Top Keywords")
                import pandas as pd
                kw_df = pd.DataFrame(
                    keyword_result.keywords[:15],
                    columns=["Keyword", "Score"]
                )
                kw_df["Score"] = kw_df["Score"].round(4)
                st.dataframe(kw_df, use_container_width=True, hide_index=True)

            with ng_col:
                st.markdown("#### 📊 N-gram Analysis")
                with st.expander("Unigrams (Top 5)", expanded=True):
                    for ng, cnt in keyword_result.unigrams:
                        st.markdown(f"- **{ng}** — {cnt}")
                with st.expander("Bigrams (Top 5)", expanded=True):
                    for ng, cnt in keyword_result.bigrams:
                        st.markdown(f"- **{ng}** — {cnt}")
                with st.expander("Trigrams (Top 5)", expanded=False):
                    for ng, cnt in keyword_result.trigrams:
                        st.markdown(f"- **{ng}** — {cnt}")

            # Word cloud
            st.markdown("#### ☁️ Word Cloud")
            wc_fig = make_wordcloud_figure(analysis.get("input_text", ""))
            if wc_fig:
                st.pyplot(wc_fig)
            else:
                st.info("Install `wordcloud` to see the word cloud visualization.")

            # Keyword frequency table
            with st.expander("📋 Full Keyword Frequency Table"):
                freq_df = pd.DataFrame(
                    list(keyword_result.frequency_table.items())[:30],
                    columns=["Word", "Count"]
                ).sort_values("Count", ascending=False)
                st.dataframe(freq_df, use_container_width=True, hide_index=True)

        else:
            st.info("Run **Full Analysis** (not 'Summarize Only') to see keyword insights.")

    # ══════════════════════════════════════════
    # TAB 3 — STATISTICS
    # ══════════════════════════════════════════
    with tab_stats:
        if stats:
            st.markdown("#### 📐 Document Metrics")

            # Row 1: counts
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Characters",    f"{stats.char_count:,}")
            s2.metric("Words",         f"{stats.word_count:,}")
            s3.metric("Unique Words",  f"{stats.unique_word_count:,}")
            s4.metric("Sentences",     f"{stats.sentence_count:,}")

            # Row 2: averages and diversity
            s5, s6, s7, s8 = st.columns(4)
            s5.metric("Avg Word Length",     f"{stats.avg_word_length} chars")
            s6.metric("Avg Sentence Length", f"{stats.avg_sentence_length} words")
            s7.metric("Lexical Diversity",   f"{stats.lexical_diversity:.3f}")
            s8.metric("Reading Time",        f"{stats.reading_time_minutes} min")

            st.markdown("---")

            # Top words + stopword percentage
            tw_col, sw_col = st.columns(2)

            with tw_col:
                st.markdown("#### 🔤 Top 10 Most Frequent Words")
                import pandas as pd
                tw_df = pd.DataFrame(
                    stats.top_10_words,
                    columns=["Word", "Count"]
                )
                st.dataframe(tw_df, use_container_width=True, hide_index=True)

            with sw_col:
                st.markdown("#### 🛑 Stopword Analysis")
                st.markdown(f"**Stopword percentage:** {stats.stopword_percentage}%")
                st.progress(min(stats.stopword_percentage / 100, 1.0))
                st.caption(
                    "Stopwords are common words (the, is, at) that carry little meaning. "
                    "A high percentage is normal for natural language."
                )
                st.markdown(f"**Content word percentage:** {100 - stats.stopword_percentage:.1f}%")
                st.progress(min((100 - stats.stopword_percentage) / 100, 1.0))
        else:
            st.info("Run analysis to see text statistics.")

    # ══════════════════════════════════════════
    # TAB 4 — VISUALIZATIONS
    # ══════════════════════════════════════════
    with tab_viz:
        st.markdown("#### 📈 Visual Analytics")

        # Row 1: word frequency + compression comparison
        v1, v2 = st.columns([3, 2])

        with v1:
            if stats and stats.top_10_words:
                freq_fig = make_frequency_bar_chart(
                    stats.top_10_words,
                    title="Top 10 Most Frequent Words"
                )
                if freq_fig:
                    st.pyplot(freq_fig)
            else:
                st.info("No word frequency data available.")

        with v2:
            if summary_result:
                comp_fig = make_compression_chart(
                    summary_result.original_word_count,
                    summary_result.summary_word_count
                )
                if comp_fig:
                    st.pyplot(comp_fig)

        # Row 2: word cloud (full width)
        st.markdown("#### ☁️ Word Cloud")
        wc_fig2 = make_wordcloud_figure(analysis.get("input_text", ""))
        if wc_fig2:
            st.pyplot(wc_fig2)
        else:
            st.info("Install `wordcloud` (`pip install wordcloud`) to enable this visualization.")

        # Row 3: bigram chart
        if keyword_result and keyword_result.bigrams:
            st.markdown("#### 🔗 Top Bigrams")
            bg_fig = make_ngram_chart(keyword_result.bigrams, "Top Bigrams")
            if bg_fig:
                st.pyplot(bg_fig)

    # ══════════════════════════════════════════
    # TAB 5 — EXPORT
    # ══════════════════════════════════════════
    with tab_export:
        st.markdown("#### 💾 Download Analysis Reports")
        st.info(
            "Download your analysis in multiple formats. "
            "All reports include the summary, keywords, and statistics."
        )

        from report_generator import (
            generate_txt_report,
            generate_json_report,
            generate_csv_report,
            generate_pdf_report,
            generate_summary_txt,
        )

        # 2×2 grid of download buttons
        dl1, dl2 = st.columns(2)
        dl3, dl4 = st.columns(2)
        dl5, _ = st.columns(2)

        with dl1:
            txt_report = generate_txt_report(analysis)
            st.download_button(
                label="📄 Download TXT Report",
                data=txt_report,
                file_name="analysis_report.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with dl2:
            pdf_bytes = generate_pdf_report(analysis)
            st.download_button(
                label="📕 Download PDF Report",
                data=pdf_bytes,
                file_name="analysis_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        with dl3:
            json_report = generate_json_report(analysis)
            st.download_button(
                label="🗂️ Download JSON",
                data=json_report,
                file_name="analysis_result.json",
                mime="application/json",
                use_container_width=True,
            )

        with dl4:
            csv_report = generate_csv_report(analysis)
            st.download_button(
                label="📊 Download CSV",
                data=csv_report,
                file_name="analysis_result.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with dl5:
            summary_txt = generate_summary_txt(analysis)
            st.download_button(
                label="📝 Download Summary Only (TXT)",
                data=summary_txt,
                file_name="summary.txt",
                mime="text/plain",
                use_container_width=True,
            )

# ─────────────────────────────────────────────
# HISTORY PANEL — always visible at bottom
# ─────────────────────────────────────────────
if st.session_state.history:
    st.markdown("---")
    with st.expander(f"🕐 Analysis History ({len(st.session_state.history)} entries)", expanded=False):
        st.caption("Click 'Load' to restore a previous analysis.")

        for i, entry in enumerate(st.session_state.history):
            h_col1, h_col2, h_col3, h_col4 = st.columns([3, 1, 1, 1])
            with h_col1:
                preview = entry.get("preview", "")[:70]
                st.markdown(
                    f'<div class="history-item">📄 {preview}...</div>',
                    unsafe_allow_html=True
                )
            with h_col2:
                st.caption(entry.get("timestamp", "")[:16])
            with h_col3:
                st.caption(f"📉 {100 - entry.get('compression', 0):.0f}% reduced")
            with h_col4:
                if st.button("Load", key=f"load_history_{i}"):
                    st.session_state.analysis_result = entry.get("full")
                    st.session_state.input_text = entry.get("full", {}).get("input_text", "")
                    st.rerun()

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#30344a;font-size:0.8rem;padding:1rem;font-family:Inter,sans-serif;letter-spacing:0.3px;">'
    '📝 <b style="color:#7c3aed;">Auto Text Summarizer</b> &nbsp;·&nbsp; '
    'Streamlit &nbsp;·&nbsp; NLTK &nbsp;·&nbsp; scikit-learn &nbsp;·&nbsp; Sumy'
    '</div>',
    unsafe_allow_html=True
)
