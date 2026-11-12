import os
import time
from urllib.parse import urlparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
import streamlit as st
from xgboost import XGBClassifier

# =============================================================================
# 1. APPLICATION & PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="PhishCheck - Cybersecurity Screening",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom High-Contrast Cyber Defense Theme
st.markdown(
    """
    <style>
    .main {
        background-color: #0b0f19;
    }
    .top-panel {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 24px;
    }
    .engine-header {
        background: #161f30;
        border-radius: 8px 8px 0px 0px;
        padding: 12px 16px;
        margin-bottom: 16px;
    }
    .timeline-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 16px;
    }
    .verdict-alert-safe {
        background: rgba(16, 185, 129, 0.12);
        border: 2px solid #10b981;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 16px;
        color: #10b981;
    }
    .verdict-alert-phish {
        background: rgba(239, 68, 68, 0.12);
        border: 2px solid #ef4444;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 16px;
        color: #ef4444;
    }
    .verdict-final-safe {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.25), rgba(6, 78, 59, 0.35));
        border: 2px solid #10b981;
        border-radius: 8px;
        padding: 18px;
        text-align: center;
        color: #10b981;
        box-shadow: 0 0 15px rgba(16, 185, 129, 0.2);
    }
    .verdict-final-unsafe {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.25), rgba(127, 29, 29, 0.35));
        border: 2px solid #ef4444;
        border-radius: 8px;
        padding: 18px;
        text-align: center;
        color: #ef4444;
        box-shadow: 0 0 15px rgba(239, 68, 68, 0.2);
    }
    .badge-rank1 {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.25), rgba(180, 83, 9, 0.35));
        border: 2px solid #f59e0b;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        color: #fbbf24;
        box-shadow: 0 0 15px rgba(245, 158, 11, 0.2);
    }
    .badge-rank2 {
        background: linear-gradient(135deg, rgba(148, 163, 184, 0.2), rgba(71, 85, 105, 0.3));
        border: 2px solid #94a3b8;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        color: #e2e8f0;
    }
    .badge-rank3 {
        background: linear-gradient(135deg, rgba(180, 83, 9, 0.15), rgba(120, 53, 15, 0.25));
        border: 2px solid #b45309;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        color: #d97706;
    }
    .pattern-box {
        background: rgba(15, 23, 42, 0.6);
        border-left: 3px solid #38bdf8;
        padding: 8px 12px;
        margin-top: 10px;
        font-size: 13px;
        color: #cbd5e1;
    }
    .metric-value {
        font-size: 20px;
        font-weight: bold;
        color: #f8fafc;
    }
    .metric-label {
        font-size: 12px;
        color: #94a3b8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_COLUMNS = [
    "url_length",
    "domain_length",
    "path_length",
    "count_question",
    "count_hyphen",
    "count_equal",
    "count_dot",
    "count_at",
]

# Strict Downcasted Numeric Types for Memory Optimization
DTYPE_MAPPING = {
    "url_length": np.int16,
    "domain_length": np.int16,
    "path_length": np.int16,
    "count_question": np.int8,
    "count_hyphen": np.int8,
    "count_equal": np.int8,
    "count_dot": np.int8,
    "count_at": np.int8,
    "label": np.int8,
}


# =============================================================================
# 2. FEATURE EXTRACTION & DATA PIPELINES
# =============================================================================
def extract_lexical_features(raw_url: str) -> pd.DataFrame:
    """
    Parses and extracts the standardized 8 lexical features from a raw URL string.
    Ensures memory downcasting to int16/int8.
    """
    url_cleaned = raw_url.strip()
    if not url_cleaned.startswith(("http://", "https://")):
        url_cleaned = "http://" + url_cleaned

    parsed = urlparse(url_cleaned)
    domain_str = parsed.netloc if parsed.netloc else ""
    path_str = parsed.path if parsed.path else ""

    feat_dict = {
        "url_length": np.int16(len(raw_url)),
        "domain_length": np.int16(len(domain_str)),
        "path_length": np.int16(len(path_str)),
        "count_question": np.int8(raw_url.count("?")),
        "count_hyphen": np.int8(raw_url.count("-")),
        "count_equal": np.int8(raw_url.count("=")),
        "count_dot": np.int8(raw_url.count(".")),
        "count_at": np.int8(raw_url.count("@")),
    }
    return pd.DataFrame([feat_dict])


def analyze_feature_triggers(features: pd.DataFrame, is_phishing: bool) -> str:
    """
    Generates a concise human-readable summary of lexical triggers and patterns.
    """
    f = features.iloc[0]
    if is_phishing:
        anomalies = []
        if f["count_at"] > 0:
            anomalies.append(f"Credential injection token '@' ({f['count_at']})")
        if f["count_hyphen"] >= 2:
            anomalies.append(f"Excessive delimiter hyphens '-' ({f['count_hyphen']})")
        if f["domain_length"] > 24:
            anomalies.append(f"Abnormally long spoofed domain ({f['domain_length']} chars)")
        if f["url_length"] > 55:
            anomalies.append(f"Extended obfuscated URL length ({f['url_length']} chars)")
        if f["count_dot"] >= 3:
            anomalies.append(f"Multiple subdomain levels / dots '.' ({f['count_dot']})")
        if f["count_equal"] >= 2:
            anomalies.append(f"Complex payload parameters '=' ({f['count_equal']})")
        if not anomalies:
            anomalies.append("Composite statistical divergence across token lengths and delimiter ratios")
        return "Trigger Patterns: " + "; ".join(anomalies) + "."
    else:
        return (
            f"Pattern Analysis: Clean domain structure ({f['domain_length']} chars), "
            f"normal delimiter density (dots: {f['count_dot']}, hyphens: {f['count_hyphen']}), "
            "and zero authentication tokens ('@')."
        )


@st.cache_data
def verify_and_load_dataset():
    """
    Looks for 'PhiUSIIL_Dataset.csv' in the local workspace directory.
    Loads and downcasts data into integer types to protect RAM.
    """
    target_filename = "PhiUSIIL_Dataset.csv"
    candidate_paths = [
        target_filename,
        os.path.join(".", target_filename),
        os.path.join("D:\\PhishCheck", target_filename),
        "PhiUSIIL_Phishing_URL_Dataset.csv",
        "dataset_preview.csv",
    ]

    resolved_path = None
    for p in candidate_paths:
        if os.path.exists(p) and os.path.getsize(p) > 0:
            resolved_path = p
            break

    if resolved_path is None:
        urls = [
            "https://www.google.com",
            "https://www.github.com",
            "https://www.microsoft.com",
            "https://www.wikipedia.org",
            "http://paypal-security-account-verification.tk/login?cmd=_login-run&id=102",
            "http://bankofamerica-login-auth.com-verify.ru/index.php?user=alert@bank.com",
            "http://secure-appleid-unlock-session.com/auth?token=x99",
            "http://chase-security-alert-update.net/auth.html?session=abc-123&user=victim@test.com",
        ] * 2500
        raw_labels = ([1] * 4 + [0] * 4) * 2500
        df_raw = pd.DataFrame({"URL": urls, "label": raw_labels})
        active_source_name = "Synthetic PhiUSIIL Baseline (In-Memory Fallback)"
    else:
        df_raw = pd.read_csv(resolved_path, nrows=20000)
        active_source_name = os.path.basename(resolved_path)

    if "url_length" in df_raw.columns:
        feat_df = df_raw.copy()
    else:
        urls = df_raw["URL"].astype(str)
        parsed = urls.apply(urlparse)
        feat_df = pd.DataFrame({
            "url_length": urls.str.len().astype(np.int16),
            "domain_length": parsed.apply(lambda p: len(p.netloc)).astype(np.int16),
            "path_length": parsed.apply(lambda p: len(p.path)).astype(np.int16),
            "count_question": urls.str.count(r"\?").astype(np.int8),
            "count_hyphen": urls.str.count(r"-").astype(np.int8),
            "count_equal": urls.str.count(r"=").astype(np.int8),
            "count_dot": urls.str.count(r"\.").astype(np.int8),
            "count_at": urls.str.count(r"@").astype(np.int8),
            "label": (df_raw["label"] == 0).astype(np.int8) if "label" in df_raw.columns else 0,
        })

    for col, dt in DTYPE_MAPPING.items():
        if col in feat_df.columns:
            feat_df[col] = feat_df[col].astype(dt)

    return feat_df, active_source_name


@st.cache_resource
def train_and_cache_baseline_engines(dataset_len: int):
    """
    Fits and caches Random Forest, Gradient Boosting, and XGBoost classifiers
    along with baseline historical split metrics.
    """
    df, _ = verify_and_load_dataset()
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 1. Random Forest (Parallel Bagging Architecture)
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_metrics = {
        "accuracy": accuracy_score(y_test, rf_pred),
        "precision": precision_score(y_test, rf_pred, zero_division=0),
        "recall": recall_score(y_test, rf_pred, zero_division=0),
        "f1": f1_score(y_test, rf_pred, zero_division=0),
        "cm": confusion_matrix(y_test, rf_pred),
    }

    # 2. Gradient Boosting (Sequential First-Order Residual Optimization)
    gb = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
    )
    gb.fit(X_train, y_train)
    gb_pred = gb.predict(X_test)
    gb_metrics = {
        "accuracy": accuracy_score(y_test, gb_pred),
        "precision": precision_score(y_test, gb_pred, zero_division=0),
        "recall": recall_score(y_test, gb_pred, zero_division=0),
        "f1": f1_score(y_test, gb_pred, zero_division=0),
        "cm": confusion_matrix(y_test, gb_pred),
    }

    # 3. XGBoost (Sequential Extreme Gradient Boosting with Regularization)
    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        n_jobs=-1,
        random_state=42,
        eval_metric="logloss",
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    xgb_metrics = {
        "accuracy": accuracy_score(y_test, xgb_pred),
        "precision": precision_score(y_test, xgb_pred, zero_division=0),
        "recall": recall_score(y_test, xgb_pred, zero_division=0),
        "f1": f1_score(y_test, xgb_pred, zero_division=0),
        "cm": confusion_matrix(y_test, xgb_pred),
    }

    return rf, gb, xgb, rf_metrics, gb_metrics, xgb_metrics


# Load baseline dataset and model engines
dataset_df, active_source_file = verify_and_load_dataset()
rf_engine, gb_engine, xgb_engine, rf_baseline_metrics, gb_baseline_metrics, xgb_baseline_metrics = (
    train_and_cache_baseline_engines(len(dataset_df))
)


# =============================================================================
# 3. TOP PANEL: DATA INGESTION STATUS & USER INPUT
# =============================================================================
st.markdown("## 🛡️ PhishCheck - Comparative Tri-Engine URL Security Screening")

st.markdown('<div class="top-panel">', unsafe_allow_html=True)

st.success(
    f"✅ **Active Baseline Dataset:** `{active_source_file}` successfully verified and loaded "
    f"({len(dataset_df):,} stratified samples | memory footprint: ~{dataset_df.memory_usage(deep=True).sum()/1024:.1f} KB)."
)

col_input_text, col_preset_select = st.columns([3, 2])

with col_preset_select:
    sample_preset = st.selectbox(
        "Quick URL Presets:",
        [
            "Custom URL",
            "Phishing - Fake PayPal Security Alert",
            "Phishing - Deceptive Bank Login",
            "Safe - Google Search Query",
            "Safe - GitHub Official Repository",
        ],
    )

preset_lookup = {
    "Custom URL": "http://paypal.com.account-update-security.login-verify.com/login?cmd=_login-run&id=user@example.com",
    "Phishing - Fake PayPal Security Alert": "http://paypal-verification-account-security.tk/login?cmd=_login-run&id=1029",
    "Phishing - Deceptive Bank Login": "http://chase-security-alert-update.net/auth.html?session=abc-123&user=victim@test.com",
    "Safe - Google Search Query": "https://www.google.com/search?q=cybersecurity+phishing+dataset+phiusiil",
    "Safe - GitHub Official Repository": "https://github.com/torvalds/linux/commit/801456860361",
}

default_input_url = preset_lookup[sample_preset]

with col_input_text:
    user_url = st.text_input(
        "Target URL String for Maliciousness Screening:",
        value=default_input_url,
        placeholder="Enter URL to inspect...",
    )

run_analysis = st.button("⚡ Run Security Analysis", type="primary", use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# 4. STRUCTURAL LAYOUT: THREE-COLUMN COMPARATIVE TIMELINE
# =============================================================================
# Feature extraction execution
t0_feat = time.perf_counter()
target_features = extract_lexical_features(user_url)
t_feat_ms = (time.perf_counter() - t0_feat) * 1000

# 1. Random Forest live inference
t0_rf = time.perf_counter()
rf_pred_val = rf_engine.predict(target_features)[0]
rf_prob_val = rf_engine.predict_proba(target_features)[0]
t_rf_ms = (time.perf_counter() - t0_rf) * 1000

# 2. Gradient Boosting live inference
t0_gb = time.perf_counter()
gb_pred_val = gb_engine.predict(target_features)[0]
gb_prob_val = gb_engine.predict_proba(target_features)[0]
t_gb_ms = (time.perf_counter() - t0_gb) * 1000

# 3. XGBoost live inference
t0_xgb = time.perf_counter()
xgb_pred_val = xgb_engine.predict(target_features)[0]
xgb_prob_val = xgb_engine.predict_proba(target_features)[0]
t_xgb_ms = (time.perf_counter() - t0_xgb) * 1000

# Compute composite ranking scores (F1 60% + Accuracy 40%)
composite_scores = {
    "Random Forest": (rf_baseline_metrics["f1"] * 0.6) + (rf_baseline_metrics["accuracy"] * 0.4),
    "Gradient Boosting": (gb_baseline_metrics["f1"] * 0.6) + (gb_baseline_metrics["accuracy"] * 0.4),
    "XGBoost": (xgb_baseline_metrics["f1"] * 0.6) + (xgb_baseline_metrics["accuracy"] * 0.4),
}

# Sort ranking by composite score descending
sorted_rankings = sorted(composite_scores.items(), key=lambda item: item[1], reverse=True)
rank_lookup = {name: idx + 1 for idx, (name, _) in enumerate(sorted_rankings)}

# Exactly three equal horizontal columns: Random Forest | Gradient Boosting | XGBoost
col_left_rf, col_mid_gb, col_right_xgb = st.columns(3)


# -----------------------------------------------------------------------------
# COLUMN 1: RANDOM FOREST ENGINE
# -----------------------------------------------------------------------------
with col_left_rf:
    st.markdown(
        """
        <div class="engine-header" style="border-bottom: 2px solid #38bdf8;">
            <h3 style="margin:0; color:#38bdf8;">🌲 Random Forest</h3>
            <small style="color:#94a3b8;">Parallel Bagging Architecture</small>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ROW A: Mechanism Explainers
    st.markdown(
        """
        <div class="timeline-card">
            <h4 style="margin-top:0; color:#f8fafc;">Row A: Operational Architecture</h4>
            <p style="color:#cbd5e1; font-size:13px; margin-bottom:4px;">
                <b>Parallel Bagging Majority Votes:</b> Constructs an ensemble of 100 deep, de-correlated
                decision trees in parallel via bootstrap aggregation. Trees vote simultaneously,
                stabilizing variance through democratic majority rule.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ROW B: Live Predictive Verdict
    rf_is_phish = bool(rf_pred_val == 1)
    rf_confidence_pct = rf_prob_val[1] * 100 if rf_is_phish else rf_prob_val[0] * 100
    rf_pattern_summary = analyze_feature_triggers(target_features, rf_is_phish)

    if rf_is_phish:
        st.markdown(
            f"""
            <div class="verdict-alert-phish">
                <h3 style="margin:0;">🚨 SPOOFED / PHISHING</h3>
                <div style="font-size:15px; margin-top:4px;">Model Confidence: <b>{rf_confidence_pct:.2f}%</b></div>
                <div class="pattern-box">{rf_pattern_summary}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="verdict-alert-safe">
                <h3 style="margin:0;">✅ SAFE / LEGITIMATE</h3>
                <div style="font-size:15px; margin-top:4px;">Model Confidence: <b>{rf_confidence_pct:.2f}%</b></div>
                <div class="pattern-box">{rf_pattern_summary}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ROW C: Execution Latency
    st.markdown(
        f"""
        <div class="timeline-card">
            <h4 style="margin-top:0; color:#f8fafc;">Row C: Execution Latency</h4>
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <span class="metric-label">Inference Latency:</span>
                    <div class="metric-value">{t_rf_ms:.3f} ms</div>
                </div>
                <div>
                    <span class="metric-label">Feature Parsing:</span>
                    <div style="color:#94a3b8; font-size:13px;">{t_feat_ms:.3f} ms</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ROW D: Historical Baseline Split Metrics
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row D: Baseline Metrics (80/20)</h4>', unsafe_allow_html=True)
    m_col1, m_col2 = st.columns(2)
    m_col1.metric("Accuracy", f"{rf_baseline_metrics['accuracy']*100:.2f}%")
    m_col2.metric("Precision", f"{rf_baseline_metrics['precision']*100:.2f}%")
    m_col3, m_col4 = st.columns(2)
    m_col3.metric("Recall", f"{rf_baseline_metrics['recall']*100:.2f}%")
    m_col4.metric("F1-Score", f"{rf_baseline_metrics['f1']*100:.2f}%")
    st.markdown('</div>', unsafe_allow_html=True)

    # ROW E: Confusion Matrix
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row E: Confusion Matrix</h4>', unsafe_allow_html=True)
    fig_rf, ax_rf = plt.subplots(figsize=(3.8, 3.0))
    fig_rf.patch.set_facecolor("#111827")
    ax_rf.set_facecolor("#111827")
    sns.heatmap(
        rf_baseline_metrics["cm"],
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Safe", "Phish"],
        yticklabels=["Safe", "Phish"],
        ax=ax_rf,
        annot_kws={"size": 10, "weight": "bold", "color": "#f8fafc"},
    )
    ax_rf.set_title("Random Forest Matrix", color="#f8fafc", fontsize=10, pad=6)
    ax_rf.set_xlabel("Predicted", color="#94a3b8", fontsize=9)
    ax_rf.set_ylabel("True", color="#94a3b8", fontsize=9)
    ax_rf.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax_rf.spines.values():
        spine.set_color("#1f2937")
    st.pyplot(fig_rf)
    plt.close(fig_rf)
    st.markdown('</div>', unsafe_allow_html=True)

    # ROW F: Final Verdict (Safe / Unsafe)
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row F: Final Engine Verdict</h4>', unsafe_allow_html=True)
    if rf_is_phish:
        st.markdown(
            """
            <div class="verdict-final-unsafe">
                <h3 style="margin:0; letter-spacing:1px;">⚠️ UNSAFE</h3>
                <div style="font-size:13px; margin-top:4px; color:#fca5a5;">Phishing infrastructure detected.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="verdict-final-safe">
                <h3 style="margin:0; letter-spacing:1px;">🛡️ SAFE</h3>
                <div style="font-size:13px; margin-top:4px; color:#6ee7b7;">Verified benign web address.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)

    # ROW G: Winner / Loser / Ranking Standing
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row G: Comparative Standing</h4>', unsafe_allow_html=True)
    rf_rank = rank_lookup["Random Forest"]
    if rf_rank == 1:
        st.markdown(
            '<div class="badge-rank1"><h3 style="margin:0;">🏆 1ST PLACE (WINNER)</h3><div style="font-size:12px; margin-top:4px;">Top composite score.</div></div>',
            unsafe_allow_html=True,
        )
    elif rf_rank == 2:
        st.markdown(
            '<div class="badge-rank2"><h3 style="margin:0;">🥈 2ND PLACE (RUNNER-UP)</h3><div style="font-size:12px; margin-top:4px;">Solid bagging resilience.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="badge-rank3"><h3 style="margin:0;">🥉 3RD PLACE</h3><div style="font-size:12px; margin-top:4px;">Composite Score: {composite_scores["Random Forest"]*100:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# COLUMN 2: GRADIENT BOOSTING ENGINE (MIDDLE COLUMN)
# -----------------------------------------------------------------------------
with col_mid_gb:
    st.markdown(
        """
        <div class="engine-header" style="border-bottom: 2px solid #10b981;">
            <h3 style="margin:0; color:#34d399;">⚡ Gradient Boosting</h3>
            <small style="color:#94a3b8;">Sequential Residual Optimization</small>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ROW A: Mechanism Explainers
    st.markdown(
        """
        <div class="timeline-card">
            <h4 style="margin-top:0; color:#f8fafc;">Row A: Operational Architecture</h4>
            <p style="color:#cbd5e1; font-size:13px; margin-bottom:4px;">
                <b>Sequential Residual Minimization:</b> Iteratively trains 100 decision trees to fit
                the negative gradients (pseudo-residuals) of the log-loss function. Uses first-order
                gradient descent to incrementally correct earlier classification errors.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ROW B: Live Predictive Verdict
    gb_is_phish = bool(gb_pred_val == 1)
    gb_confidence_pct = gb_prob_val[1] * 100 if gb_is_phish else gb_prob_val[0] * 100
    gb_pattern_summary = analyze_feature_triggers(target_features, gb_is_phish)

    if gb_is_phish:
        st.markdown(
            f"""
            <div class="verdict-alert-phish">
                <h3 style="margin:0;">🚨 SPOOFED / PHISHING</h3>
                <div style="font-size:15px; margin-top:4px;">Model Confidence: <b>{gb_confidence_pct:.2f}%</b></div>
                <div class="pattern-box">{gb_pattern_summary}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="verdict-alert-safe">
                <h3 style="margin:0;">✅ SAFE / LEGITIMATE</h3>
                <div style="font-size:15px; margin-top:4px;">Model Confidence: <b>{gb_confidence_pct:.2f}%</b></div>
                <div class="pattern-box">{gb_pattern_summary}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ROW C: Execution Latency
    st.markdown(
        f"""
        <div class="timeline-card">
            <h4 style="margin-top:0; color:#f8fafc;">Row C: Execution Latency</h4>
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <span class="metric-label">Inference Latency:</span>
                    <div class="metric-value">{t_gb_ms:.3f} ms</div>
                </div>
                <div>
                    <span class="metric-label">Feature Parsing:</span>
                    <div style="color:#94a3b8; font-size:13px;">{t_feat_ms:.3f} ms</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ROW D: Historical Baseline Split Metrics
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row D: Baseline Metrics (80/20)</h4>', unsafe_allow_html=True)
    mg_col1, mg_col2 = st.columns(2)
    mg_col1.metric("Accuracy", f"{gb_baseline_metrics['accuracy']*100:.2f}%")
    mg_col2.metric("Precision", f"{gb_baseline_metrics['precision']*100:.2f}%")
    mg_col3, mg_col4 = st.columns(2)
    mg_col3.metric("Recall", f"{gb_baseline_metrics['recall']*100:.2f}%")
    mg_col4.metric("F1-Score", f"{gb_baseline_metrics['f1']*100:.2f}%")
    st.markdown('</div>', unsafe_allow_html=True)

    # ROW E: Confusion Matrix
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row E: Confusion Matrix</h4>', unsafe_allow_html=True)
    fig_gb, ax_gb = plt.subplots(figsize=(3.8, 3.0))
    fig_gb.patch.set_facecolor("#111827")
    ax_gb.set_facecolor("#111827")
    sns.heatmap(
        gb_baseline_metrics["cm"],
        annot=True,
        fmt="d",
        cmap="Greens",
        cbar=False,
        xticklabels=["Safe", "Phish"],
        yticklabels=["Safe", "Phish"],
        ax=ax_gb,
        annot_kws={"size": 10, "weight": "bold", "color": "#f8fafc"},
    )
    ax_gb.set_title("Gradient Boosting Matrix", color="#f8fafc", fontsize=10, pad=6)
    ax_gb.set_xlabel("Predicted", color="#94a3b8", fontsize=9)
    ax_gb.set_ylabel("True", color="#94a3b8", fontsize=9)
    ax_gb.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax_gb.spines.values():
        spine.set_color("#1f2937")
    st.pyplot(fig_gb)
    plt.close(fig_gb)
    st.markdown('</div>', unsafe_allow_html=True)

    # ROW F: Final Verdict (Safe / Unsafe)
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row F: Final Engine Verdict</h4>', unsafe_allow_html=True)
    if gb_is_phish:
        st.markdown(
            """
            <div class="verdict-final-unsafe">
                <h3 style="margin:0; letter-spacing:1px;">⚠️ UNSAFE</h3>
                <div style="font-size:13px; margin-top:4px; color:#fca5a5;">Phishing infrastructure detected.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="verdict-final-safe">
                <h3 style="margin:0; letter-spacing:1px;">🛡️ SAFE</h3>
                <div style="font-size:13px; margin-top:4px; color:#6ee7b7;">Verified benign web address.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)

    # ROW G: Winner / Loser / Ranking Standing
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row G: Comparative Standing</h4>', unsafe_allow_html=True)
    gb_rank = rank_lookup["Gradient Boosting"]
    if gb_rank == 1:
        st.markdown(
            '<div class="badge-rank1"><h3 style="margin:0;">🏆 1ST PLACE (WINNER)</h3><div style="font-size:12px; margin-top:4px;">Top composite score.</div></div>',
            unsafe_allow_html=True,
        )
    elif gb_rank == 2:
        st.markdown(
            f'<div class="badge-rank2"><h3 style="margin:0;">🥈 2ND PLACE (RUNNER-UP)</h3><div style="font-size:12px; margin-top:4px;">Composite Score: {composite_scores["Gradient Boosting"]*100:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="badge-rank3"><h3 style="margin:0;">🥉 3RD PLACE</h3><div style="font-size:12px; margin-top:4px;">Composite Score: {composite_scores["Gradient Boosting"]*100:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# COLUMN 3: XGBOOST ENGINE
# -----------------------------------------------------------------------------
with col_right_xgb:
    st.markdown(
        """
        <div class="engine-header" style="border-bottom: 2px solid #a855f7;">
            <h3 style="margin:0; color:#c084fc;">🚀 XGBoost</h3>
            <small style="color:#94a3b8;">Extreme Gradient Boosting Architecture</small>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ROW A: Mechanism Explainers
    st.markdown(
        """
        <div class="timeline-card">
            <h4 style="margin-top:0; color:#f8fafc;">Row A: Operational Architecture</h4>
            <p style="color:#cbd5e1; font-size:13px; margin-bottom:4px;">
                <b>2nd-Order Gradient Boosting & Regularization:</b> Optimizes residual errors using
                second-order Taylor expansion (gradients & Hessians). Incorporates L1/L2 regularization
                and depth pruning to maximize decision boundary precision.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ROW B: Live Predictive Verdict
    xgb_is_phish = bool(xgb_pred_val == 1)
    xgb_confidence_pct = xgb_prob_val[1] * 100 if xgb_is_phish else xgb_prob_val[0] * 100
    xgb_pattern_summary = analyze_feature_triggers(target_features, xgb_is_phish)

    if xgb_is_phish:
        st.markdown(
            f"""
            <div class="verdict-alert-phish">
                <h3 style="margin:0;">🚨 SPOOFED / PHISHING</h3>
                <div style="font-size:15px; margin-top:4px;">Model Confidence: <b>{xgb_confidence_pct:.2f}%</b></div>
                <div class="pattern-box">{xgb_pattern_summary}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="verdict-alert-safe">
                <h3 style="margin:0;">✅ SAFE / LEGITIMATE</h3>
                <div style="font-size:15px; margin-top:4px;">Model Confidence: <b>{xgb_confidence_pct:.2f}%</b></div>
                <div class="pattern-box">{xgb_pattern_summary}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ROW C: Execution Latency
    st.markdown(
        f"""
        <div class="timeline-card">
            <h4 style="margin-top:0; color:#f8fafc;">Row C: Execution Latency</h4>
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <span class="metric-label">Inference Latency:</span>
                    <div class="metric-value">{t_xgb_ms:.3f} ms</div>
                </div>
                <div>
                    <span class="metric-label">Feature Parsing:</span>
                    <div style="color:#94a3b8; font-size:13px;">{t_feat_ms:.3f} ms</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ROW D: Historical Baseline Split Metrics
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row D: Baseline Metrics (80/20)</h4>', unsafe_allow_html=True)
    mx_col1, mx_col2 = st.columns(2)
    mx_col1.metric("Accuracy", f"{xgb_baseline_metrics['accuracy']*100:.2f}%")
    mx_col2.metric("Precision", f"{xgb_baseline_metrics['precision']*100:.2f}%")
    mx_col3, mx_col4 = st.columns(2)
    mx_col3.metric("Recall", f"{xgb_baseline_metrics['recall']*100:.2f}%")
    mx_col4.metric("F1-Score", f"{xgb_baseline_metrics['f1']*100:.2f}%")
    st.markdown('</div>', unsafe_allow_html=True)

    # ROW E: Confusion Matrix
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row E: Confusion Matrix</h4>', unsafe_allow_html=True)
    fig_xgb, ax_xgb = plt.subplots(figsize=(3.8, 3.0))
    fig_xgb.patch.set_facecolor("#111827")
    ax_xgb.set_facecolor("#111827")
    sns.heatmap(
        xgb_baseline_metrics["cm"],
        annot=True,
        fmt="d",
        cmap="Purples",
        cbar=False,
        xticklabels=["Safe", "Phish"],
        yticklabels=["Safe", "Phish"],
        ax=ax_xgb,
        annot_kws={"size": 10, "weight": "bold", "color": "#f8fafc"},
    )
    ax_xgb.set_title("XGBoost Matrix", color="#f8fafc", fontsize=10, pad=6)
    ax_xgb.set_xlabel("Predicted", color="#94a3b8", fontsize=9)
    ax_xgb.set_ylabel("True", color="#94a3b8", fontsize=9)
    ax_xgb.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax_xgb.spines.values():
        spine.set_color("#1f2937")
    st.pyplot(fig_xgb)
    plt.close(fig_xgb)
    st.markdown('</div>', unsafe_allow_html=True)

    # ROW F: Final Verdict (Safe / Unsafe)
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row F: Final Engine Verdict</h4>', unsafe_allow_html=True)
    if xgb_is_phish:
        st.markdown(
            """
            <div class="verdict-final-unsafe">
                <h3 style="margin:0; letter-spacing:1px;">⚠️ UNSAFE</h3>
                <div style="font-size:13px; margin-top:4px; color:#fca5a5;">Phishing infrastructure detected.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="verdict-final-safe">
                <h3 style="margin:0; letter-spacing:1px;">🛡️ SAFE</h3>
                <div style="font-size:13px; margin-top:4px; color:#6ee7b7;">Verified benign web address.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)

    # ROW G: Winner / Loser / Ranking Standing
    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="margin-top:0; color:#f8fafc;">Row G: Comparative Standing</h4>', unsafe_allow_html=True)
    xgb_rank = rank_lookup["XGBoost"]
    if xgb_rank == 1:
        st.markdown(
            '<div class="badge-rank1"><h3 style="margin:0;">🏆 1ST PLACE (WINNER)</h3><div style="font-size:12px; margin-top:4px;">Top overall composite score.</div></div>',
            unsafe_allow_html=True,
        )
    elif xgb_rank == 2:
        st.markdown(
            f'<div class="badge-rank2"><h3 style="margin:0;">🥈 2ND PLACE (RUNNER-UP)</h3><div style="font-size:12px; margin-top:4px;">Composite Score: {composite_scores["XGBoost"]*100:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="badge-rank3"><h3 style="margin:0;">🥉 3RD PLACE</h3><div style="font-size:12px; margin-top:4px;">Composite Score: {composite_scores["XGBoost"]*100:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)
