"""Streamlit dashboard for California housing regression model."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from typing import Dict, Optional

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src.features import augment_features

st.set_page_config(
    page_title="California Housing Dashboard",
    layout="wide",
    page_icon="🏡",
    initial_sidebar_state="expanded",
)

ARTIFACTS_DIR = Path("artifacts")
RAW_COLUMNS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "ocean_proximity",
]
OCEAN_CHOICES = ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]
CUSTOM_CSS = """
<style>
/* Global background */
.stApp {
    background: radial-gradient(circle at top, #0f172a, #04060f);
    color: #f8fafc;
}
.hero {
    padding: 1.8rem;
    border-radius: 22px;
    background: linear-gradient(135deg, rgba(56,189,248,0.8), rgba(59,130,246,0.85));
    color: #fdfdfd;
    margin-bottom: 1.4rem;
    box-shadow: 0 20px 45px rgba(0,0,0,0.35);
}
.hero h2 {
    margin-bottom: 0.4rem;
}
.metric-card {
    border-radius: 22px;
    padding: 1.1rem 1.4rem;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.25);
    box-shadow: 0 18px 40px rgba(2, 6, 23, 0.55);
}
.metric-card p {
    margin: 0;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #94a3b8;
}
.metric-card h2 {
    margin: 0.35rem 0 0;
    font-size: 2rem;
    color: #f8fafc;
}
.metric-row {
    display: flex;
    gap: 1.2rem;
    margin-bottom: 1.2rem;
}
.metric-chip {
    flex: 1;
    background: rgba(15, 23, 42, 0.8);
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.2);
    padding: 0.85rem 1.3rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    color: #f8fafc;
    box-shadow: 0 14px 32px rgba(3, 7, 18, 0.45);
}
.metric-chip span {
    font-size: 0.9rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94a3b8;
}
.metric-chip strong {
    font-size: 1.4rem;
    font-weight: 600;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 0.75rem;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.55rem 1.2rem;
    border-radius: 0;
    background: transparent;
    border-bottom: 2px solid transparent;
    color: #94a3b8;
}
.stTabs [aria-selected="true"] {
    color: #f8fafc !important;
    border-bottom: 2px solid #38bdf8;
    background: transparent;
}
.stExpander {
    background: rgba(15, 23, 42, 0.65);
    border-radius: 16px;
}
.stExpander p, .stExpander pre {
    color: #cbd5f5;
}
.landing-card {
    padding: 2.2rem;
    border-radius: 28px;
    background: linear-gradient(135deg, rgba(15, 23, 43, 0.95), rgba(4, 6, 15, 0.9));
    border: 1px solid rgba(56, 189, 248, 0.4);
    box-shadow: 0 35px 65px rgba(2, 6, 23, 0.6);
    margin: 2rem 0;
    text-align: center;
    color: #f8fafc;
}
.landing-card h1 {
    font-size: 2.5rem;
    margin-bottom: 0.6rem;
}
.landing-card p {
    font-size: 1.1rem;
    color: #cbd5f5;
}
.sidebar .stButton>button {
    width: 100%;
    border-radius: 999px;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(2,6,23,0.98));
}
[data-testid="stSidebar"] * {
    color: #f1f5f9 !important;
}
[data-testid="collapsedControl"] {
    opacity: 1 !important;
    background: rgba(15, 23, 42, 0.9) !important;
    color: #f8fafc !important;
    border-radius: 999px !important;
    border: 1px solid rgba(148, 163, 184, 0.4) !important;
    position: fixed !important;
    top: 16px !important;
    left: 16px !important;
    z-index: 9999 !important;
    transform: translateX(0) !important;
    visibility: visible !important;
}
[data-testid="collapsedControl"] svg {
    fill: #f8fafc !important;
    stroke: #f8fafc !important;
}
.landing-hero {
    position: relative;
    overflow: hidden;
    padding: 3rem;
    border-radius: 32px;
    background: linear-gradient(120deg, rgba(59,130,246,0.85), rgba(14,165,233,0.75));
    box-shadow: 0 40px 80px rgba(15, 23, 42, 0.5);
    margin-bottom: 1.5rem;
}
.landing-hero::after {
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(circle at 20% 20%, rgba(255,255,255,0.4), transparent 55%);
    opacity: 0.4;
}
.landing-hero h1 {
    position: relative;
    font-size: 2.8rem;
    margin-bottom: 0.4rem;
    z-index: 2;
}
.landing-hero p {
    position: relative;
    z-index: 2;
    font-size: 1.1rem;
}
.landing-stats {
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
    margin-bottom: 1.5rem;
}
.stat-card {
    flex: 1;
    min-width: 180px;
    padding: 1rem 1.3rem;
    border-radius: 18px;
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(148, 163, 184, 0.25);
    box-shadow: 0 20px 45px rgba(2, 6, 23, 0.55);
}
.stat-card span {
    text-transform: uppercase;
    letter-spacing: 0.15em;
    font-size: 0.8rem;
    color: #94a3b8;
}
.stat-card strong {
    display: block;
    margin-top: 0.35rem;
    font-size: 1.9rem;
    color: #f8fafc;
}
.highlight-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 1.2rem;
    margin-bottom: 1.5rem;
}
.highlight-card {
    padding: 1.5rem;
    border-radius: 24px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(59,130,246,0.25);
    box-shadow: 0 18px 40px rgba(2, 6, 23, 0.5);
}
.highlight-card h3 {
    margin: 0.4rem 0;
    color: #e0f2fe;
}
.highlight-card p {
    margin: 0;
    color: #cbd5f5;
}
.timeline-landing {
    border-left: 2px solid rgba(56, 189, 248, 0.5);
    padding-left: 1.5rem;
    margin-bottom: 1.5rem;
}
.timeline-landing .timeline-item {
    position: relative;
    margin-bottom: 1rem;
}
.timeline-landing .timeline-item::before {
    content: "";
    position: absolute;
    left: -1.75rem;
    top: 0.5rem;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: #38bdf8;
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.9);
}
.cta-band {
    padding: 1.3rem;
    border-radius: 24px;
    background: rgba(14, 165, 233, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.4);
    text-align: center;
}
.cta-band button {
    margin-top: 1rem;
}
.orbitals {
    position: absolute;
    inset: 0;
    pointer-events: none;
}
.orbitals span {
    position: absolute;
    width: 140px;
    height: 140px;
    border-radius: 50%;
    border: 1px solid rgba(255,255,255,0.2);
    animation: floaty 12s linear infinite;
}
.orbitals span:nth-child(2) {
    top: 20%;
    right: 10%;
    animation-duration: 16s;
}
.orbitals span:nth-child(3) {
    bottom: 10%;
    left: 15%;
    animation-duration: 20s;
}
@keyframes floaty {
    0% { transform: scale(1) rotate(0deg); opacity: 0.5; }
    50% { transform: scale(1.05) rotate(180deg); opacity: 0.8; }
    100% { transform: scale(1) rotate(360deg); opacity: 0.5; }
}
</style>
"""


def latest(directory: Path, prefix: str) -> Optional[Path]:
    """Return the newest artifact in `directory` with the given prefix."""
    if not directory.exists():
        return None
    candidates = sorted(
        directory.glob(f"{prefix}*"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return candidates[0] if candidates else None


def load_pipeline() -> Optional[object]:
    model_path = latest(ARTIFACTS_DIR, "model-")
    if model_path is None:
        return None
    return joblib.load(model_path)


def load_metrics() -> tuple[Dict[str, float], Optional[Path]]:
    metrics_path = latest(ARTIFACTS_DIR, "metrics-")
    if metrics_path is None:
        return {}, None
    return json.loads(metrics_path.read_text()), metrics_path


def load_feature_importance(limit: int = 15) -> pd.DataFrame:
    fi_path = ARTIFACTS_DIR / "feature_importance.csv"
    if not fi_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(fi_path)
    return df.head(limit)


def load_report() -> Optional[str]:
    report_path = ARTIFACTS_DIR / "report.txt"
    if not report_path.exists():
        return None
    return report_path.read_text()


def load_dataset_shape() -> Optional[tuple[int, int]]:
    data_path = Path("data/processed_housing.csv")
    if not data_path.exists():
        return None
    df = pd.read_csv(data_path)
    return df.shape


def validate_inputs(data: Dict[str, float]) -> Optional[str]:
    numeric_fields = [
        "housing_median_age",
        "total_rooms",
        "total_bedrooms",
        "population",
        "households",
        "median_income",
    ]
    for key in numeric_fields:
        value = data[key]
        if value < 0:
            return f"{key.replace('_', ' ').title()} must be non-negative"
    return None


def predict_single(pipeline, payload: Dict[str, float]) -> float:
    row = pd.DataFrame([payload], columns=RAW_COLUMNS)
    augmented = augment_features(row)
    prediction = float(pipeline.predict(augmented)[0])
    return prediction


def predict_batch(pipeline, uploaded_file) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:  # pragma: no cover - streamlit UX
        st.error(f"Failed to read CSV: {exc}")
        return None

    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        st.error(
            "Uploaded CSV missing columns: " + ", ".join(sorted(missing))
        )
        return None

    augmented = augment_features(df[RAW_COLUMNS])
    preds = pipeline.predict(augmented)
    scored = df.copy()
    scored["predicted_price"] = preds
    return scored


def metrics_tab(metrics: Dict[str, float], fi_df: pd.DataFrame, report_text: Optional[str]) -> None:
    st.subheader("Performance Metrics")
    if not metrics:
        st.info("No metrics found. Run `python main.py` to generate artifacts.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("RMSE", f"{metrics.get('rmse', float('nan')):,.2f}")
        c2.metric("MAE", f"{metrics.get('mae', float('nan')):,.2f}")
        c3.metric("R²", f"{metrics.get('r2', float('nan')):.3f}")
        c4.metric("CV RMSE Mean", f"{metrics.get('cv_rmse_mean', float('nan')):,.2f}")
        c5.metric("CV RMSE Std", f"{metrics.get('cv_rmse_std', float('nan')):,.2f}")

    st.subheader("Feature Importance (Top 15)")
    if fi_df.empty:
        st.info("feature_importance.csv missing. Run `python main.py` to refresh artifacts.")
    else:
        chart = (
            alt.Chart(fi_df)
            .mark_bar()
            .encode(
                x=alt.X("importance", title="Permutation Importance"),
                y=alt.Y("feature", sort="-x", title="Feature"),
                tooltip=["feature", alt.Tooltip("importance", format=".4f")],
            )
            .properties(height=500)
        )
        st.altair_chart(chart, use_container_width=True)

    st.subheader("Model Report")
    if report_text is None:
        st.info("report.txt missing. Run `python main.py` to create it.")
    else:
        with st.expander("Show report.txt"):
            st.text(report_text)


def render_hero_section(model_name: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h2>California Housing – Model Dashboard</h2>
            <p>Monitor performance and generate live predictions using <strong>{model_name}</strong>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_quick_glance(rows: Optional[int], cols: Optional[int], metrics: Dict[str, float]) -> None:
    row_text = f"{rows:,}" if isinstance(rows, (int, float)) else "?"
    col_text = f"{cols}" if isinstance(cols, (int, float)) else "?"
    rmse_text = (
        f"{metrics.get('rmse', float('nan')):,.0f}" if metrics and "rmse" in metrics else "?"
    )
    st.markdown(
        f"""
        <div class='metric-row'>
            <div class='metric-chip'><span>Total rows</span><strong>{row_text}</strong></div>
            <div class='metric-chip'><span>Features</span><strong>{col_text}</strong></div>
            <div class='metric-chip'><span>Latest RMSE ($)</span><strong>{rmse_text}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_landing_page(model_name: str, rows: Optional[int], cols: Optional[int], metrics: Dict[str, float]) -> None:
    row_text = f"{rows:,}" if isinstance(rows, (int, float)) else "?"
    col_text = f"{cols}" if isinstance(cols, (int, float)) else "?"
    rmse_text = f"{metrics.get('rmse', float('nan')):,.0f}" if metrics else "?"
    st.markdown(
        f"""
        <section class="landing-hero">
            <div class="orbitals">
                <span></span><span></span><span></span>
            </div>
            <h1>California Housing Intelligence</h1>
            <p>Evaluate market signals, craft simulations, and deploy explainable AI with a single click experience.</p>
            <div class="landing-stats">
                <div class="stat-card"><span>Dataset rows</span><strong>{row_text}</strong></div>
                <div class="stat-card"><span>Features</span><strong>{col_text}</strong></div>
                <div class="stat-card"><span>RMSE ($)</span><strong>{rmse_text}</strong></div>
            </div>
            <p><strong>Latest model:</strong> {model_name}</p>
        </section>
        <div class="highlight-grid">
            <div class="highlight-card">
                <p>🤖 AI Core</p>
                <h3>Hybrid ensemble</h3>
                <p>Dual path pipeline toggles between Random Forest and XGBoost with automated feature crafting.</p>
            </div>
            <div class="highlight-card">
                <p>📊 Ops Ready</p>
                <h3>Artifact vault</h3>
                <p>Versioned model, metrics JSON, predictions CSV, and feature importance curated in <code>artifacts/</code>.</p>
            </div>
            <div class="highlight-card">
                <p>⚡ Fast Iteration</p>
                <h3>Mode selector</h3>
                <p>Switch between fast sampling for demos or full fidelity training for boardroom-ready reports.</p>
            </div>
        </div>
        <div class="timeline-landing">
            <div class="timeline-item">
                <h4>01 · Data Pulse</h4>
                <p>Cleaned census data enriched with coastal, demographic, and geospatial signals.</p>
            </div>
            <div class="timeline-item">
                <h4>02 · Modeling Engine</h4>
                <p>Cross-validated pipelines log every metric, ensuring drift visibility and governance.</p>
            </div>
            <div class="timeline-item">
                <h4>03 · Insight Studio</h4>
                <p>Predict, batch score and explain – all inside the dashboard.</p>
            </div>
        </div>
        <div class="cta-band">
            <p>Ready to explore? Launch the dashboard to start simulating scenarios.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(rows: Optional[int], cols: Optional[int]) -> None:
    st.sidebar.markdown("### 🧭 Navigation")
    if st.sidebar.button("🏠 Home"):
        st.session_state["show_dashboard"] = False
        st.rerun()
    st.sidebar.markdown("---")

    st.sidebar.markdown("### ⚙️ Quick actions")
    st.sidebar.markdown(
        "- `bash bootstrap.sh` → setup & fast training\n"
        "- `bash run_dashboard.sh` → launch UI\n"
        "- `python main.py --full` → full accuracy run"
    )
    st.sidebar.markdown("---")

    st.sidebar.markdown("### 📊 Dataset snapshot")
    row_text = f"{rows:,}" if isinstance(rows, (int, float)) else "?"
    col_text = f"{cols}" if isinstance(cols, (int, float)) else "?"
    st.sidebar.metric("Rows", row_text)
    st.sidebar.metric("Features", col_text)
    st.sidebar.markdown("---")

    st.sidebar.markdown("### 📁 Artifacts folder")
    st.sidebar.code(str(ARTIFACTS_DIR.resolve()), language="text")


@st.dialog("Prediction ready", width="small")
def prediction_dialog(pred_value: float) -> None:
    st.markdown(
        f"""
        <div style="text-align:center;">
            <p>Estimated Median House Value</p>
            <p style="font-size:2.4rem;font-weight:700;color:#38bdf8;">${pred_value:,.0f}</p>
            <p>The model just computed this value using the inputs you provided.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("✕ Close", key="close-prediction-modal"):
        st.session_state["prediction_modal_open"] = False
        st.session_state["prediction_value"] = None
        st.rerun()


def render_prediction_modal() -> None:
    if (
        st.session_state.get("prediction_modal_open")
        and st.session_state.get("prediction_value") is not None
    ):
        prediction_dialog(float(st.session_state["prediction_value"]))


def build_app() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    pipeline = load_pipeline()
    metrics, metrics_path = load_metrics()
    fi_df = load_feature_importance(limit=15)
    report_text = load_report()
    dataset_shape = load_dataset_shape()

    if pipeline is None:
        st.error("No trained model found in artifacts/. Run `python main.py` first.")
        return

    model_name = (
        metrics.get("model_name")
        if metrics and "model_name" in metrics
        else pipeline.named_steps["model"].__class__.__name__
    )
    rows, cols = dataset_shape if dataset_shape else (None, None)
    render_sidebar(rows, cols)

    if "prediction_modal_open" not in st.session_state:
        st.session_state["prediction_modal_open"] = False
    if "prediction_value" not in st.session_state:
        st.session_state["prediction_value"] = None
    render_prediction_modal()

    if not st.session_state.get("show_dashboard"):
        render_landing_page(model_name, rows, cols, metrics)
        st.markdown("<div style='text-align:center;margin-bottom:2rem;'>", unsafe_allow_html=True)
        if st.button("👉 DASHBOARD · CLICK HERE", key="enter_dashboard", use_container_width=False):
            st.session_state["show_dashboard"] = True
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        return
    render_hero_section(model_name)
    render_quick_glance(rows, cols, metrics)

    tab_predict, tab_batch, tab_metrics = st.tabs(["🔮 Predict", "📦 Batch", "📈 Metrics"])

    with tab_predict:
        st.subheader("Single Prediction")
        with st.form("prediction-form"):
            col1, col2 = st.columns(2)
            longitude = col1.number_input("Longitude", value=-122.0, format="%.5f")
            latitude = col2.number_input("Latitude", value=37.5, format="%.5f")
            housing_median_age = col1.number_input("Housing Median Age", min_value=0.0, value=30.0)
            total_rooms = col2.number_input("Total Rooms", min_value=0.0, value=2000.0)
            total_bedrooms = col1.number_input("Total Bedrooms", min_value=0.0, value=400.0)
            population = col2.number_input("Population", min_value=0.0, value=1000.0)
            households = col1.number_input("Households", min_value=0.0, value=350.0)
            median_income = col2.number_input("Median Income", min_value=0.0, value=4.0, format="%.2f")
            ocean_proximity = st.selectbox("Ocean Proximity", options=OCEAN_CHOICES, index=0)
            submitted = st.form_submit_button("Predict House Price")

        if submitted:
            payload = {
                "longitude": longitude,
                "latitude": latitude,
                "housing_median_age": housing_median_age,
                "total_rooms": total_rooms,
                "total_bedrooms": total_bedrooms,
                "population": population,
                "households": households,
                "median_income": median_income,
                "ocean_proximity": ocean_proximity,
            }
            error = validate_inputs(payload)
            if error:
                st.error(error)
            else:
                pred_value = predict_single(pipeline, payload)
                st.session_state["prediction_value"] = pred_value
                st.session_state["prediction_modal_open"] = True
                st.rerun()

    with tab_batch:
        st.subheader("Batch Scoring")
        uploaded = st.file_uploader("Upload CSV with raw feature columns", type="csv")
        if uploaded is not None:
            scored = predict_batch(pipeline, uploaded)
            if scored is not None:
                st.dataframe(scored.head())
                csv_buffer = scored.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Predictions CSV",
                    data=csv_buffer,
                    file_name="predictions.csv",
                    mime="text/csv",
                )

    with tab_metrics:
        metrics_tab(metrics, fi_df, report_text)
        if metrics_path:
            st.caption(f"Metrics source: {metrics_path}")


if __name__ == "__main__":
    if "show_dashboard" not in st.session_state:
        st.session_state["show_dashboard"] = False
    build_app()
