"""
Netflix Alt-Data Dashboard.

Streamlit views:
  1. Overview — pipeline KPIs, revenue trajectory, ablation summary
  2. Signal Monitor — ingested signals, anomaly flags
  3. Forecast View — walk-forward CV predictions vs actuals
  4. Title Tracker — per-title IMDb/Trends (when sources configured)
  5. Anomaly Log — timestamped signal spikes
"""

import json
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Netflix Alt-Data Pipeline",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ─────────────────────────────────────────────────────

st.markdown("""
<style>
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
    .metric-card {
        background: linear-gradient(135deg, #667eea33, #764ba233);
        border-radius: 12px; padding: 20px; margin: 8px 0;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .stMetric { background: transparent; }
    h1 { color: #e50914 !important; }
    .status-pass { color: #4CAF50; font-weight: bold; }
    .status-fail { color: #F44336; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ── Data loading helpers ────────────────────────────────────────

@st.cache_data(ttl=300)
def load_features():
    path = PROJECT_ROOT / "data" / "processed" / "features.parquet"
    if path.exists():
        return pd.read_parquet(path)
    csv = PROJECT_ROOT / "data" / "processed" / "features.csv"
    if csv.exists():
        return pd.read_csv(csv)
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_cv_results():
    path = PROJECT_ROOT / "results" / "cv_results.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=300)
def load_score():
    for name in ("score.json", "model_score.json"):
        path = PROJECT_ROOT / "results" / name
        if path.exists():
            with open(path) as f:
                return json.load(f)
    return {}


@st.cache_data(ttl=300)
def load_ground_truth():
    path = PROJECT_ROOT / "data" / "ground_truth" / "nflx_revenue.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_alerts():
    path = PROJECT_ROOT / "results" / "alerts.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=300)
def load_signals():
    path = PROJECT_ROOT / "data" / "raw" / "all_signals.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


# ── Sidebar ─────────────────────────────────────────────────────

st.sidebar.markdown("# 📊 Netflix Alt-Data")
st.sidebar.markdown("### Pipeline & Analysis Engine")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Overview", "📡 Signal Monitor", "📈 Forecast View",
     "🎬 Title Tracker", "⚠️ Anomaly Log"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Data Status**")
features = load_features()
gt = load_ground_truth()
cv = load_cv_results()
signals = load_signals()

if not features.empty:
    st.sidebar.success(f"✅ Features: {len(features)} quarters")
else:
    st.sidebar.error("❌ No feature data")

if not gt.empty:
    st.sidebar.success(f"✅ Ground truth: {len(gt)} quarters")

if cv:
    st.sidebar.success(f"✅ CV results available")

if not signals.empty:
    st.sidebar.success(f"✅ Signals: {len(signals):,} records")
else:
    st.sidebar.warning("⚠️ No signal data (run pipeline first)")


# ── Pages ───────────────────────────────────────────────────────

if page == "🏠 Overview":
    st.title("📊 Netflix Alternative Data Pipeline")
    st.markdown("*Quarterly revenue forecasting from public digital signals — research pipeline, not production trading.*")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        n_sources = len(signals["source"].unique()) if not signals.empty else 0
        st.metric("Live Sources", str(n_sources))
    with col2:
        st.metric("Quarters", f"{len(features)}" if not features.empty else "0")
    with col3:
        mape = cv.get("metrics", {}).get("mape_pct", 0) if cv else 0
        st.metric("Alt-Data MAPE", f"{mape:.1f}%", delta=f"{'✅' if mape <= 20 else '⚠️'}")
    with col4:
        score_data = load_score()
        total = score_data.get("total", 0)
        st.metric("Model Score", f"{total:.0f}/100")

    ablation = cv.get("ablation_summary", {}) if cv else {}
    if ablation:
        st.info(
            f"Ablation — alt-only MAPE: **{ablation.get('alt_only_mape_pct', mape):.1f}%** · "
            f"baseline: **{ablation.get('baseline_mape_pct', 'n/a')}%** · "
            f"full model: **{ablation.get('full_mape_pct', 'n/a')}%**"
        )

    metrics_path = PROJECT_ROOT / "results" / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            published = json.load(f)
        limitations = published.get("limitations", [])
        if limitations:
            st.subheader("Known limitations")
            for note in limitations:
                st.caption(f"• {note}")

    coverage = cv.get("feature_coverage", {}) if cv else {}
    if coverage:
        st.caption(
            f"Alt-data coverage: {coverage.get('quarters_with_any_alt_signal', 0)}/"
            f"{coverage.get('total_quarters', 0)} quarters with non-zero signals"
        )

    st.markdown("---")

    # Revenue chart
    if not gt.empty:
        st.subheader("Netflix Revenue Trajectory")
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=gt["quarter"], y=gt["revenue_usd_m"],
            mode="lines+markers", name="Revenue (USD M)",
            line=dict(color="#e50914", width=3),
            marker=dict(size=8),
        ))

        if "net_subscriber_adds_m" in gt.columns:
            fig.add_trace(go.Bar(
                x=gt["quarter"], y=gt["net_subscriber_adds_m"],
                name="Net Sub Adds (M)", yaxis="y2",
                marker_color="rgba(100,180,255,0.6)",
            ))
            fig.update_layout(yaxis2=dict(title="Net Sub Adds (M)", overlaying="y", side="right"))

        fig.update_layout(
            height=450,
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(x=0.01, y=0.99),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Architecture diagram
    st.subheader("System Architecture")
    st.code("""
[Connectors] → [Normalization] → [Feature Store] → [Ridge + XGBoost] → [Dashboard]
     │               │                    │                  │                 │
  Free APIs      UTC + z-score      Quarterly matrix    Walk-forward CV    Live metrics
  Trends/Wiki    Entity canon       Leakage checks      Quantile CI        from results/
  Reviews/SEC    Schema drift       nflx.* + title.*    model_score.json
    """, language="text")


elif page == "📡 Signal Monitor":
    st.title("📡 Signal Monitor")
    st.markdown("*Live feed of ingested signals with anomaly highlighting.*")

    if signals.empty:
        st.warning("No signal data available. Run `python run_pipeline.py` first.")
    else:
        # Source breakdown
        st.subheader("Source Coverage")
        source_counts = signals.groupby("source").size().reset_index(name="record_count")
        source_counts = source_counts.sort_values("record_count", ascending=False)

        import plotly.express as px
        fig = px.bar(source_counts, x="source", y="record_count",
                     color="record_count", color_continuous_scale="Viridis",
                     title="Records per Data Source")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", height=350)
        st.plotly_chart(fig, use_container_width=True)

        # Anomaly detection (z-score > 2.5)
        st.subheader("Anomaly Detection (z-score > ±2.5)")
        if "value_norm" in signals.columns:
            anomalies = signals[signals["value_norm"].abs() > 2.5]
            if len(anomalies) > 0:
                st.error(f"🔴 {len(anomalies)} anomalies detected!")
                st.dataframe(
                    anomalies[["timestamp", "source", "entity", "metric_name", "value", "value_norm"]]
                    .sort_values("value_norm", key=abs, ascending=False)
                    .head(50),
                    use_container_width=True,
                )
            else:
                st.success("✅ No anomalies detected")

        # Signal timeline
        st.subheader("Signal Timeline")
        selected_source = st.selectbox("Source", signals["source"].unique())
        source_data = signals[signals["source"] == selected_source]

        selected_metric = st.selectbox("Metric", source_data["metric_name"].unique())
        metric_data = source_data[source_data["metric_name"] == selected_metric].copy()
        metric_data["timestamp"] = pd.to_datetime(metric_data["timestamp"])
        metric_data = metric_data.sort_values("timestamp")

        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=metric_data["timestamp"], y=metric_data["value"],
            mode="lines", name=selected_metric,
            line=dict(color="#64b5f6", width=2),
        ))
        if "value_norm" in metric_data.columns:
            fig.add_trace(go.Scatter(
                x=metric_data["timestamp"], y=metric_data["value_norm"],
                mode="lines", name="z-score", yaxis="y2",
                line=dict(color="#ff9800", width=1, dash="dot"),
            ))
            fig.update_layout(yaxis2=dict(title="z-score", overlaying="y", side="right"))
        fig.update_layout(
            title=f"{selected_source} — {selected_metric}",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", height=400,
        )
        st.plotly_chart(fig, use_container_width=True)


elif page == "📈 Forecast View":
    st.title("📈 Forecast View")
    st.markdown("*Forward estimates with confidence bands vs. analyst consensus.*")

    if not cv:
        st.warning("No CV results. Run the training pipeline first.")
    else:
        metrics = cv.get("metrics", {})
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("RMSE", f"${metrics.get('rmse_usd_m', 0):.0f}M")
        with col2:
            st.metric("MAE", f"${metrics.get('mae_usd_m', 0):.0f}M")
        with col3:
            st.metric("MAPE", f"{metrics.get('mape_pct', 0):.1f}%")
        with col4:
            st.metric("Dir. Accuracy", f"{metrics.get('directional_accuracy_pct', 0):.0f}%")

        # Prediction chart with confidence bands
        import plotly.graph_objects as go

        quarters = cv.get("quarters", [])
        preds = cv.get("predictions", [])
        actuals = cv.get("actuals", [])
        ci_lo = cv.get("confidence_lower")
        ci_hi = cv.get("confidence_upper")
        has_ci = (
            ci_lo is not None and ci_hi is not None
            and len(ci_lo) == len(preds) and len(ci_hi) == len(preds)
        )

        fig = go.Figure()

        if has_ci:
            fig.add_trace(go.Scatter(
                x=quarters + quarters[::-1],
                y=ci_hi + ci_lo[::-1],
                fill="toself", fillcolor="rgba(255,87,34,0.15)",
                line=dict(color="rgba(0,0,0,0)"), name="80% CI",
            ))
        else:
            st.info("Confidence bands unavailable — re-run training to regenerate quantile CIs.")

        fig.add_trace(go.Scatter(
            x=quarters, y=actuals,
            mode="lines+markers", name="Actual",
            line=dict(color="#2196F3", width=3), marker=dict(size=10),
        ))

        fig.add_trace(go.Scatter(
            x=quarters, y=preds,
            mode="lines+markers", name="Predicted",
            line=dict(color="#FF5722", width=3, dash="dash"), marker=dict(size=10, symbol="diamond"),
        ))

        target = cv.get("target", "revenue_usd_m")
        fig.update_layout(
            title=f"Walk-Forward Forecast — {target}",
            yaxis_title="USD M" if "revenue" in target else "Millions",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", height=500,
            legend=dict(x=0.01, y=0.99),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Per-fold details table
        st.subheader("Per-Fold Results")
        folds_df = pd.DataFrame(cv.get("folds", []))
        if not folds_df.empty:
            st.dataframe(folds_df, use_container_width=True)


elif page == "🎬 Title Tracker":
    st.title("🎬 Title Tracker")
    st.markdown("*Per-title engagement timeline with social/search overlays.*")

    if signals.empty:
        st.warning("No signal data. Run the pipeline first.")
    else:
        # Get title-level signals
        imdb = signals[signals["source"] == "imdb_rt"]
        trends = signals[signals["source"] == "google_trends"]

        if not imdb.empty:
            entities = sorted(imdb["entity"].unique())
            selected = st.multiselect("Select titles", entities, default=entities[:5])

            if selected:
                import plotly.graph_objects as go
                from plotly.subplots import make_subplots

                fig = make_subplots(rows=2, cols=1, subplot_titles=("IMDb Ratings", "IMDb Vote Count"),
                                    vertical_spacing=0.12)

                for title in selected:
                    title_data = imdb[imdb["entity"] == title].copy()
                    title_data["timestamp"] = pd.to_datetime(title_data["timestamp"])

                    ratings = title_data[title_data["metric_name"] == "imdb_rating"]
                    votes = title_data[title_data["metric_name"] == "imdb_votes"]

                    if not ratings.empty:
                        fig.add_trace(go.Scatter(
                            x=ratings["timestamp"], y=ratings["value"],
                            mode="lines", name=f"{title} (rating)",
                        ), row=1, col=1)

                    if not votes.empty:
                        fig.add_trace(go.Scatter(
                            x=votes["timestamp"], y=votes["value"],
                            mode="lines", name=f"{title} (votes)",
                        ), row=2, col=1)

                fig.update_layout(
                    height=700, template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=True,
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No title-level data available yet.")

        # Search trends overlay
        if not trends.empty:
            st.subheader("Google Trends — Title Search Volume")
            trend_entities = sorted(trends["entity"].unique())
            sel_trends = st.multiselect("Select keywords", trend_entities, default=trend_entities[:3])

            if sel_trends:
                import plotly.graph_objects as go
                fig = go.Figure()
                for kw in sel_trends:
                    kw_data = trends[trends["entity"] == kw].copy()
                    kw_data["timestamp"] = pd.to_datetime(kw_data["timestamp"])
                    kw_data = kw_data.sort_values("timestamp")
                    fig.add_trace(go.Scatter(
                        x=kw_data["timestamp"], y=kw_data["value"],
                        mode="lines", name=kw,
                    ))
                fig.update_layout(
                    title="Search Volume Over Time",
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", height=400,
                )
                st.plotly_chart(fig, use_container_width=True)



elif page == "⚠️ Anomaly Log":
    st.title("⚠️ Anomaly Log")
    st.markdown("*Pipeline-fired alerts + live z-score scan on cached signals.*")

    alert_payload = load_alerts()
    pipeline_alerts = alert_payload.get("alerts", [])
    summary = alert_payload.get("summary", {})

    if pipeline_alerts:
        st.subheader("Pipeline alert log")
        st.caption(
            f"{summary.get('total', len(pipeline_alerts))} events from last run "
            f"({summary.get('by_type', {})})"
        )
        st.dataframe(pd.DataFrame(pipeline_alerts), use_container_width=True)
    else:
        st.info("No pipeline alerts yet — run `python run_pipeline.py` to populate results/alerts.json.")

    st.markdown("---")

    if signals.empty:
        st.warning("No signal data. Run the pipeline first.")
    else:
        if "value_norm" in signals.columns:
            threshold = st.slider("Z-score threshold", 1.0, 5.0, 2.5, 0.1)
            anomalies = signals[signals["value_norm"].abs() > threshold].copy()

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Anomalies", len(anomalies))
            with col2:
                n_sources = anomalies["source"].nunique() if len(anomalies) > 0 else 0
                st.metric("Sources Affected", n_sources)
            with col3:
                max_z = anomalies["value_norm"].abs().max() if len(anomalies) > 0 else 0
                st.metric("Max |z-score|", f"{max_z:.2f}")

            if len(anomalies) > 0:
                anomalies["timestamp"] = pd.to_datetime(anomalies["timestamp"])
                anomalies = anomalies.sort_values("timestamp", ascending=False)

                # Timeline chart
                import plotly.express as px
                fig = px.scatter(
                    anomalies.head(200), x="timestamp", y="value_norm",
                    color="source", size=anomalies["value_norm"].abs().head(200),
                    hover_data=["entity", "metric_name", "value"],
                    title="Anomaly Timeline",
                )
                fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text=f"z={threshold}")
                fig.add_hline(y=-threshold, line_dash="dash", line_color="red")
                fig.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", height=450,
                )
                st.plotly_chart(fig, use_container_width=True)

                # Table
                st.subheader("Anomaly Details")
                display_cols = ["timestamp", "source", "entity", "metric_name", "value", "value_norm"]
                avail_cols = [c for c in display_cols if c in anomalies.columns]
                st.dataframe(anomalies[avail_cols].head(100), use_container_width=True)
            else:
                st.success(f"✅ No anomalies above z-score threshold of ±{threshold}")
        else:
            st.info("Signal data doesn't have z-score normalization. Re-run pipeline with full collection.")
