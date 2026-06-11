from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_pipeline import build_dataset
from src.modeling import train_failure_model
from src.settings import MODEL_REPORT_PATH, PROCESSED_DATA_PATH

st.set_page_config(
    page_title="Manufacturing Operations Dashboard",
    page_icon="🏭",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> pd.DataFrame:
    if not PROCESSED_DATA_PATH.exists():
        return build_dataset()
    return pd.read_csv(PROCESSED_DATA_PATH)


@st.cache_data(show_spinner=False)
def load_model_report(df: pd.DataFrame) -> dict:
    if MODEL_REPORT_PATH.exists():
        return json.loads(MODEL_REPORT_PATH.read_text())
    return train_failure_model(df)


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label=label, value=value, help=help_text)


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    with st.sidebar:
        st.title("Filters")
        product_types = st.multiselect(
            "Product type",
            sorted(df["product_type"].unique()),
            default=sorted(df["product_type"].unique()),
        )
        risk_tiers = st.multiselect(
            "Risk tier",
            ["Low", "Medium", "High"],
            default=["Low", "Medium", "High"],
        )
        failure_only = st.toggle("Show failed machines only", value=False)
        min_tool_wear = st.slider(
            "Minimum tool wear (minutes)",
            0,
            int(df["tool_wear_min"].max()),
            0,
            step=5,
        )

    filtered = df[
        df["product_type"].isin(product_types)
        & df["risk_tier"].isin(risk_tiers)
        & (df["tool_wear_min"] >= min_tool_wear)
    ].copy()
    if failure_only:
        filtered = filtered[filtered["machine_failure"] == 1]
    return filtered


def executive_overview(df: pd.DataFrame) -> None:
    total_records = len(df)
    failures = int(df["machine_failure"].sum())
    failure_rate = df["machine_failure"].mean() if total_records else 0
    high_risk = int((df["risk_tier"] == "High").sum())
    avg_wear = df["tool_wear_min"].mean() if total_records else 0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric_card("Production observations", f"{total_records:,}")
    with k2:
        metric_card("Failure rate", f"{failure_rate:.1%}")
    with k3:
        metric_card("High-risk machines", f"{high_risk:,}")
    with k4:
        metric_card("Avg. tool wear", f"{avg_wear:.0f} min")

    left, right = st.columns([1.1, 0.9])
    with left:
        risk_counts = df.groupby(["product_type", "risk_tier"], as_index=False).size()
        fig = px.bar(
            risk_counts,
            x="product_type",
            y="size",
            color="risk_tier",
            barmode="group",
            color_discrete_map={"Low": "#2a9d8f", "Medium": "#e9c46a", "High": "#e76f51"},
            labels={"product_type": "Product type", "size": "Machine observations", "risk_tier": "Risk tier"},
            title="Risk mix by product type",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        mode_counts = (
            df[df["primary_failure_mode"] != "No Failure"]
            .groupby("primary_failure_mode", as_index=False)
            .size()
            .sort_values("size", ascending=False)
        )
        fig = px.bar(
            mode_counts,
            x="size",
            y="primary_failure_mode",
            orientation="h",
            color="size",
            color_continuous_scale="Reds",
            labels={"size": "Failures", "primary_failure_mode": "Failure mode"},
            title="Failure modes requiring attention",
        )
        st.plotly_chart(fig, use_container_width=True)

    queue = (
        df.sort_values(["risk_score", "tool_wear_min"], ascending=False)
        .head(15)[
            [
                "machine_event_id",
                "product_id",
                "product_type",
                "risk_score",
                "risk_tier",
                "tool_wear_min",
                "temperature_gap_k",
                "mechanical_power_kw",
                "primary_failure_mode",
            ]
        ]
    )
    st.subheader("Prioritized Maintenance Queue")
    st.dataframe(queue, use_container_width=True, hide_index=True)


def failure_analysis(df: pd.DataFrame) -> None:
    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            df,
            x="rotational_speed_rpm",
            y="torque_nm",
            color="machine_failure",
            size="tool_wear_min",
            hover_data=["product_id", "risk_score", "primary_failure_mode"],
            color_continuous_scale=["#2a9d8f", "#e76f51"],
            labels={
                "rotational_speed_rpm": "Rotational speed (rpm)",
                "torque_nm": "Torque (Nm)",
                "machine_failure": "Failure",
            },
            title="Machine load profile",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.box(
            df,
            x="risk_tier",
            y="tool_wear_min",
            color="product_type",
            category_orders={"risk_tier": ["Low", "Medium", "High"]},
            labels={"risk_tier": "Risk tier", "tool_wear_min": "Tool wear (min)", "product_type": "Product type"},
            title="Tool wear distribution by risk tier",
        )
        st.plotly_chart(fig, use_container_width=True)

    trend = df.copy()
    trend["wear_band"] = pd.cut(
        trend["tool_wear_min"],
        bins=[-1, 50, 100, 150, 200, 260],
        labels=["0-50", "51-100", "101-150", "151-200", "201+"],
    )
    failure_by_wear = trend.groupby("wear_band", observed=True)["machine_failure"].mean().reset_index()
    fig = px.line(
        failure_by_wear,
        x="wear_band",
        y="machine_failure",
        markers=True,
        labels={"wear_band": "Tool wear band (minutes)", "machine_failure": "Failure rate"},
        title="Failure rate rises with tool wear",
    )
    fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, use_container_width=True)


def machine_explorer(df: pd.DataFrame) -> None:
    search = st.text_input("Search product ID")
    table = df.copy()
    if search:
        table = table[table["product_id"].astype(str).str.contains(search, case=False, na=False)]

    st.dataframe(
        table.sort_values("risk_score", ascending=False),
        use_container_width=True,
        hide_index=True,
        column_config={
            "machine_failure": st.column_config.CheckboxColumn("Failure"),
            "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100),
        },
    )


def model_card(report: dict) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        ("Accuracy", report["accuracy"]),
        ("Precision", report["precision"]),
        ("Recall", report["recall"]),
        ("F1 score", report["f1_score"]),
        ("ROC AUC", report["roc_auc"] if report["roc_auc"] is not None else "N/A"),
    ]
    for column, (label, value) in zip([c1, c2, c3, c4, c5], metrics):
        with column:
            metric_card(label, f"{value:.3f}" if isinstance(value, float) else str(value))

    left, right = st.columns([0.55, 0.45])
    with left:
        importance = pd.DataFrame(report["feature_importance"])
        fig = px.bar(
            importance,
            x="importance",
            y="feature",
            orientation="h",
            title="Model feature importance",
            labels={"importance": "Importance", "feature": "Feature"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        matrix = pd.DataFrame(
            report["confusion_matrix"],
            index=["Actual no failure", "Actual failure"],
            columns=["Predicted no failure", "Predicted failure"],
        )
        fig = px.imshow(
            matrix,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Confusion matrix",
        )
        st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    df = load_dashboard_data()
    report = load_model_report(df)
    filtered = apply_filters(df)
    source = df["data_source"].iloc[0] if not df.empty else "unknown"

    st.title("Manufacturing Operations Intelligence Dashboard")
    st.caption(
        "Production-line health, failure risk, and maintenance priorities from public web data."
        f" Current data source: {source.upper()}."
    )

    tabs = st.tabs(["Executive Overview", "Failure Analysis", "Machine Explorer", "Model Card"])
    with tabs[0]:
        executive_overview(filtered)
    with tabs[1]:
        failure_analysis(filtered)
    with tabs[2]:
        machine_explorer(filtered)
    with tabs[3]:
        model_card(report)


if __name__ == "__main__":
    main()

