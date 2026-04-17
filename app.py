import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Telecom Churn Screening Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path("telecom_churn.csv")
DEFAULT_THRESHOLD = 0.26
DEFAULT_RETENTION_COST = 25.0
DEFAULT_RETENTION_SUCCESS = 0.30
DEFAULT_CUSTOMER_VALUE = 200.0


# -------------------------
# Helpers
# -------------------------
def get_positive_class_shap(shap_output):
    if isinstance(shap_output, list):
        if len(shap_output) < 2:
            raise ValueError("SHAP output list does not contain class 1 values.")
        return shap_output[1]
    if isinstance(shap_output, np.ndarray):
        if shap_output.ndim == 3:
            return shap_output[:, :, 1]
        if shap_output.ndim == 2:
            return shap_output
    raise ValueError(
        f"Unsupported SHAP output structure: type={type(shap_output)}, shape={getattr(shap_output, 'shape', None)}"
    )


@st.cache_data
def load_data(path_str: str):
    df = pd.read_csv(path_str)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    if "Churn" not in df.columns:
        raise ValueError("Target column 'Churn' is missing.")
    df["Churn"] = df["Churn"].astype(int)
    return df


@st.cache_resource
def train_bundle(df: pd.DataFrame):
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_test)
    shap_values = get_positive_class_shap(raw_shap)

    feature_names = X.columns.tolist()
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs_shap}
    ).sort_values("mean_abs_shap", ascending=False)

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_prob": y_prob,
        "explainer": explainer,
        "shap_values": shap_values,
        "shap_importance": shap_importance,
    }


def evaluate_at_threshold(y_true, y_prob, threshold: float):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "y_pred": y_pred,
    }


def build_roi_table(X_test, y_test, y_prob, y_pred, retention_cost, retention_success_rate):
    roi_df = X_test.copy()
    roi_df["actual_churn"] = y_test.values
    roi_df["churn_probability"] = y_prob
    roi_df["predicted_churn"] = y_pred

    if "MonthlyCharge" in roi_df.columns:
        roi_df["customer_value"] = roi_df["MonthlyCharge"] * 12
    else:
        roi_df["customer_value"] = DEFAULT_CUSTOMER_VALUE

    roi_df["expected_churn_loss"] = roi_df["churn_probability"] * roi_df["customer_value"]
    roi_df["expected_savings_if_targeted"] = (
        roi_df["expected_churn_loss"] * retention_success_rate
    )
    roi_df["retention_cost"] = retention_cost
    roi_df["expected_net_benefit"] = (
        roi_df["expected_savings_if_targeted"] - roi_df["retention_cost"]
    )
    roi_df["target_recommendation"] = np.where(
        roi_df["expected_net_benefit"] > 0, "Target", "Do not target"
    )
    roi_df = roi_df.sort_values("expected_net_benefit", ascending=False).reset_index(drop=True)
    roi_df["rank"] = np.arange(1, len(roi_df) + 1)
    return roi_df


def add_local_shap_columns(roi_df, shap_values, feature_names):
    top_driver = []
    top_impact = []
    for row in shap_values:
        idx = int(np.argmax(np.abs(row)))
        top_driver.append(feature_names[idx])
        top_impact.append(row[idx])
    out = roi_df.copy()
    out["top_shap_driver"] = top_driver
    out["top_shap_impact"] = top_impact
    return out


def campaign_summary(scored_df, top_pct):
    n = max(1, int(len(scored_df) * top_pct))
    target_df = scored_df.head(n).copy()
    return {
        "Target %": top_pct,
        "Customers Targeted": int(len(target_df)),
        "Avg Churn Probability": float(target_df["churn_probability"].mean()),
        "Expected Savings": float(target_df["expected_savings_if_targeted"].sum()),
        "Campaign Cost": float(target_df["retention_cost"].sum()),
        "Expected Net Benefit": float(target_df["expected_net_benefit"].sum()),
        "Actual Churners Captured": int(target_df["actual_churn"].sum()),
    }


def generate_scenario_df(roi_df):
    rows = [campaign_summary(roi_df, x) for x in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]]
    return pd.DataFrame(rows)


def render_matplotlib_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    return buf


def make_pdf_report(df, metrics, shap_importance, scenario_df, roi_df, threshold, retention_cost, retention_success):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", fontSize=9, leading=12))
    styles.add(ParagraphStyle(name="BodyTight", fontSize=10, leading=13))
    story = []

    title = "Telecom Churn Screening Executive Report"
    story.append(Paragraph(title, styles["Title"]))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Created by Powell Andile Ndlovu | Random Forest + Explainable AI + ROI Targeting",
            styles["Small"],
        )
    )
    story.append(Spacer(1, 12))

    churn_rate = df["Churn"].mean()
    story.append(Paragraph("Executive Summary", styles["Heading2"]))
    summary_text = (
        f"The dataset contains <b>{len(df):,}</b> customer records with a churn rate of "
        f"<b>{churn_rate:.1%}</b>. The screening model uses a Random Forest classifier and applies a decision "
        f"threshold of <b>{threshold:.2f}</b>. Retention targeting assumes a cost of <b>${retention_cost:,.2f}</b> "
        f"per customer and a retention success rate of <b>{retention_success:.0%}</b>."
    )
    story.append(Paragraph(summary_text, styles["BodyTight"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Model Performance", styles["Heading2"]))
    metric_table_data = [["Metric", "Value"]] + [
        ["Accuracy", f"{metrics['accuracy']:.3f}"],
        ["Balanced Accuracy", f"{metrics['balanced_accuracy']:.3f}"],
        ["Precision", f"{metrics['precision']:.3f}"],
        ["Recall", f"{metrics['recall']:.3f}"],
        ["F1 Score", f"{metrics['f1']:.3f}"],
        ["ROC AUC", f"{metrics['roc_auc']:.3f}"],
    ]
    tbl = Table(metric_table_data, hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Top Churn Drivers", styles["Heading2"]))
    top_drivers = shap_importance.head(8).copy()
    driver_table = [["Feature", "Mean |SHAP|"]] + [
        [row["feature"], f"{row['mean_abs_shap']:.4f}"] for _, row in top_drivers.iterrows()
    ]
    tbl2 = Table(driver_table, hAlign="LEFT")
    tbl2.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4f81bd")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl2)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Retention Scenario Summary", styles["Heading2"]))
    scenario_show = scenario_df.copy()
    scenario_show["Target %"] = (scenario_show["Target %"] * 100).round(0).astype(int).astype(str) + "%"
    scenario_show["Avg Churn Probability"] = scenario_show["Avg Churn Probability"].map(lambda x: f"{x:.1%}")
    for col in ["Expected Savings", "Campaign Cost", "Expected Net Benefit"]:
        scenario_show[col] = scenario_show[col].map(lambda x: f"${x:,.0f}")
    scenario_table = [scenario_show.columns.tolist()] + scenario_show.values.tolist()
    tbl3 = Table(scenario_table, hAlign="LEFT", repeatRows=1)
    tbl3.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#70ad47")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(tbl3)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Top Priority Customers", styles["Heading2"]))
    priority_cols = [
        "rank",
        "churn_probability",
        "expected_net_benefit",
        "target_recommendation",
        "top_shap_driver",
    ]
    top_priority = roi_df[priority_cols].head(10).copy()
    top_priority["churn_probability"] = top_priority["churn_probability"].map(lambda x: f"{x:.1%}")
    top_priority["expected_net_benefit"] = top_priority["expected_net_benefit"].map(lambda x: f"${x:,.2f}")
    priority_table = [top_priority.columns.tolist()] + top_priority.values.tolist()
    tbl4 = Table(priority_table, hAlign="LEFT")
    tbl4.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#c0504d")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(tbl4)
    story.append(Spacer(1, 10))

    story.append(Paragraph("Interpretation", styles["Heading2"]))
    story.append(
        Paragraph(
            "The model should not be used as a pure binary classifier. Its highest value comes from prioritising "
            "customers whose expected net benefit from intervention is positive. The strongest business use case is "
            "to target the top ranked segment rather than contacting the whole base.",
            styles["BodyTight"],
        )
    )

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def top_bottom_risk_fig(roi_df):
    show = roi_df.head(15).copy().iloc[::-1]
    fig = px.bar(
        show,
        x="churn_probability",
        y=show.index.astype(str),
        orientation="h",
        color="expected_net_benefit",
        title="Top 15 High-Risk Customers by Predicted Churn Probability",
        labels={"y": "Test Row", "churn_probability": "Churn Probability"},
    )
    fig.update_layout(height=500)
    return fig


def threshold_curve_df(y_true, y_prob):
    rows = []
    for threshold in np.linspace(0.05, 0.60, 56):
        y_pred = (y_prob >= threshold).astype(int)
        rows.append(
            {
                "threshold": threshold,
                "accuracy": accuracy_score(y_true, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
            }
        )
    return pd.DataFrame(rows)


def lift_curve_df(roi_df):
    d = roi_df.sort_values("churn_probability", ascending=False).reset_index(drop=True).copy()
    d["cum_customers"] = np.arange(1, len(d) + 1)
    d["cum_share_customers"] = d["cum_customers"] / len(d)
    d["cum_churn"] = d["actual_churn"].cumsum()
    total_churn = max(d["actual_churn"].sum(), 1)
    d["cum_share_churn"] = d["cum_churn"] / total_churn
    return d


# -------------------------
# Sidebar controls
# -------------------------
st.sidebar.title("Controls")
threshold = st.sidebar.slider("Decision threshold", 0.05, 0.80, DEFAULT_THRESHOLD, 0.01)
retention_cost = st.sidebar.number_input("Retention cost per customer ($)", min_value=1.0, value=DEFAULT_RETENTION_COST, step=1.0)
retention_success = st.sidebar.slider("Retention success rate", 0.05, 1.00, DEFAULT_RETENTION_SUCCESS, 0.05)
target_top_pct = st.sidebar.slider("Target top % of scored customers", 0.05, 0.50, 0.20, 0.05)


# -------------------------
# Load + train
# -------------------------
if not DATA_PATH.exists():
    st.error("telecom_churn.csv was not found in the app directory.")
    st.stop()

df = load_data(str(DATA_PATH))
bundle = train_bundle(df)
X_test = bundle["X_test"]
y_test = bundle["y_test"]
y_prob = bundle["y_prob"]
shap_values = bundle["shap_values"]
shap_importance = bundle["shap_importance"]
feature_names = X_test.columns.tolist()

metrics = evaluate_at_threshold(y_test, y_prob, threshold)
roi_df = build_roi_table(X_test, y_test, y_prob, metrics["y_pred"], retention_cost, retention_success)
roi_df = add_local_shap_columns(roi_df, shap_values, feature_names)
scenario_df = generate_scenario_df(roi_df)
threshold_df = threshold_curve_df(y_test, y_prob)
lift_df = lift_curve_df(roi_df)

# -------------------------
# Header
# -------------------------
st.title("📡 Telecom Churn Screening Intelligence Dashboard")
st.markdown(
    "A decision-focused churn analytics app combining <b>Random Forest prediction</b>, <b>SHAP explainability</b>, "
    "and <b>retention ROI targeting</b>.",
    unsafe_allow_html=True,
)
st.caption("Created by Powell Andile Ndlovu")

# -------------------------
# About
# -------------------------
with st.expander("About this tool", expanded=False):
    st.markdown(
        """
This tool screens telecom customers for churn risk and prioritises intervention using expected financial benefit rather than raw probability alone.

**What it includes**
- Random Forest churn prediction
- SHAP global and local feature interpretation
- Retention ROI targeting and campaign simulation
- Downloadable executive PDF report

**Why this matters**
A classification model alone is not enough. The useful business question is which customers should be targeted first under a limited retention budget.
        """
    )

# -------------------------
# KPI row
# -------------------------
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Records", f"{len(df):,}")
col2.metric("Churn Rate", f"{df['Churn'].mean():.1%}")
col3.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
col4.metric("F1 @ threshold", f"{metrics['f1']:.3f}")
col5.metric("Balanced Accuracy", f"{metrics['balanced_accuracy']:.3f}")

# Tabs
summary_tab, pred_tab, viz_tab, shap_tab, roi_tab, report_tab = st.tabs(
    [
        "Executive Summary",
        "Random Forest Prediction",
        "Visualization Dashboard",
        "SHAP Explainability",
        "ROI Targeting",
        "Executive PDF Report",
    ]
)

# -------------------------
# Summary tab
# -------------------------
with summary_tab:
    st.subheader("Executive Summary")
    c1, c2, c3, c4 = st.columns(4)
    n_target = max(1, int(len(roi_df) * target_top_pct))
    target_df = roi_df.head(n_target).copy()
    c1.metric("Customers Targeted", f"{len(target_df):,}")
    c2.metric("Expected Savings", f"${target_df['expected_savings_if_targeted'].sum():,.0f}")
    c3.metric("Campaign Cost", f"${target_df['retention_cost'].sum():,.0f}")
    c4.metric("Expected Net Benefit", f"${target_df['expected_net_benefit'].sum():,.0f}")

    st.markdown(
        f"""
At the current threshold of **{threshold:.2f}**, the Random Forest model is being used as a screening tool rather than a blunt classification tool.
The recommended action is to target the top **{int(target_top_pct*100)}%** highest-ranked customers where the expected net benefit of retention remains positive.
        """
    )

    fig = top_bottom_risk_fig(roi_df)
    st.plotly_chart(fig, use_container_width=True)

    st.write("Top priority customers")
    st.dataframe(
        target_df[
            [
                "rank",
                "churn_probability",
                "expected_net_benefit",
                "target_recommendation",
                "top_shap_driver",
                "top_shap_impact",
            ]
        ].head(15),
        use_container_width=True,
    )

# -------------------------
# Prediction tab
# -------------------------
with pred_tab:
    st.subheader("Random Forest Prediction Section")
    st.caption("Score a customer profile manually and inspect the drivers behind the prediction.")

    model = bundle["model"]
    user_inputs = {}
    input_cols = st.columns(2)
    for i, feature in enumerate(feature_names):
        series = df[feature]
        min_v = float(series.min())
        max_v = float(series.max())
        mean_v = float(series.mean())
        step = 1.0 if pd.api.types.is_integer_dtype(series) else round((max_v - min_v) / 100, 2) or 0.1
        with input_cols[i % 2]:
            if pd.api.types.is_integer_dtype(series):
                user_inputs[feature] = st.number_input(
                    feature,
                    min_value=int(min_v),
                    max_value=int(max_v),
                    value=int(round(mean_v)),
                    step=1,
                )
            else:
                user_inputs[feature] = st.number_input(
                    feature,
                    min_value=float(min_v),
                    max_value=float(max_v),
                    value=float(round(mean_v, 2)),
                    step=float(max(step, 0.1)),
                )

    input_df = pd.DataFrame([user_inputs])
    pred_prob = float(model.predict_proba(input_df)[:, 1][0])
    pred_class = int(pred_prob >= threshold)

    customer_value = float(input_df["MonthlyCharge"].iloc[0] * 12) if "MonthlyCharge" in input_df.columns else DEFAULT_CUSTOMER_VALUE
    expected_loss = pred_prob * customer_value
    expected_savings = expected_loss * retention_success
    expected_net_benefit = expected_savings - retention_cost

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Churn Probability", f"{pred_prob:.2%}")
    k2.metric("Predicted Class", "Churn" if pred_class == 1 else "Stay")
    k3.metric("Expected Loss", f"${expected_loss:,.2f}")
    k4.metric("Expected Net Benefit", f"${expected_net_benefit:,.2f}")

    explainer = bundle["explainer"]
    single_raw = explainer.shap_values(input_df)
    single_shap = get_positive_class_shap(single_raw)[0]
    local_df = pd.DataFrame(
        {
            "feature": feature_names,
            "value": input_df.iloc[0].values,
            "shap_impact": single_shap,
            "abs_impact": np.abs(single_shap),
        }
    ).sort_values("abs_impact", ascending=False)

    st.write("Top local drivers for this prediction")
    st.dataframe(local_df.head(10), use_container_width=True)

    local_plot = px.bar(
        local_df.head(10).iloc[::-1],
        x="shap_impact",
        y="feature",
        orientation="h",
        title="Top Local SHAP Drivers",
        labels={"shap_impact": "SHAP Impact", "feature": "Feature"},
    )
    local_plot.update_layout(height=500)
    st.plotly_chart(local_plot, use_container_width=True)

# -------------------------
# Visualization dashboard
# -------------------------
with viz_tab:
    st.subheader("Visualization Dashboard")
    st.caption("These views are designed to answer who churns, why, and where targeting creates the most value.")

    v1, v2 = st.columns(2)
    churn_counts = df["Churn"].map({0: "Stay", 1: "Churn"}).value_counts().reset_index()
    churn_counts.columns = ["Status", "Count"]
    fig1 = px.bar(churn_counts, x="Status", y="Count", title="Customer Churn Distribution")
    v1.plotly_chart(fig1, use_container_width=True)

    fig2 = px.histogram(
        pd.DataFrame({"Probability": y_prob}),
        x="Probability",
        nbins=30,
        title="Predicted Churn Probability Distribution",
    )
    v2.plotly_chart(fig2, use_container_width=True)

    v3, v4 = st.columns(2)
    corr = df.corr(numeric_only=True)
    heat = px.imshow(corr, text_auto=".2f", aspect="auto", title="Correlation Heatmap")
    v3.plotly_chart(heat, use_container_width=True)

    top_feature = shap_importance.iloc[0]["feature"]
    fig4 = px.box(
        df.assign(ChurnLabel=df["Churn"].map({0: "Stay", 1: "Churn"})),
        x="ChurnLabel",
        y=top_feature,
        color="ChurnLabel",
        title=f"{top_feature} by Churn Group",
    )
    v4.plotly_chart(fig4, use_container_width=True)

    v5, v6 = st.columns(2)
    roc_fpr, roc_tpr, _ = roc_curve(y_test, y_prob)
    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=roc_fpr, y=roc_tpr, mode="lines", name="ROC"))
    roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline"))
    roc_fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    v5.plotly_chart(roc_fig, use_container_width=True)

    metric_long = threshold_df.melt(id_vars="threshold", value_vars=["precision", "recall", "f1", "balanced_accuracy"], var_name="Metric", value_name="Score")
    threshold_fig = px.line(metric_long, x="threshold", y="Score", color="Metric", title="Threshold Sensitivity")
    threshold_fig.add_vline(x=threshold, line_dash="dash")
    v6.plotly_chart(threshold_fig, use_container_width=True)

# -------------------------
# SHAP tab
# -------------------------
with shap_tab:
    st.subheader("SHAP Explainability")
    st.caption("Global feature impact and selected dependence patterns.")

    s1, s2 = st.columns(2)
    bar_fig = px.bar(
        shap_importance.head(10).iloc[::-1],
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        title="Top Global SHAP Drivers",
        labels={"mean_abs_shap": "Mean |SHAP|", "feature": "Feature"},
    )
    s1.plotly_chart(bar_fig, use_container_width=True)

    selected_feature = s2.selectbox("Select feature for SHAP dependence view", feature_names, index=feature_names.index(top_feature))
    dep_df = pd.DataFrame(
        {
            selected_feature: X_test[selected_feature].values,
            "SHAP Impact": shap_values[:, feature_names.index(selected_feature)],
            "Actual Churn": y_test.values,
        }
    )
    dep_fig = px.scatter(
        dep_df,
        x=selected_feature,
        y="SHAP Impact",
        color="Actual Churn",
        title=f"SHAP Dependence: {selected_feature}",
    )
    s2.plotly_chart(dep_fig, use_container_width=True)

    st.write("Global SHAP importance table")
    st.dataframe(shap_importance, use_container_width=True)

# -------------------------
# ROI tab
# -------------------------
with roi_tab:
    st.subheader("ROI Targeting")
    st.caption("This section prioritises customers by intervention value instead of probability alone.")

    r1, r2 = st.columns(2)
    r1.metric("Targeted Segment", f"Top {int(target_top_pct*100)}%")
    r1.metric("Expected Savings", f"${target_df['expected_savings_if_targeted'].sum():,.0f}")
    r1.metric("Campaign Cost", f"${target_df['retention_cost'].sum():,.0f}")
    r1.metric("Expected Net Benefit", f"${target_df['expected_net_benefit'].sum():,.0f}")

    lift_fig = go.Figure()
    lift_fig.add_trace(
        go.Scatter(
            x=lift_df["cum_share_customers"],
            y=lift_df["cum_share_churn"],
            mode="lines",
            name="Model",
        )
    )
    lift_fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline")
    )
    lift_fig.update_layout(
        title="Cumulative Lift / Gains Curve",
        xaxis_title="Share of customers targeted",
        yaxis_title="Share of churners captured",
    )
    r2.plotly_chart(lift_fig, use_container_width=True)

    roi_curve = px.line(
        scenario_df,
        x="Target %",
        y="Expected Net Benefit",
        markers=True,
        title="Expected Net Benefit by Targeting Depth",
    )
    roi_curve.update_xaxes(tickformat=".0%")
    st.plotly_chart(roi_curve, use_container_width=True)

    st.write("Scenario table")
    st.dataframe(scenario_df, use_container_width=True)

    st.write("Top scored customers")
    st.dataframe(
        roi_df[
            [
                "rank",
                "churn_probability",
                "customer_value",
                "expected_churn_loss",
                "expected_savings_if_targeted",
                "retention_cost",
                "expected_net_benefit",
                "target_recommendation",
                "top_shap_driver",
            ]
        ].head(50),
        use_container_width=True,
    )

    csv_bytes = roi_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download scored customer table (CSV)",
        data=csv_bytes,
        file_name="telecom_churn_scored_customers.csv",
        mime="text/csv",
    )

# -------------------------
# Report tab
# -------------------------
with report_tab:
    st.subheader("Downloadable Executive PDF Report")
    st.caption("Generates a concise report for recruiters, managers, or decision-makers.")

    pdf_bytes = make_pdf_report(
        df=df,
        metrics=metrics,
        shap_importance=shap_importance,
        scenario_df=scenario_df,
        roi_df=roi_df,
        threshold=threshold,
        retention_cost=retention_cost,
        retention_success=retention_success,
    )

    st.write("The report includes model performance, top churn drivers, scenario-level targeting summaries, and priority customer recommendations.")
    st.download_button(
        "Download executive PDF report",
        data=pdf_bytes,
        file_name="telecom_churn_executive_report.pdf",
        mime="application/pdf",
    )
