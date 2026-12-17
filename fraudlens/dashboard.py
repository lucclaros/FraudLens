"""Local Streamlit dashboard (Stage 11).

Run from the repository root (the API must be started separately):

    python -m streamlit run fraudlens/dashboard.py

The page binds 127.0.0.1 (see .streamlit/config.toml).
"""

import pandas as pd
import streamlit as st

from fraudlens import dashboard_charts as charts
from fraudlens import dashboard_client as client

SCORING, PERFORMANCE, EXPLAIN = (
    "Transaction scoring",
    "Model performance",
    "Explainability",
)
PLOTLY_CONFIG = {"displayModeBar": False}
# Streamlit cuts long metric values with an ellipsis. Let them shrink and wrap so
# that exact values stay readable on narrow screens (pinned Streamlit 1.68).
METRIC_STYLE = """<style>
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    overflow-wrap: anywhere;
}
/* Result block: size the figures to their column so numbers are not split. */
.st-key-result [data-testid="stMetric"] { container-type: inline-size; width: 100%; }
.st-key-result [data-testid="stMetricValue"] { font-size: clamp(1rem, 8.5cqw, 2.25rem); }
</style>"""


def chart(figure, key: str) -> None:
    st.plotly_chart(figure, width="stretch", config=PLOTLY_CONFIG, key=key)


def current_health() -> tuple[client.Health | None, str | None]:
    try:
        return client.get_health(), None
    except (client.ApiUnavailable, client.ApiError, client.ApiRejected) as exc:
        return None, str(exc)


# ---------------------------------------------------------------- scoring


def set_inputs(values: dict) -> None:
    st.session_state["values"] = dict(values)
    for name, value in values.items():
        st.session_state[f"in_{name}"] = value
    st.session_state.pop("result", None)


def number(name: str, column) -> None:
    column.number_input(name, key=f"in_{name}", format="%.15g", step=None)


def scoring_view(health: client.Health | None, problem: str | None) -> None:
    st.header(SCORING)
    if health is None:
        st.error(f"Scoring is unavailable: {problem}.")
        st.markdown("Start the API with `python -m fraudlens.api`, then retry.")
        st.button("Retry connection")
    else:
        st.success(f"API ready. Model `{health.model_id}`.")

    saved = st.session_state.setdefault("values", {n: 0.0 for n in client.FEATURES})
    for name in client.FEATURES:
        st.session_state.setdefault(f"in_{name}", saved[name])

    left, right = st.columns(2)
    left.button(
        "Load synthetic example",
        on_click=set_inputs,
        args=(client.SYNTHETIC_EXAMPLE,),
        width="stretch",
    )
    right.button(
        "Reset to zeros",
        on_click=set_inputs,
        args=({n: 0.0 for n in client.FEATURES},),
        width="stretch",
    )

    with st.form("transaction"):
        st.subheader("Time and Amount")
        a, b = st.columns(2)
        number("Time", a)
        number("Amount", b)
        st.subheader("Anonymised components V1 to V28")
        st.caption("PCA components with no published meaning.")
        columns = st.columns(4)
        for index in range(28):
            number(f"V{index + 1}", columns[index % 4])
        submitted = st.form_submit_button(
            "Score transaction", type="primary", disabled=health is None
        )

    if submitted:
        transaction = {n: st.session_state[f"in_{n}"] for n in client.FEATURES}
        st.session_state["values"] = transaction
        st.session_state.pop("result", None)
        if any(v is None for v in transaction.values()):
            st.error("Every field needs a number; none may be empty.")
            return
        try:
            st.session_state["result"] = client.predict(transaction)
        except client.ApiRejected as exc:
            st.error("The API rejected the input:")
            for p in exc.problems:
                st.markdown(f"- **{p['field']}**: {p['message']}")
        except (client.ApiUnavailable, client.ApiError) as exc:
            st.error(f"No result: {exc}.")

    result = st.session_state.get("result")
    if result is None or health is None or result.model_id != health.model_id:
        return
    show_result(result)


def show_result(result: client.Prediction) -> None:
    st.subheader("Result for the last submitted transaction")
    with st.container(key="result"):
        a, b = st.columns(2)
        a.metric("Model score (uncalibrated)", repr(result.score))
        b.metric("Threshold", repr(result.threshold))
        st.metric(
            "Predicted class (from the API)",
            "1 · flagged" if result.predicted_class == 1 else "0 · not flagged",
        )
    st.markdown(f"Score minus threshold: **{result.score - result.threshold:+.6g}**")
    chart(charts.score_figure(result.score, result.threshold), "score")
    st.caption(
        "The API decides Class 1 when score >= threshold on unrounded values. The "
        "score is not a calibrated probability of fraud."
    )


# ---------------------------------------------------------------- analysis


def unavailable(view: str, reason: str) -> None:
    st.error(f"The {view} view is not available: {reason}.")
    st.caption("Transaction scoring keeps working while the API is available.")


def performance_view(health: client.Health) -> None:
    try:
        report = client.load_performance(health)
    except client.ReportError as exc:
        unavailable(PERFORMANCE, str(exc))
        return
    metrics, test = report["metrics"], report["test"]
    confusion = metrics["confusion"]
    st.info(
        f"One-time final evaluation on the reserved test set: the most recent "
        f"{test['rows']:,} transactions (Time {test['min_time']:,.0f} to "
        f"{test['max_time']:,.0f} seconds), of which "
        f"{metrics['validation_positives']} are Class 1. Model `{health.model_id}`, "
        f"threshold {report['threshold']['value']:.10f}."
    )
    for column, (label, key) in zip(
        st.columns(4),
        (
            ("Average Precision", "average_precision"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1", "f1"),
        ),
        strict=True,
    ):
        column.metric(label, f"{metrics[key]:.4f}")
    st.subheader("Confusion matrix")
    chart(charts.confusion_figure(confusion), "confusion")
    a, b, c, d = st.columns(4)
    a.metric("True negatives", f"{confusion['tn']:,}")
    b.metric("False positives", f"{confusion['fp']:,}")
    c.metric("False negatives", f"{confusion['fn']:,}")
    d.metric("True positives", f"{confusion['tp']:,}")
    st.subheader("Context and limitations")
    for line in report["limitations"]:
        st.markdown(f"- {line}")


def explain_view(health: client.Health) -> None:
    try:
        report = client.load_explanations(health)
    except client.ReportError as exc:
        unavailable(EXPLAIN, str(exc))
        return
    st.warning(
        "These explanations were computed earlier on development transactions. "
        "They do not explain the transaction you submitted."
    )
    top, info = report["global"]["top_features"], report["global"]
    st.subheader("Global importance")
    st.caption(
        f"The {len(top)} features with the largest mean |SHAP value| on the random "
        "sample. Each chart has its own scale."
    )
    a, b = st.columns(2)
    with a:
        chart(
            charts.importance_figure(
                top,
                "mean_abs_shap_sample",
                f"Random sample ({info['sample_rows']:,} rows)",
            ),
            "global_sample",
        )
    with b:
        chart(
            charts.importance_figure(
                top,
                "mean_abs_shap_class_1",
                f"Class 1 rows ({info['class_1_rows']:,})",
            ),
            "global_class_1",
        )
    with st.expander("Table of global importance"):
        st.dataframe(pd.DataFrame(top), hide_index=True)

    st.subheader("Local examples (development cases)")
    cases = report["local"]
    if not cases:
        st.info("The report has no local cases.")
        return
    index = st.selectbox(
        "Development case",
        range(len(cases)),
        format_func=lambda i: (
            f"Development row {cases[i]['row_position']}: "
            f"{cases[i]['role'].replace('_', ' ')}"
        ),
    )
    case = cases[index]
    a, b, c, d = st.columns(4)
    a.metric("Score (in-sample)", f"{case['score']:.6f}")
    b.metric("Threshold", f"{case['threshold']:.6f}")
    c.metric(
        "Decision",
        case["decision"].removeprefix("Class ").strip(")").replace(" (", " · "),
    )
    d.metric("Recorded label", f"Class {case['label']}")
    chart(charts.contribution_figure(case, shown=10), "local")
    st.caption(f"Base value {case['base_value']:.6f} plus the contributions = score.")
    with st.expander("All 30 values and contributions"):
        st.dataframe(
            pd.DataFrame(
                {
                    "feature": client.FEATURES,
                    "value": [case["features"][n] for n in client.FEATURES],
                    "contribution": [case["contributions"][n] for n in client.FEATURES],
                }
            ),
            hide_index=True,
        )
    st.subheader("How to read this")
    for line in report["caveats"]:
        st.markdown(f"- {line}")


def main() -> None:
    st.set_page_config(page_title="FraudLens", layout="wide")
    st.html(METRIC_STYLE)
    st.sidebar.title("FraudLens")
    view = st.sidebar.radio("View", (SCORING, PERFORMANCE, EXPLAIN), key="view")
    st.sidebar.caption("Local educational prototype. Not for real decisions.")
    health, problem = current_health()
    if view == SCORING:
        scoring_view(health, problem)
        return
    st.header(view)
    if health is None:
        unavailable(
            view,
            f"{problem}, so the reports cannot be matched to the active model",
        )
        st.button("Retry connection")
        return
    (performance_view if view == PERFORMANCE else explain_view)(health)


main()
