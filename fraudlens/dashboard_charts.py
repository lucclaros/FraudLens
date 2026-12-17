"""Plotly figures of the dashboard. One hue for magnitude; blue/red for direction."""

import plotly.graph_objects as go

BLUE = "#2a78d6"
RED = "#e34948"
INK = "#1f1f1e"
MUTED = "#6b6a66"
GRID = "#e6e5e0"
SURFACE_STEP = "#eef4fc"


def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 24, "t": 36, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": INK},
        showlegend=False,
        **kw,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=MUTED)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def score_figure(score: float, threshold: float) -> go.Figure:
    """Score and fixed threshold on the 0-1 score scale, with the gap between them."""
    fig = go.Figure()
    fig.add_shape(
        type="line", x0=0, x1=1, y0=0, y1=0, line={"color": GRID, "width": 10}
    )
    fig.add_shape(
        type="line",
        x0=score,
        x1=threshold,
        y0=0,
        y1=0,
        line={"color": MUTED, "width": 3, "dash": "dot"},
    )
    fig.add_shape(
        type="line",
        x0=threshold,
        x1=threshold,
        y0=-0.45,
        y1=0.45,
        line={"color": INK, "width": 2},
    )
    fig.add_trace(
        go.Scatter(
            x=[score],
            y=[0],
            mode="markers",
            marker={"size": 18, "color": BLUE, "line": {"color": "white", "width": 2}},
            hovertemplate=f"score {score!r}<br>threshold {threshold!r}<extra></extra>",
        )
    )
    fig.add_annotation(x=threshold, y=0.62, text="threshold", showarrow=False)
    fig.add_annotation(x=score, y=-0.62, text="score", showarrow=False)
    fig.update_yaxes(visible=False, range=[-1, 1], fixedrange=True)
    fig.update_xaxes(range=[-0.03, 1.03], title="model score (uncalibrated)")
    return _layout(fig, 170)


def confusion_figure(confusion: dict) -> go.Figure:
    """Counts as labels; shade is the share within the actual class."""
    counts = [
        [confusion["tn"], confusion["fp"]],
        [confusion["fn"], confusion["tp"]],
    ]
    shares = [[c / sum(row) if sum(row) else 0 for c in row] for row in counts]
    names = [["TN", "FP"], ["FN", "TP"]]
    text = [
        [
            f"{names[i][j]}<br><b>{counts[i][j]:,}</b><br>{shares[i][j]:.2%}"
            for j in range(2)
        ]
        for i in range(2)
    ]
    fig = go.Figure(
        go.Heatmap(
            z=shares,
            x=["Predicted Class 0", "Predicted Class 1"],
            y=["Actual Class 0", "Actual Class 1"],
            text=text,
            texttemplate="%{text}",
            colorscale=[[0, SURFACE_STEP], [1, "#86b6ef"]],
            zmin=0,
            zmax=1,
            xgap=3,
            ygap=3,
            showscale=False,
            hovertemplate="%{y}, %{x}<br>%{text}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 320)


def _bars(labels: list, values: list, colors, title: str, axis: str) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colors, "cornerradius": 4},
            hovertemplate="%{y}: %{x:.6f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(title=axis)
    return _layout(fig, 90 + 24 * len(labels), title=title, bargap=0.3)


def importance_figure(top: list[dict], key: str, title: str) -> go.Figure:
    rows = sorted(top, key=lambda r: r[key], reverse=True)
    return _bars(
        [r["feature"] for r in rows],
        [r[key] for r in rows],
        BLUE,
        title,
        "mean |SHAP value|",
    )


def contribution_figure(case: dict, shown: int) -> go.Figure:
    """Largest contributions of one development case; the rest as one bar."""
    items = sorted(case["contributions"].items(), key=lambda kv: -abs(kv[1]))
    head, rest = items[:shown], items[shown:]
    labels = [f"{name} = {case['features'][name]:.4g}" for name, _ in head]
    values = [value for _, value in head]
    if rest:
        labels.append(f"other {len(rest)} features")
        values.append(sum(v for _, v in rest))
    colors = [RED if v > 0 else BLUE for v in values]
    return _bars(
        labels,
        values,
        colors,
        "Contributions to the score",
        "SHAP value: red raises the score, blue lowers it",
    )
