"""Plotly charts used by the dashboard. One colour per entity, never per rank."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Reference palette (light mode), fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CRITICAL, NEUTRAL = "#dc3c3d", "#a8a8a8"

COLOR_OF = {  # entity -> colour, stays the same whatever the filters do
    "android": SERIES[0], "ios": SERIES[1],
    "organic": SERIES[0], "app_store_search": SERIES[1], "paid_social": SERIES[2],
    "referral": SERIES[3], "influencer": SERIES[4],
    "tier_1": SERIES[0], "tier_2": SERIES[1], "tier_3": SERIES[2],
    "old": SERIES[0], "new (3.3+)": SERIES[1], "All users": SERIES[0],
}
NICE = {"app_store_search": "App store search", "paid_social": "Paid social", "organic": "Organic",
        "referral": "Referral", "influencer": "Influencer", "android": "Android", "ios": "iOS",
        "tier_1": "Tier 1", "tier_2": "Tier 2", "tier_3": "Tier 3"}


def nice(x) -> str:
    return NICE.get(x, str(x))


def _layout(fig: go.Figure, title: str = "", height: int = 380, pct_y: bool = False, legend=True):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left"),
        height=height, margin=dict(l=10, r=20, t=45 if title else 20, b=10),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font=dict(color=INK2, size=12),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=AXIS),
        showlegend=legend, legend=dict(orientation="h", y=-0.12, yanchor="top", x=0, title=None),
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS)
    if pct_y:
        fig.update_yaxes(tickformat=".0%")
    return fig


def funnel_chart(f: pd.DataFrame) -> go.Figure:
    labels = [f"{u:,}  ·  {p:.1%}" for u, p in zip(f["users"], f["pct_of_installs"])]
    hover = [f"<b>{s}</b><br>{u:,} users<br>{p:.1%} of installs<br>{c:.1%} of previous stage"
             for s, u, p, c in zip(f["stage"], f["users"], f["pct_of_installs"], f["step_conversion"])]
    fig = go.Figure(go.Bar(x=f["users"], y=f["stage"], orientation="h", marker_color=SERIES[0],
                           marker_line_color="#ffffff", marker_line_width=2,
                           text=labels, textposition="outside", textfont_color=INK,
                           hovertext=hover, hoverinfo="text", cliponaxis=False))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(visible=False, range=[0, f["users"].max() * 1.3])
    return _layout(fig, "", height=330, legend=False)


def segment_lines(df: pd.DataFrame, title: str, x_title: str = "") -> go.Figure:
    """df: index = x categories, columns = segments, values = rates."""
    fig = go.Figure()
    for col in df.columns:
        fig.add_trace(go.Scatter(x=list(df.index), y=df[col], name=nice(col), mode="lines+markers",
                                 line=dict(width=2, color=COLOR_OF.get(col)), marker=dict(size=8),
                                 hovertemplate=f"<b>{nice(col)}</b><br>%{{x}}<br>%{{y:.1%}}<extra></extra>"))
    fig.update_xaxes(title=x_title)
    return _layout(fig, title, pct_y=True)


def weekly_bars(s: pd.Series, title: str, y_title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=s.index, y=s.values, marker_color=SERIES[0],
                           hovertemplate="Week of %{x|%d %b}<br>%{y:,}<extra></extra>"))
    fig.update_yaxes(title=y_title)
    return _layout(fig, title, height=300, legend=False)


def weekly_line(s: pd.Series, title: str, pct=True, markers=True) -> go.Figure:
    fmt = "%{y:.1%}" if pct else "%{y:.2f}"
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines+markers" if markers else "lines",
                               line=dict(width=2, color=SERIES[0]), marker=dict(size=8),
                               hovertemplate=f"%{{x|%d %b %Y}}<br>{fmt}<extra></extra>"))
    return _layout(fig, title, height=300, pct_y=pct, legend=False)


def cohort_heatmap(ret: pd.DataFrame, sizes: pd.DataFrame) -> go.Figure:
    z = ret.values
    y = [f"{d:%d %b}  (n={n:,})" for d, n in zip(ret.index, sizes["cohort_size"].reindex(ret.index))]
    text = np.where(np.isnan(z), "", np.vectorize(lambda v: f"{v:.0%}")(np.nan_to_num(z)))
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"W{c}" for c in ret.columns], y=y, text=text, texttemplate="%{text}",
        textfont=dict(size=10), colorscale=[[i / (len(BLUES) - 1), c] for i, c in enumerate(BLUES)],
        zmin=0, zmax=0.7, xgap=2, ygap=2, colorbar=dict(tickformat=".0%", title=""),
        hovertemplate="Cohort %{y}<br>%{x}: %{z:.1%} active<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return _layout(fig, "", height=max(360, 24 * len(ret) + 80), legend=False)


def retention_curves(df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    for seg, g in df.groupby("segment", sort=False):
        fig.add_trace(go.Scatter(
            x=g["week"], y=g["retention"], name=nice(seg), mode="lines+markers",
            line=dict(width=2, color=COLOR_OF.get(seg)), marker=dict(size=8),
            customdata=g["eligible"],
            hovertemplate=f"<b>{nice(seg)}</b><br>Week %{{x}}: %{{y:.1%}}<br>%{{customdata:,}} users eligible<extra></extra>"))
    fig.update_xaxes(dtick=1, tickprefix="W")
    return _layout(fig, title, pct_y=True)


def driver_dumbbell(d: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for _, r in d.iterrows():
        fig.add_trace(go.Scatter(x=[r["retention_if_no"], r["retention_if_yes"]], y=[r["behaviour"]] * 2,
                                 mode="lines", line=dict(color=AXIS, width=2), showlegend=False,
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d["retention_if_no"], y=d["behaviour"], mode="markers", name="Didn't do it",
                             marker=dict(size=12, color=SERIES[1], line=dict(color="#fff", width=2)),
                             hovertemplate="%{y}<br>Didn't: %{x:.1%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["retention_if_yes"], y=d["behaviour"], mode="markers", name="Did it",
                             marker=dict(size=12, color=SERIES[0], line=dict(color="#fff", width=2)),
                             hovertemplate="%{y}<br>Did: %{x:.1%}<extra></extra>"))
    fig.update_xaxes(tickformat=".0%", title="Week-4 retention", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return _layout(fig, "", height=300)


def odds_forest(o: pd.DataFrame) -> go.Figure:
    o = o.iloc[::-1]
    fig = go.Figure(go.Scatter(
        x=o["odds_ratio"], y=o["label"], mode="markers", marker=dict(size=10, color=SERIES[0]),
        error_x=dict(type="data", symmetric=False, array=o["ci_high"] - o["odds_ratio"],
                     arrayminus=o["odds_ratio"] - o["ci_low"], color=SERIES[0], thickness=2, width=4),
        customdata=np.c_[o["ci_low"], o["ci_high"], o["p_value"]],
        hovertemplate="<b>%{y}</b><br>Odds ratio %{x:.2f}<br>95% CI %{customdata[0]:.2f} to %{customdata[1]:.2f}"
                      "<br>p = %{customdata[2]:.3f}<extra></extra>"))
    fig.add_vline(x=1, line_color=INK2, line_dash="dot")
    fig.update_xaxes(type="log", title="Odds ratio (log scale, 1 = no effect)", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _layout(fig, "", height=max(300, 32 * len(o) + 80), legend=False)


def incident_chart(rates: pd.DataFrame, metric: str, title: str) -> go.Figure:
    fig = go.Figure()
    for plat, g in rates.groupby("platform"):
        fig.add_trace(go.Scatter(x=g["install_week"], y=g[metric], name=nice(plat), mode="lines+markers",
                                 line=dict(width=2, color=COLOR_OF[plat]), marker=dict(size=8),
                                 customdata=g["onboarded_users"],
                                 hovertemplate=f"<b>{nice(plat)}</b><br>Week of %{{x|%d %b}}<br>%{{y:.1%}}"
                                               f"<br>%{{customdata:,}} onboarded users<extra></extra>"))
    flag = rates[rates["flagged"]]
    if len(flag):
        fig.add_trace(go.Scatter(x=flag["install_week"], y=flag[metric], mode="markers", name="⚠ Flagged drop",
                                 marker=dict(size=16, symbol="circle-open", color=CRITICAL, line=dict(width=3)),
                                 hovertemplate="⚠ Flagged: %{y:.1%}<extra></extra>"))
    return _layout(fig, title, pct_y=True)


def growth_chart(g: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for col, color, name in [("retained", SERIES[0], "Retained"), ("new", SERIES[1], "New"),
                             ("resurrected", SERIES[2], "Resurrected")]:
        fig.add_trace(go.Bar(x=g["week"], y=g[col], name=name, marker_color=color,
                             marker_line_color="#fff", marker_line_width=1,
                             hovertemplate=f"{name}: %{{y:,}}<extra></extra>"))
    fig.add_trace(go.Bar(x=g["week"], y=-g["churned"], name="Churned", marker_color=NEUTRAL,
                         marker_line_color="#fff", marker_line_width=1,
                         customdata=g["churned"], hovertemplate="Churned: %{customdata:,}<extra></extra>"))
    fig.update_layout(barmode="relative", hovermode="x unified")
    fig.update_yaxes(title="Weekly active users")
    return _layout(fig, "", height=400)
