"""Plotly figures for the app (2D and 3D). All take plain numpy/pandas inputs."""
import numpy as np
import plotly.graph_objects as go

from .theme import (BLUE, CYAN, DENSITY_SCALE, GRID, MUTED, OUTCOME_SCALE, RED, SERIES, TEXT,
                    VIOLET)

_AXIS3D = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.08)",
               zerolinecolor="rgba(255,255,255,0.08)", showbackground=True,
               tickfont=dict(color=MUTED, size=10), title_font=dict(color=MUTED, size=12))


def _money_ticks(lo, hi, n=5):
    vals = np.linspace(lo, hi, n)
    return vals, [f"${v / 1e3:,.0f}k" if hi >= 1e4 else f"${v:,.0f}" for v in vals]


def landscape_3d(paths, dates, v0, step=3, n_bins=70, start_day=10, cap_day=30):
    """'Probability mountain': for each future day, the share of the outcomes at each value level.
    Ridge = most likely value; the mountain flattens and spreads as uncertainty grows.
    Heights are capped at the peak around `cap_day`, so the very tall first weeks don't flatten the rest."""
    days = np.arange(start_day, paths.shape[1], step)
    lo, hi = np.percentile(paths[:, -1], [1, 99])
    lo, hi = min(lo, v0 * 0.97), max(hi, v0 * 1.03)
    edges = np.linspace(lo, hi, n_bins + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    z = np.stack([np.histogram(paths[:, d], bins=edges)[0] for d in days]).astype(float)
    z = 100 * z / paths.shape[0]                                    # % of outcomes per value band
    kernel = np.array([1, 2, 3, 2, 1], float); kernel /= kernel.sum()
    z = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, z)
    cap = z[int(np.argmin(np.abs(days - cap_day)))].max()
    zc = np.minimum(z, cap)

    month_idx = [i for i, d in enumerate(days) if i == 0 or dates[d].month != dates[days[i - 1]].month]
    med = np.median(paths[:, days], axis=0)
    med_z = [zc[i, np.clip(np.searchsorted(edges, med[i]) - 1, 0, n_bins - 1)] for i in range(len(days))]
    yt, yl = _money_ticks(lo, hi)

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=np.arange(len(days)), y=mids, z=zc.T, colorscale=DENSITY_SCALE, showscale=False,
        lighting=dict(ambient=0.55, diffuse=0.8, specular=0.35, roughness=0.5, fresnel=0.3),
        lightposition=dict(x=100, y=-200, z=1000),
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1, highlightcolor=CYAN)),
        text=np.tile([dates[d].strftime("%b %d, %Y") for d in days], (n_bins, 1)),
        customdata=z.T,
        hovertemplate="%{text}<br>Around $%{y:,.0f}<br>%{customdata:.2f}% of outcomes<extra></extra>"))
    fig.add_trace(go.Scatter3d(x=np.arange(len(days)), y=med, z=np.array(med_z) + cap * 0.02,
                               mode="lines", line=dict(color="#ffffff", width=6), name="Most likely path",
                               hovertemplate="Median $%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter3d(x=[0, len(days) - 1], y=[v0, v0], z=[0, 0], mode="lines",
                               line=dict(color=RED, width=5, dash="dash"), name="What you put in",
                               hoverinfo="skip"))
    fig.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0), showlegend=True,
        legend=dict(x=0.01, y=0.98, font=dict(color=TEXT)),
        scene=dict(
            xaxis=dict(_AXIS3D, title="", tickvals=month_idx, ticktext=[dates[days[i]].strftime("%b") for i in month_idx]),
            yaxis=dict(_AXIS3D, title="Portfolio value", tickvals=yt, ticktext=yl),
            zaxis=dict(_AXIS3D, title="% of outcomes", ticksuffix="%"),
            camera=dict(eye=dict(x=-1.35, y=-1.75, z=0.75), center=dict(x=0, y=0, z=-0.18)),
            aspectratio=dict(x=1.7, y=1.25, z=0.6)))
    return fig


def paths_3d(paths, dates, v0, n=70, seed=0):
    """A fan of sample outcomes spread out in depth, sorted and coloured by how they ended."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(paths.shape[0], n, replace=False)
    sub = paths[pick][np.argsort(paths[pick, -1])]
    ret = sub[:, -1] / v0 - 1
    span = max(abs(ret).max(), 1e-9)
    t = np.arange(sub.shape[1])
    tick_idx = [i for i in range(1, len(dates)) if dates[i].month != dates[i - 1].month]
    fig = go.Figure()
    for k, (p, r) in enumerate(zip(sub, ret)):
        c = _interp(OUTCOME_SCALE, 0.5 + r / (2 * span))
        fig.add_trace(go.Scatter3d(x=t, y=np.full_like(t, k), z=p, mode="lines", line=dict(color=c, width=3),
                                   showlegend=False,
                                   hovertemplate=f"Outcome ends at ${p[-1]:,.0f} ({r:+.0%})<extra></extra>"))
    fig.add_trace(go.Surface(x=[0, t[-1]], y=[0, n - 1], z=[[v0, v0], [v0, v0]], showscale=False, opacity=0.18,
                             colorscale=[[0, "#ffffff"], [1, "#ffffff"]], hoverinfo="skip"))
    zt, zl = _money_ticks(float(sub.min()), float(sub.max()))
    fig.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis=dict(_AXIS3D, title="", tickvals=tick_idx, ticktext=[dates[i].strftime("%b") for i in tick_idx]),
            yaxis=dict(_AXIS3D, title="Outcomes (worst → best)", showticklabels=False),
            zaxis=dict(_AXIS3D, title="Value", tickvals=zt, ticktext=zl),
            camera=dict(eye=dict(x=1.7, y=-1.35, z=0.7)), aspectratio=dict(x=1.6, y=1.2, z=0.7)))
    return fig


def _interp(scale, v):
    v = float(np.clip(v, 0, 1))
    for (a, ca), (b, cb) in zip(scale, scale[1:]):
        if v <= b:
            f = (v - a) / (b - a) if b > a else 0
            c1 = np.array([int(ca[i:i + 2], 16) for i in (1, 3, 5)])
            c2 = np.array([int(cb[i:i + 2], 16) for i in (1, 3, 5)])
            r, g, bl = (c1 + f * (c2 - c1)).astype(int)
            return f"rgb({r},{g},{bl})"
    return scale[-1][1]


def fan_2d(paths, dates, v0):
    x = list(dates)
    pct = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    fig = go.Figure()
    for i in np.random.default_rng(0).choice(paths.shape[0], 30, replace=False):
        fig.add_trace(go.Scatter(x=x, y=paths[i], mode="lines", line=dict(width=0.7, color="rgba(185,186,211,.25)"),
                                 hoverinfo="skip", showlegend=False))
    for lo, hi, name, op in [(0, 4, "Middle 90% of outcomes", 0.14), (1, 3, "Middle 50% of outcomes", 0.3)]:
        fig.add_trace(go.Scatter(x=x + x[::-1], y=np.r_[pct[hi], pct[lo][::-1]], fill="toself",
                                 fillcolor=f"rgba(139,124,255,{op})", line=dict(width=0), name=name, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=pct[2], mode="lines", line=dict(width=3, color=CYAN), name="Median",
                             customdata=np.c_[pct[0], pct[4]],
                             hovertemplate="%{x|%b %d, %Y}<br>Median $%{y:,.0f}<br>"
                                           "90% range $%{customdata[0]:,.0f} – $%{customdata[1]:,.0f}<extra></extra>"))
    fig.add_hline(y=v0, line=dict(color=RED, dash="dash", width=1.5), annotation_text="What you put in",
                  annotation_font_color=MUTED, annotation_position="bottom left")
    fig.update_layout(height=480, yaxis_tickprefix="$", yaxis_tickformat=",.0f", hovermode="x",
                      legend=dict(orientation="h", y=1.04, x=0), margin=dict(t=40, b=10, l=10, r=10))
    return fig


def outcome_histogram(results, v0, var95=None):
    """results: {label: end values}. One model -> loss/gain coloured bars; several -> overlaid outlines."""
    allv = np.concatenate(list(results.values()))
    lo, hi = np.percentile(allv, [0.2, 99.6])
    size = (hi - lo) / 90
    bins = dict(start=float(allv.min()), end=float(allv.max()), size=float(size))
    fig = go.Figure()
    if len(results) == 1:
        endv = next(iter(results.values()))
        cut = v0 - var95 if var95 is not None else v0
        for mask, name, col in [(endv <= cut, "Worst 5% of outcomes", RED),
                                ((endv > cut) & (endv < v0), "Other losses", "#a24d6a"),
                                (endv >= v0, "Gains", VIOLET)]:
            fig.add_trace(go.Histogram(x=endv[mask], xbins=bins, marker_color=col, name=name,
                                       marker_line=dict(width=0), hovertemplate="~$%{x:,.0f}: %{y} outcomes<extra></extra>"))
    else:
        for (name, endv), col in zip(results.items(), [CYAN, VIOLET]):
            fig.add_trace(go.Histogram(x=endv, xbins=bins, name=name, marker_color=col, opacity=0.55,
                                       hovertemplate=name + " ~$%{x:,.0f}: %{y}<extra></extra>"))
    fig.add_vline(x=v0, line=dict(color="#ffffff", dash="dash", width=1), annotation_text="What you put in",
                  annotation_font_color=MUTED)
    fig.update_layout(height=400, barmode="overlay", bargap=0.03, xaxis_tickprefix="$", xaxis_tickformat=",.0f",
                      xaxis_range=[lo, hi], yaxis_title="Number of outcomes",
                      legend=dict(orientation="h", y=1.06, x=0), margin=dict(t=40, b=10, l=10, r=10))
    return fig


def risk_gauge(es_pct):
    """Risk level from the average loss in the worst 5% of years (as % of the portfolio)."""
    v = es_pct * 100
    level = ("Low", CYAN) if v < 5 else ("Moderate", BLUE) if v < 15 else ("High", "#f5b14c") if v < 30 \
        else ("Very high", RED)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=v, number=dict(suffix="%", font=dict(size=40, color=TEXT)),
        title=dict(text=f"<b style='color:{level[1]}'>{level[0]} risk</b><br><span style='font-size:12px;color:{MUTED}'>"
                        "avg loss in a bad year</span>", font=dict(size=20)),
        gauge=dict(axis=dict(range=[0, 50], ticksuffix="%", tickcolor=MUTED, tickfont=dict(color=MUTED)),
                   bar=dict(color=level[1], thickness=0.28), bgcolor="rgba(255,255,255,0.04)", borderwidth=0,
                   steps=[dict(range=[0, 5], color="rgba(79,227,193,.12)"), dict(range=[5, 15], color="rgba(57,135,229,.12)"),
                          dict(range=[15, 30], color="rgba(245,177,76,.12)"), dict(range=[30, 50], color="rgba(255,92,122,.12)")])))
    fig.update_layout(height=290, margin=dict(t=70, b=10, l=30, r=30))
    return fig, level[0]


def tail_drivers(names, weight, loss_share):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=weight, y=names, orientation="h", marker_color="rgba(139,124,255,.45)",
                         name="Share of your money", hovertemplate="%{y}: %{x:.0%} of money<extra></extra>"))
    fig.add_trace(go.Bar(x=loss_share, y=names, orientation="h", marker_color="#ff7a59",
                         name="Share of the damage in bad years", hovertemplate="%{y}: %{x:.0%} of the loss<extra></extra>"))
    fig.update_layout(height=90 + 46 * len(names), xaxis_tickformat=".0%", yaxis_autorange="reversed",
                      yaxis_automargin=True, barmode="group", bargap=0.28, margin=dict(t=50, b=10, l=60, r=10),
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0))
    return fig


def corr_heatmap(corr):
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale=[[0, "#ff5c7a"], [0.5, "#1b1d33"], [1, "#4fe3c1"]],
                               text=np.round(corr.values, 2), texttemplate="%{text}",
                               hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    fig.update_layout(height=120 + 38 * len(corr), margin=dict(t=10, b=10, l=10, r=10), yaxis_autorange="reversed")
    return fig


def history_lines(prices, amounts, v0):
    growth = prices / prices.iloc[0]
    port = (growth * amounts).sum(axis=1)
    fig = go.Figure(go.Scatter(x=port.index, y=port, mode="lines", line=dict(color=CYAN, width=3),
                               name="Your portfolio"))
    for i, t in enumerate(prices.columns):
        fig.add_trace(go.Scatter(x=growth.index, y=growth[t] * v0, mode="lines", name=t,
                                 line=dict(width=1, color=SERIES[i % len(SERIES)]), opacity=0.6))
    fig.update_layout(height=400, hovermode="x unified", yaxis_tickprefix="$", yaxis_tickformat=",.0f",
                      margin=dict(t=10, b=10, l=10, r=10), legend=dict(orientation="h", y=1.06, x=0))
    return fig
