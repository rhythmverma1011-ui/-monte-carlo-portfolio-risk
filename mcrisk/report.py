"""Charts (PNG) and a Markdown summary report."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Validated categorical slots 1-3 (blue, orange, aqua); red reserved for VaR exceptions.
COLORS = {"normal": "#2a78d6", "student_t": "#eb6834", "bootstrap": "#1baf7a"}
LABELS = {"normal": "Normal", "student_t": "Student-t", "bootstrap": "Bootstrap"}
CRITICAL = "#e34948"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "text.parse_math": False,  # keep "$" literal in labels
})


def _money(x, _=None):
    return f"${x/1e3:,.0f}k" if abs(x) >= 1e3 else f"${x:,.0f}"


def fan_chart(paths, value, out, model="normal"):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    t = np.arange(paths.shape[1])
    c = COLORS[model]
    for lo, hi, a in [(1, 99, 0.15), (5, 95, 0.25), (25, 75, 0.4)]:
        ax.fill_between(t, np.percentile(paths, lo, axis=0), np.percentile(paths, hi, axis=0),
                        color=c, alpha=a, linewidth=0, label=f"{lo}-{hi}th pct")
    ax.plot(t, np.median(paths, axis=0), color=c, linewidth=2, label="Median")
    ax.axhline(value, color=INK2, linewidth=1, linestyle="--")
    ax.set(title=f"Simulated portfolio value ({LABELS[model]} model)", xlabel="Trading days ahead")
    ax.yaxis.set_major_formatter(_money)
    ax.legend(loc="upper left", ncol=4, fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def pnl_distribution(pnls, var_es, out, alpha=0.99):
    """pnls: {model: pnl array}; var_es: {model: (VaR, ES)}."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lo = min(np.percentile(p, 0.05) for p in pnls.values())
    hi = max(np.percentile(p, 99.95) for p in pnls.values())
    bins = np.linspace(lo, hi, 120)
    for m, p in pnls.items():
        ax.hist(p, bins=bins, histtype="step", linewidth=2, color=COLORS[m], density=True,
                label=f"{LABELS[m]}  VaR {_money(var_es[m][0])} · ES {_money(var_es[m][1])}")
        ax.axvline(-var_es[m][0], color=COLORS[m], linewidth=1.2, linestyle="--")
    ax.set(title=f"Horizon P&L distribution with {alpha:.0%} VaR (dashed)", xlabel="P&L",
           ylabel="Density")
    ax.xaxis.set_major_formatter(_money)
    ax.set_yticks([])
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def backtest_chart(bt, out, model, alpha=0.99):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(bt.index, bt["return"] * 100, color="#b5b4ae", linewidth=0.7, label="Daily return")
    ax.plot(bt.index, -bt["VaR"] * 100, color=COLORS[model], linewidth=1.5,
            label=f"-{alpha:.0%} VaR ({LABELS[model]})")
    exc = bt[bt["exception"]]
    ax.scatter(exc.index, exc["return"] * 100, s=22, color=CRITICAL, zorder=3,
               edgecolor="#fcfcfb", linewidth=1, label=f"Exception ({len(exc)})")
    ax.set(title=f"Out-of-sample 1-day VaR backtest: {LABELS[model]}", ylabel="Return (%)")
    ax.legend(loc="lower left", ncol=3, fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def stress_chart(stress, out):
    names = list(stress)
    es = [stress[n]["ES"] for n in names]
    vr = [stress[n]["VaR"] for n in names]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(y + 0.2, vr, height=0.36, color=COLORS["normal"], label="VaR")
    ax.barh(y - 0.2, es, height=0.36, color=COLORS["student_t"], label="Expected Shortfall")
    for yi, v in zip(y - 0.2, es):
        ax.text(v, yi, f"  {_money(v)}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, names); ax.invert_yaxis()
    ax.xaxis.set_major_formatter(_money)
    ax.grid(axis="y", visible=False)
    ax.set(title="Stressed horizon loss by scenario")
    ax.set_xlim(0, max(es) * 1.15)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def write_markdown(path, cfg, summaries, param_var, ci, contrib, bt_results, stress, shocks):
    a = int(round(cfg["alpha"] * 100))
    L = [f"# Monte Carlo Portfolio Risk Report", "",
         f"- Portfolio value: {_money(cfg['value'])} | horizon: {cfg['horizon']} trading days | "
         f"simulations: {cfg['n_sims']:,} | confidence: {a}%",
         f"- Data: {cfg['data_desc']}",
         "- Weights: " + ", ".join(f"{k} {v:.0%}" for k, v in cfg["weights"].items()), "",
         "## Horizon risk by model", "",
         "| Model | Mean P&L | VaR 95 | ES 95 | VaR 99 | ES 99 | P(loss) | Median max DD |",
         "|---|---|---|---|---|---|---|---|"]
    for m, s in summaries.items():
        L.append(f"| {LABELS[m]} | {_money(s['mean_pnl'])} | {_money(s['VaR_95'])} | {_money(s['ES_95'])} | "
                 f"{_money(s['VaR_99'])} | {_money(s['ES_99'])} | {s['prob_loss']:.1%} | "
                 f"{s['median_max_drawdown']:.1%} |")
    L += ["", f"Delta-normal (analytic) {a}% VaR benchmark: {_money(param_var)}. "
          f"95% CI on the Normal-model {a}% VaR from order statistics: {_money(ci[0])} to {_money(ci[1])}.",
          "", f"![fan](fan_chart.png)", "", "![pnl](pnl_distribution.png)", "",
          f"## Where the tail risk comes from (component ES {a}%, Student-t)", "",
          "| Asset | Contribution | Share |", "|---|---|---|"]
    tot = sum(contrib.values())
    for k, v in sorted(contrib.items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {_money(v)} | {v/tot:.0%} |")
    L += ["", f"## Out-of-sample backtest (1-day {a}% VaR, rolling {cfg['window']}-day window)", "",
          "| Model | Obs | Exceptions (exp.) | Kupiec p | Christoffersen p | Cond. cov. p | Last-250 exc. | Basel zone |",
          "|---|---|---|---|---|---|---|---|"]
    for m, r in bt_results.items():
        L.append(f"| {LABELS[m]} | {r['observations']} | {r['exceptions']} ({r['expected_exceptions']:.1f}) | "
                 f"{r['kupiec_p']:.3f} | {r['christoffersen_p']:.3f} | {r['cond_coverage_p']:.3f} | "
                 f"{r['exceptions_last_250']} | {r['basel_zone']} |")
    L += ["", "p < 0.05 rejects the model: Kupiec = wrong exception frequency, Christoffersen = "
          "exceptions cluster in time.", ""]
    L += [f"![bt_{m}](backtest_{m}.png)" for m in bt_results] + [""]
    L += [f"## Stress tests ({a}%, {cfg['horizon']}-day)", "", "| Scenario | VaR | ES |", "|---|---|---|"]
    L += [f"| {n} | {_money(s['VaR'])} | {_money(s['ES'])} |" for n, s in stress.items()]
    if shocks:
        L += ["", "Instantaneous hypothetical shocks (P&L):", "", "| Shock | P&L |", "|---|---|"]
        L += [f"| {n} | {_money(v)} |" for n, v in shocks.items()]
    L += ["", "![stress](stress.png)", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")
