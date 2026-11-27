"""Monte Carlo Portfolio Risk Simulator: Streamlit web app.

Run locally:  streamlit run app.py

Flow: 1) pick stocks by category   2) $ per stock (total + weights computed)
      3) choose a model (historical replay / GBM / compare) and run 20,000 simulations.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mcrisk.engine import gbm_params, metrics, simulate_gbm, simulate_portfolio, tail_contributions
from mcrisk.market import DataUnavailable, fetch_prices
from mcrisk.universe import CATEGORIES, CATEGORY_ICONS, NAMES, label
from webui import cards, charts
from webui.theme import CSS, SERIES

N_SIMS, HORIZON, YEARS = 20_000, 252, 10
DEFAULT_AMOUNT = 10_000
MODELS = {
    "replay": "🔁 Historical replay",
    "gbm": "📐 GBM (Geometric Brownian Motion)",
    "compare": "⚖️ Compare both",
}

st.set_page_config(page_title="Monte Carlo Portfolio Risk", page_icon="📈", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
ss = st.session_state
money = cards.money


def md_money(x):
    return money(x).replace("$", r"\$")


def show(fig):
    # Streamlit installs its own Plotly template as the global default, so apply ours explicitly,
    # and theme=None stops Streamlit restyling the chart on top.
    # The frontend also fills any unset background with the theme colour, so set them explicitly.
    fig.update_layout(template="mcdark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


def step(num, title, sub):
    st.markdown(f'<div class="step"><div class="num">{num}</div><h2>{title}</h2></div>'
                f'<p class="sub">{sub}</p>', unsafe_allow_html=True)


@st.cache_data(ttl=6 * 3600, show_spinner="Downloading 10 years of prices from Yahoo Finance...")
def load_prices(tickers):
    return fetch_prices(list(tickers), years=YEARS)


@st.cache_data(max_entries=6, show_spinner=False)
def run_model(model, log_returns, amounts, tickers):
    sim = simulate_gbm if model == "gbm" else simulate_portfolio
    res = sim(log_returns, amounts, tickers, HORIZON, N_SIMS)
    return res, metrics(res), tail_contributions(res, 0.95)


def clear_all():
    for c in CATEGORIES:
        ss[f"pick_{c}"] = []
    ss["custom"] = ""


def fill_all(tickers):
    for t in tickers:
        ss[f"amt_{t}"] = int(ss.get("quick_fill", DEFAULT_AMOUNT))


# ================================================================ HERO
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Monte Carlo portfolio simulator</div>
  <h1>Build your portfolio.<br>See 20,000 futures.</h1>
  <p>Pick your stocks, decide how much goes into each, and we'll play out {N_SIMS:,} possible versions
     of the next 12 months using {YEARS} years of real market data, so you can see what you could gain,
     and what you could lose, before you invest.</p>
  <div class="chips"><span class="chip">📊 {YEARS} years of daily prices</span>
    <span class="chip">🎲 {N_SIMS:,} simulated years</span>
    <span class="chip">🔁 Historical replay &amp; 📐 GBM</span>
    <span class="chip">🏔️ 3D risk landscape</span></div>
</div>
""", unsafe_allow_html=True)

# ================================================================ STEP 1
step(1, "Pick your stocks", "Tap as many as you like in any category. Your picks from every tab "
                            "go into one portfolio.")
tabs = st.tabs([f"{CATEGORY_ICONS[c]} {c}" for c in CATEGORIES] + ["➕ Other"])
for tab, c in zip(tabs, CATEGORIES):
    with tab:
        st.pills(c, list(CATEGORIES[c]), selection_mode="multi", format_func=label,
                 key=f"pick_{c}", label_visibility="collapsed")
with tabs[-1]:
    st.text_input("Any Yahoo Finance ticker, comma separated", key="custom",
                  placeholder="e.g. UBER, SHOP, VOO, ASML")

custom = [t.strip().upper() for t in ss.get("custom", "").split(",") if t.strip()]
tickers = list(dict.fromkeys([t for c in CATEGORIES for t in (ss.get(f"pick_{c}") or [])] + custom))

if not tickers:
    st.info("👆 Tap a few stocks above to start building your portfolio.")
    st.stop()
if len(tickers) > 15:
    st.warning("That's a lot of stocks! Keeping the first 15.")
    tickers = tickers[:15]

b1, b2 = st.columns([5, 1])
b1.markdown(f'<div class="basket"><b>🧺 Your basket ({len(tickers)})</b>&nbsp; '
            + "".join(f'<span class="tk">{t}</span>' for t in tickers) + "</div>", unsafe_allow_html=True)
b2.button("Clear all", on_click=clear_all, use_container_width=True)

# ================================================================ STEP 2
step(2, "How much do you want to put in each?", "Type a dollar amount for each stock. "
                                                "We add it up and work out the weights for you.")
for t in tickers:
    ss.setdefault(f"amt_{t}", DEFAULT_AMOUNT)

q1, q2, _ = st.columns([2, 2, 3])
q1.number_input("Quick fill: amount per stock ($)", min_value=0, step=1_000, value=DEFAULT_AMOUNT,
                key="quick_fill", format="%d")
q2.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
q2.button("Put this in every stock", on_click=fill_all, args=(tickers,), use_container_width=True)

pre_total = sum(ss[f"amt_{t}"] for t in tickers) or 1
cols = st.columns(3)
for i, t in enumerate(tickers):
    with cols[i % 3], st.container(border=True):
        st.markdown(f"<div style='font-size:1.25rem;font-weight:800;color:#fff'>{t}</div>"
                    f"<div style='color:#9a9bb5;margin-bottom:.4rem'>{NAMES.get(t, 'Custom ticker')}</div>",
                    unsafe_allow_html=True)
        st.number_input(f"Amount in {t} ($)", min_value=0, max_value=50_000_000, step=1_000,
                        format="%d", key=f"amt_{t}", label_visibility="collapsed")
        wt = ss[f"amt_{t}"] / pre_total
        st.progress(min(wt, 1.0), text=f"{wt:.1%} of portfolio")

amounts = {t: ss[f"amt_{t}"] for t in tickers}
total = sum(amounts.values())
if total <= 0:
    st.warning("Put some money in at least one stock.")
    st.stop()

alloc = pd.DataFrame({"Amount": amounts, "Weight": {t: a / total for t, a in amounts.items()}})
alloc = alloc[alloc["Amount"] > 0]
top = alloc["Weight"].idxmax()
s1, s2 = st.columns([1, 2])
with s1:
    st.markdown(f"""<div class="glass total"><div class="lbl">Total initial investment</div>
        <div class="big">{money(total)}</div>
        <div class="lbl">{len(alloc)} holdings · largest: <b style="color:#fff">{top}</b>
        ({alloc['Weight'].max():.0%})</div></div>""", unsafe_allow_html=True)
with s2:
    pie = go.Figure(go.Pie(labels=alloc.index, values=alloc["Amount"], hole=0.65, sort=False,
                           marker=dict(colors=SERIES, line=dict(color="#07080f", width=3)),
                           textinfo="label+percent", textfont=dict(color="#fff"),
                           hovertemplate="%{label}: $%{value:,.0f}<extra></extra>"))
    pie.update_layout(height=270, margin=dict(t=0, b=0, l=0, r=0), showlegend=False,
                      annotations=[dict(text=f"<b>{money(total)}</b>", showarrow=False, font=dict(size=18))])
    show(pie)

# ================================================================ STEP 3
step(3, f"Run {N_SIMS:,} simulations", "Choose how the future is generated, then let it rip.")
model = st.radio("Simulation model", list(MODELS), format_func=MODELS.get, horizontal=True, key="model")
if model == "replay":
    st.markdown(f"""<div class="explain"><b>🔁 Historical replay: "the past, reshuffled"</b>
<ol><li>We take the last {YEARS} years of real daily price moves for your stocks.</li>
<li>We build <b>one possible future year</b> by stitching together random stretches of those real days
    (about a week at a time), with all your stocks moving together exactly as they did that day.</li>
<li>Repeat <b>{N_SIMS:,} times</b>, then measure the risk across all {N_SIMS:,} outcomes.</li></ol>
<div style="margin-top:.5rem">✅ Keeps real crashes and real "everything falls together" days.
 ⚠️ Can only repeat what already happened.</div></div>""", unsafe_allow_html=True)
elif model == "gbm":
    st.markdown(f"""<div class="explain"><b>📐 GBM: the classic textbook model</b>
<ol><li>From {YEARS} years of data we measure each stock's <b>average growth rate</b> (drift, μ), how much it
    <b>wiggles</b> (volatility, σ), and how the stocks <b>move together</b> (correlation).</li>
<li>Each simulated day, every stock grows by its drift plus a random, bell-curve-shaped shock
    (correlated between stocks), i.e. a random walk on a log scale.</li>
<li>Repeat for 252 trading days, <b>{N_SIMS:,} times</b>.</li></ol>
<div style="margin-top:.5rem">✅ Smooth, well understood, used in option pricing (Black-Scholes).
 ⚠️ Assumes a bell curve, so it tends to <b>underestimate crashes</b>.</div></div>""", unsafe_allow_html=True)
    st.latex(r"\frac{dS_t}{S_t} = \mu\,dt + \sigma\,dW_t \quad\Longrightarrow\quad "
             r"S_{t+\Delta t} = S_t \exp\!\Big[\big(\mu - \tfrac{\sigma^2}{2}\big)\Delta t + \sigma\sqrt{\Delta t}\,Z\Big]")
else:
    st.markdown(f"""<div class="explain"><b>⚖️ Compare both:</b> we run {N_SIMS:,} historical-replay years
<i>and</i> {N_SIMS:,} GBM years for the same portfolio, and put them side by side. The gap between them
shows how much the bell-curve assumption changes the risk picture. The detailed results below use the
historical replay.</div>""", unsafe_allow_html=True)

held = list(alloc.index)
try:
    prices, failed, first_dates = load_prices(tuple(sorted(held)))
except DataUnavailable:
    st.error("Couldn't get price data for your picks. Either the symbols aren't on Yahoo Finance "
             "(check the spelling, e.g. BRK-B), or Yahoo is temporarily unavailable. Please try again in a minute.")
    st.stop()
if failed:
    st.error(f"No data found for {', '.join(failed)}. Check the symbol (Yahoo format, e.g. BRK-B). "
             "These are left out of the simulation.")
held = [t for t in held if t in prices.columns]
if prices.empty or not held:
    st.stop()
prices = prices[held]
start, end = prices.index[0], prices.index[-1]
years_avail = (end - start).days / 365.25
if years_avail < YEARS - 0.5:
    late = [f"{t} (from {first_dates[t]:%b %Y})" for t in held if first_dates[t] > start - pd.Timedelta(days=5)]
    st.warning(f"Only {years_avail:.1f} years of history are shared by all your picks, because "
               f"{', '.join(late)} started trading more recently. The simulation uses that shorter window.")

log_rets = np.log(prices / prices.shift(1)).dropna()
amt_vec = alloc.loc[held, "Amount"].to_numpy(dtype=float)
v0 = amt_vec.sum()
run_key = (tuple(held), tuple(amt_vec), model)

clicked = st.button(f"🚀  Run {N_SIMS:,} simulations", type="primary", use_container_width=True, key="run_sim")
if not clicked and ss.get("last_run") != run_key:
    st.stop()
ss.last_run = run_key

with st.spinner(f"Simulating {N_SIMS:,} possible years..."):
    main_model = "gbm" if model == "gbm" else "replay"
    res, m, contrib = run_model(main_model, log_rets.to_numpy(), amt_vec, tuple(held))
    if model == "compare":
        res_g, m_g, _ = run_model("gbm", log_rets.to_numpy(), amt_vec, tuple(held))

# ================================================================ RESULTS
model_name = MODELS[main_model].split(" ", 1)[1]
st.markdown(f"""<div class="results"><h3>🎯 What could happen to your {money(v0)} over the next 12 months</h3>
<p>{N_SIMS:,} simulated years · {model_name} · based on {start:%b %Y} – {end:%b %Y}</p></div>""",
            unsafe_allow_html=True)

st.markdown(cards.scenario_cards(m), unsafe_allow_html=True)
st.caption(f"These outcomes are built from {start:%Y}–{end:%Y}. If that was an unusually strong stretch for your "
           "picks, the good and typical years will look rosier than the future may be. The bad-year numbers "
           "are the more reliable guide.")

# ---- compare section
if model == "compare":
    st.markdown("### ⚖️ Historical replay vs GBM")
    rows = [("🙂 Typical year ends at", "median_end", False), ("😬 Bad year (1 in 20) ends at", None, False),
            ("💥 Average of the worst 1 in 20 years", "ES_95", True), ("🎲 Chance of losing money", "prob_loss", "pct"),
            ("📉 Chance of losing 10%+", "prob_loss_10", "pct"), ("🌊 Typical dip during the year", "median_drawdown", "pct")]

    def fmt(mm, key, kind):
        if key is None:
            return money(mm["initial"] - mm["VaR_95"])
        if kind == "pct":
            return f"{mm[key]:.0%}"
        return money(mm["initial"] - mm[key]) if kind else money(mm[key])

    comp = pd.DataFrame({"Historical replay": [fmt(m, k, kd) for _, k, kd in rows],
                         "GBM": [fmt(m_g, k, kd) for _, k, kd in rows]}, index=[r[0] for r in rows])
    c1, c2 = st.columns([2, 3])
    c1.dataframe(comp, use_container_width=True)
    gap = (m["ES_95"] - m_g["ES_95"]) / max(m_g["ES_95"], 1)
    if gap > 0.05:
        c1.markdown(f"**Takeaway:** in really bad years, the historical replay loses **{gap:.0%} more** than GBM "
                    "predicts. Real markets have fatter tails (more crashes) than a bell curve allows.")
    elif gap < -0.05:
        c1.markdown(f"**Takeaway:** here GBM is **{-gap:.0%} more pessimistic** about bad years than the replay. "
                    "This history was calmer than its overall volatility suggests.")
    else:
        c1.markdown("**Takeaway:** both models give a similar picture of bad years for this portfolio.")
    with c2:
        show(charts.outcome_histogram({"Historical replay": res.paths[:, -1], "GBM": res_g.paths[:, -1]}, v0))

# ---- visuals
st.markdown("### 🏔️ See all 20,000 futures")
dates = [end] + list(pd.bdate_range(end + pd.Timedelta(days=1), periods=HORIZON))
t1, t2, t3, t4 = st.tabs(["🏔️ 3D probability landscape", "🌌 3D outcome paths", "📈 Range over time",
                          "📊 Where you end up"])
with t1:
    st.caption("Each slice is one future day. The height shows how many of the 20,000 outcomes sit at each value: "
               "the white line is the most likely path. Watch the mountain flatten and widen: that's uncertainty "
               "growing. **Drag to rotate, scroll to zoom.**")
    show(charts.landscape_3d(res.paths, dates, v0))
with t2:
    st.caption("70 sample outcomes, lined up from worst (front) to best (back). Red ones end below what you put in "
               "(the white plane); cyan ones end above it. **Drag to rotate.**")
    show(charts.paths_3d(res.paths, dates, v0))
with t3:
    show(charts.fan_2d(res.paths, dates, v0))
with t4:
    show(charts.outcome_histogram({"": res.paths[:, -1]}, v0, m["VaR_95"]))

# ---- odds + gauge
st.markdown("### 🎲 Your odds, in plain English")
o1, o2 = st.columns([3, 2])
gain_n, waffle_html = cards.waffle(m)
with o1:
    st.markdown(f'<div class="glass"><div class="story">If you could live the next year <b>100 times</b>…</div>'
                f'<div class="bignum" style="margin:.5rem 0 .9rem">{gain_n} <span style="font-size:1.1rem;'
                f'color:#9a9bb5;font-weight:500">of them end with more money than you started with</span></div>'
                f'{waffle_html}</div>', unsafe_allow_html=True)
with o2:
    gauge, level = charts.risk_gauge(m["ES_95"] / v0)
    show(gauge)
    st.caption("Risk level = average loss in the worst 1-in-20 years, as a share of your money. "
               "Low < 5% · Moderate 5–15% · High 15–30% · Very high > 30%.")

st.markdown("### 🎢 The bumpy ride")
d1, d2 = st.columns([3, 2])
d1.markdown(f'<div class="glass">{cards.bumpy_ride(m)}</div>', unsafe_allow_html=True)
with d2:
    st.metric("Typical dip during the year", f"-{m['median_drawdown']:.0%}", money(-m["median_drawdown"] * v0),
              delta_color="off")
    st.metric("Rough-year dip (1 in 20)", f"-{m['p95_drawdown']:.0%}", money(-m["p95_drawdown"] * v0),
              delta_color="off")

# ---- who drives the risk
st.markdown("### 🔍 Which stocks hurt most in bad years?")
share = contrib / contrib.sum() if contrib.sum() > 0 else np.zeros_like(contrib)
order = np.argsort(-contrib)
names = [held[i] for i in order]
r1, r2 = st.columns([3, 2])
with r1:
    show(charts.tail_drivers(names, (amt_vec / v0)[order], share[order]))
with r2:
    worst = names[0]
    w_share, w_wt = share[order][0], (amt_vec / v0)[order][0]
    hedges = [held[i] for i in range(len(held)) if contrib[i] <= 0]
    txt = (f"In the worst 1-in-20 years, <b>{worst}</b> does the most damage: it's <b>{w_wt:.0%}</b> of your "
           f"money but causes <b>{w_share:.0%}</b> of the loss.")
    if hedges:
        txt += f"<br><br>🛡️ <b>{', '.join(hedges)}</b> held up or gained in those years, cushioning the blow."
    st.markdown(f"<div class='glass story'>{txt}</div>", unsafe_allow_html=True)
    st.caption("When the orange bar is longer than the purple one, that stock adds more risk than its size suggests.")

# ---- technical
with st.expander("🧮 For the finance folks: full risk table"):
    tech = pd.DataFrame({
        "Value": [money(m["VaR_95"]), money(m["ES_95"]), money(m["VaR_99"]), money(m["ES_99"]),
                  money(m["mean_end"]), money(m["median_end"]), f"{m['prob_loss']:.1%}",
                  f"{m['median_drawdown']:.1%}", f"{m['p95_drawdown']:.1%}"],
        "Meaning": ["Loss not exceeded in 95% of simulated years", "Average loss in the worst 5% of years",
                    "Loss not exceeded in 99% of simulated years", "Average loss in the worst 1% of years",
                    "Mean ending value", "Median ending value", "Share of years ending below the start",
                    "Median within-year max drawdown", "95th percentile within-year max drawdown"],
    }, index=["VaR 95%", "Expected Shortfall 95%", "VaR 99%", "Expected Shortfall 99%", "Mean", "Median",
              "P(loss)", "Max drawdown (median)", "Max drawdown (95th pct)"])
    st.dataframe(tech, use_container_width=True)
    stats = pd.DataFrame({"Invested": [money(a) for a in amt_vec], "Weight": [f"{w:.1%}" for w in amt_vec / v0],
                          "Avg loss in worst 5% of years": [money(c) for c in contrib]}, index=held)
    st.dataframe(stats, use_container_width=True)

if model in ("gbm", "compare"):
    with st.expander("📐 GBM inputs estimated from history"):
        _, _, mu_ann, sig_ann = gbm_params(log_rets.to_numpy())
        st.dataframe(pd.DataFrame({"Drift μ (per year)": [f"{x:.1%}" for x in mu_ann],
                                   "Volatility σ (per year)": [f"{x:.1%}" for x in sig_ann]}, index=held),
                     use_container_width=True)
        if len(held) > 1:
            st.markdown("**How your stocks move together (correlation)**")
            show(charts.corr_heatmap(log_rets.corr()))

with st.expander(f"📜 How these holdings did over the last {years_avail:.0f} years"):
    show(charts.history_lines(prices, amt_vec, v0))
    st.caption(f"Each line shows {money(v0)} invested on {start:%b %d, %Y} (buy-and-hold, dividends reinvested).")

st.markdown("<div style='text-align:center;color:#74769a;margin:2.5rem 0 1rem;font-size:.85rem'>"
            "Data: Yahoo Finance · Educational tool, not investment advice.</div>", unsafe_allow_html=True)
