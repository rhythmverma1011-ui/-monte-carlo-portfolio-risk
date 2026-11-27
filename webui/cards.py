"""Plain-language HTML blocks: scenario cards, the 100-years waffle, the 'bumpy ride' story."""


def money(x):
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


def scenario_cards(m):
    v0 = m["initial"]
    cards = [
        ("🚀", "Great year", "1 in 10 chance of doing even better", m["p90_end"], "#4fe3c1", "90th percentile"),
        ("🙂", "Typical year", "the middle outcome: half do better, half worse", m["median_end"], "#8b7cff", "median"),
        ("😬", "Bad year", "1 in 20 chance of doing this badly or worse", v0 - m["VaR_95"], "#f5b14c",
         "Value at Risk · 95%"),
        ("💥", "Really bad year", "the average of the worst 1 in 20 years", v0 - m["ES_95"], "#ff5c7a",
         "Expected Shortfall · 95%"),
    ]
    html = ['<div class="scen">']
    for emo, ttl, odds, val, col, tech in cards:
        chg = val - v0
        word = "gain" if chg >= 0 else "loss"
        html.append(f'<div class="sc" style="--accent:{col}"><div class="emo">{emo}</div>'
                    f'<div class="ttl">{ttl}</div><div class="odds">{odds}</div>'
                    f'<div class="val">{money(val)}</div>'
                    f'<div class="chg">{word} of <b>{money(abs(chg))}</b> ({chg / v0:+.0%})</div>'
                    f'<div class="tech">{tech}</div></div>')
    html.append("</div>")
    return "".join(html)


def waffle(m):
    """100 squares = 100 possible years, coloured by how they end."""
    big = round(m["prob_loss_10"] * 100)
    small = max(round(m["prob_loss"] * 100) - big, 0)
    gain = 100 - big - small
    colors = ["#ff5c7a"] * big + ["#f5b14c"] * small + ["#8b7cff"] * gain
    cells = "".join(f'<i style="background:{c};box-shadow:0 0 8px {c}55"></i>' for c in colors)
    legend = (f'<span class="legend-dot" style="background:#8b7cff"></span><b>{gain}</b> make money&nbsp;&nbsp; '
              f'<span class="legend-dot" style="background:#f5b14c"></span><b>{small}</b> lose a little (under 10%)&nbsp;&nbsp; '
              f'<span class="legend-dot" style="background:#ff5c7a"></span><b>{big}</b> lose 10% or more')
    return gain, f'<div class="waffle">{cells}</div><div class="story" style="margin-top:.8rem">{legend}</div>'


def bumpy_ride(m):
    v0 = m["initial"]
    typ, bad = m["median_drawdown"], m["p95_drawdown"]
    return (f'<div class="story">Even when a year ends well, the ride there is rarely smooth. '
            f'In a <b>typical year</b>, your portfolio will at some point be about <b>{typ:.0%} below its '
            f'high</b> (roughly <b>{money(typ * v0)}</b> on paper) before recovering.<br><br>'
            f'In a <b>rough year (1 in 20)</b>, that dip reaches <b>{bad:.0%}</b> (about <b>{money(bad * v0)}</b>).'
            f'<br><br>💡 <i>Ask yourself: could you watch that happen without panic-selling?</i></div>')
