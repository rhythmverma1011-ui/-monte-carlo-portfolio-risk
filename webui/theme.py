"""Dark 'fintech' look: CSS for the page and a matching Plotly template."""
import plotly.graph_objects as go
import plotly.io as pio

# Dark-mode categorical steps (validated palette), plus accent gradient colours.
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
VIOLET, CYAN, BLUE, RED, AMBER = "#8b7cff", "#4fe3c1", "#3987e5", "#ff5c7a", "#f5b14c"
TEXT, MUTED, GRID = "#e9e9f2", "#9a9bb5", "rgba(255,255,255,0.07)"
# Sequential ramp for densities: dark -> violet -> blue -> cyan.
DENSITY_SCALE = [[0.0, "#0b0c1a"], [0.12, "#24195e"], [0.35, "#5b45d6"],
                 [0.6, "#3987e5"], [0.85, "#4fe3c1"], [1.0, "#d9fff6"]]
# Diverging ramp for outcomes: loss (red) -> neutral grey -> gain (cyan).
OUTCOME_SCALE = [[0.0, "#ff5c7a"], [0.5, "#6b6d86"], [1.0, "#4fe3c1"]]

pio.templates["mcdark"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, system-ui, sans-serif", color=TEXT, size=13),
    title=dict(font=dict(size=16, color=TEXT), x=0, xanchor="left"),
    colorway=SERIES,
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
    hoverlabel=dict(bgcolor="#1b1d33", bordercolor="#3a3d63", font=dict(color=TEXT)),
))
pio.templates.default = "mcdark"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {font-family: 'Inter', system-ui, sans-serif !important;}
.stApp {background:
   radial-gradient(1200px 600px at 10% -10%, rgba(91,69,214,.28), transparent 60%),
   radial-gradient(900px 500px at 100% 0%, rgba(57,135,229,.18), transparent 60%),
   #07080f;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2.2rem; max-width: 1220px;}

/* hero */
.hero {position: relative; border-radius: 28px; padding: 3rem 2.6rem 2.4rem; margin-bottom: 1.6rem;
       background: linear-gradient(135deg, rgba(139,124,255,.16), rgba(79,227,193,.06));
       border: 1px solid rgba(139,124,255,.28); overflow: hidden;
       box-shadow: 0 0 80px rgba(139,124,255,.15) inset, 0 20px 60px rgba(0,0,0,.45);}
.hero:after {content: ""; position: absolute; right: -120px; top: -120px; width: 380px; height: 380px;
       background: radial-gradient(circle, rgba(79,227,193,.35), transparent 65%); filter: blur(10px);}
.eyebrow {color: #4fe3c1; letter-spacing: .18em; font-size: .78rem; font-weight: 700; text-transform: uppercase;}
.hero h1 {font-size: 3.1rem; line-height: 1.05; margin: .6rem 0 1rem; padding: 0; font-weight: 800;
          background: linear-gradient(90deg, #ffffff 0%, #c9c1ff 45%, #4fe3c1 100%);
          -webkit-background-clip: text; background-clip: text; color: transparent;}
.hero p {color: #b9bad3; font-size: 1.12rem; max-width: 720px; margin: 0;}
.chips {margin-top: 1.4rem; display: flex; gap: .55rem; flex-wrap: wrap;}
.chip {background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); color: #dcdcf0;
       padding: .35rem .9rem; border-radius: 999px; font-size: .85rem; backdrop-filter: blur(6px);}

/* steps */
.step {display: flex; align-items: center; gap: .9rem; margin: 2.6rem 0 .25rem;}
.step .num {width: 2.4rem; height: 2.4rem; border-radius: 12px; display: grid; place-items: center;
            font-weight: 800; color: #07080f; background: linear-gradient(135deg, #8b7cff, #4fe3c1);
            box-shadow: 0 0 24px rgba(139,124,255,.45); flex: none;}
.step h2 {margin: 0; padding: 0; font-size: 1.6rem; font-weight: 700; color: #fff;}
.sub {color: #9a9bb5; margin: 0 0 1.1rem 3.3rem;}

/* glass cards */
.glass {background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.09);
   border-radius: 18px; backdrop-filter: blur(10px);}
.glass {padding: 1.2rem 1.4rem;}
.total .lbl {color: #9a9bb5; font-size: .9rem;}
.total .big {font-size: 2.7rem; font-weight: 800; line-height: 1.1; margin: .2rem 0;
             background: linear-gradient(90deg, #fff, #4fe3c1); -webkit-background-clip: text;
             background-clip: text; color: transparent;}
.basket .tk {display: inline-block; background: linear-gradient(135deg, #5b45d6, #3987e5); color: #fff;
             border-radius: 999px; padding: .18rem .75rem; margin: 0 .3rem .3rem 0; font-size: .85rem;
             font-weight: 600; box-shadow: 0 0 14px rgba(91,69,214,.45);}
.explain {background: rgba(139,124,255,.07); border: 1px solid rgba(139,124,255,.25); border-radius: 16px;
          padding: 1.1rem 1.3rem; margin: .4rem 0 1.1rem; color: #cfd0e6;}
.explain ol {margin: .5rem 0 0 1.1rem; padding: 0;}
.explain b {color: #fff;}

/* results banner */
.results {border-radius: 22px; padding: 1.6rem 1.8rem; margin: 1.8rem 0 1.2rem;
          background: linear-gradient(120deg, rgba(91,69,214,.35), rgba(57,135,229,.18) 60%, rgba(79,227,193,.12));
          border: 1px solid rgba(139,124,255,.35);}
.results h3 {margin: 0; padding: 0; color: #fff; font-size: 1.55rem; font-weight: 800;}
.results p {color: #b9bad3; margin: .3rem 0 0;}

/* scenario cards */
.scen {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: .4rem 0 1rem;}
.sc {border-radius: 20px; padding: 1.2rem 1.25rem 1.1rem; background: rgba(255,255,255,.035);
     border: 1px solid rgba(255,255,255,.09); position: relative; overflow: hidden;}
.sc:before {content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: var(--accent);
            box-shadow: 0 0 18px var(--accent);}
.sc .emo {font-size: 1.6rem;}
.sc .ttl {color: #fff; font-weight: 700; font-size: 1.05rem; margin: .35rem 0 .1rem;}
.sc .odds {color: #9a9bb5; font-size: .82rem;}
.sc .val {font-size: 1.85rem; font-weight: 800; margin: .55rem 0 .1rem; color: var(--accent);}
.sc .chg {font-size: .92rem; color: #dcdcf0;}
.sc .tech {margin-top: .7rem; font-size: .72rem; color: #74769a; text-transform: uppercase; letter-spacing: .08em;}
@media (max-width: 900px) {.scen {grid-template-columns: repeat(2, 1fr);} .hero h1 {font-size: 2.2rem;}}

/* waffle */
.waffle {display: grid; grid-template-columns: repeat(20, 1fr); gap: 5px; max-width: 520px;}
.waffle i {aspect-ratio: 1; border-radius: 4px; display: block;}
.legend-dot {display: inline-block; width: .7rem; height: .7rem; border-radius: 3px; margin-right: .35rem; vertical-align: middle;}
.bignum {font-size: 2.4rem; font-weight: 800; color: #fff; line-height: 1;}
.story {color: #cfd0e6; font-size: 1.02rem; line-height: 1.6;}
.story b {color: #fff;}

div[data-testid="stMetric"] {background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.09);
                             border-radius: 16px; padding: .9rem 1rem;}
button[kind="primary"] {font-size: 1.15rem !important; padding: .85rem 0 !important; border-radius: 14px !important;
   border: 0 !important; background: linear-gradient(90deg, #6d5cff, #3987e5 60%, #2fc9a8) !important;
   box-shadow: 0 10px 30px rgba(109,92,255,.4); transition: transform .15s ease, box-shadow .15s ease;}
button[kind="primary"]:hover {transform: translateY(-2px); box-shadow: 0 14px 38px rgba(109,92,255,.55);}
div[data-baseweb="tab-list"] {gap: .25rem;}

/* horizontal radio -> segmented buttons */
div[role="radiogroup"] {gap: .6rem; flex-wrap: wrap;}
div[role="radiogroup"] > label {background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.12);
   border-radius: 14px; padding: .65rem 1.1rem !important; margin: 0 !important; transition: all .15s ease;}
div[role="radiogroup"] > label:hover {border-color: rgba(139,124,255,.6);}
div[role="radiogroup"] > label:has(input:checked) {background: linear-gradient(135deg, rgba(109,92,255,.35), rgba(57,135,229,.25));
   border-color: #8b7cff; box-shadow: 0 0 20px rgba(139,124,255,.35);}
div[role="radiogroup"] > label > div:first-child {display: none;}   /* hide the radio circle */
div[role="radiogroup"] > label p {font-weight: 600; color: #fff;}
</style>
"""
