"""Single visual theme shared by every chart, table and card."""
import plotly.graph_objects as go
import plotly.io as pio

INK = "#1f2a44"
TEXT = "#334155"
MUTED = "#64748b"
GRID = "#e9edf5"
AXIS = "#cbd3e1"
SURFACE = "#f5f7fb"
BORDER = "#e3e8f0"

BLUE = "#2563eb"
ROSE = "#e11d48"
TEAL = "#0d9488"
AMBER = "#f59e0b"
VIOLET = "#7c3aed"
EMERALD = "#059669"

UP, DOWN = EMERALD, ROSE
LONG, SHORT, SPREAD = EMERALD, ROSE, AMBER
# Mid-tone slate: readable on both light and dark backgrounds.
PRICE = "#7c8aa5"
OPEN_INTEREST = TEAL
OPTIONS = VIOLET
CYCLES = [AMBER, TEAL, VIOLET, ROSE]
CURRENT_CYCLE = BLUE
FONT = "Inter, 'Segoe UI', system-ui, sans-serif"


def rgba(color: str, alpha: float) -> str:
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


pio.templates["cot"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, size=14, color=MUTED),
    colorway=[BLUE, ROSE, TEAL, AMBER, VIOLET, EMERALD],
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    hovermode="x unified", dragmode=False, bargap=0.25,
    hoverlabel=dict(font_size=13, bgcolor="white", bordercolor=BORDER, font_color=INK),
    legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font_size=14, bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=0, r=8, t=10, b=0),
    xaxis=dict(showgrid=False, showline=True, linecolor=AXIS, ticks="outside", tickcolor=AXIS, ticklen=4,
               tickfont_color=MUTED, fixedrange=True, zeroline=False),
    yaxis=dict(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, fixedrange=True, automargin=True),
))
pio.templates.default = "cot"
