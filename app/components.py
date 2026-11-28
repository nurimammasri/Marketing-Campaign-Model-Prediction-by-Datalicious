"""Shared loaders, theme tokens and chart helpers for the dashboard.

Every page imports from here so the artefacts are loaded once per session and
all pages share one visual language.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import config as cfg  # noqa: E402
from src import data as data_mod  # noqa: E402

# --------------------------------------------------------------------------- #
# Theme tokens
#
# The categorical slots below are a validated colourblind-safe order: every
# adjacent pair clears a CVD Delta E of 8 and a normal-vision Delta E of 15 on a
# white surface. Four of the six sit under 3:1 contrast against white, so each
# chart that uses them also ships direct value labels or an expandable table -
# colour never carries meaning on its own here.
# --------------------------------------------------------------------------- #
SERIES = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
]

PRIMARY = SERIES[0]
SECONDARY = SERIES[1]

SEQUENTIAL = [
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1b64be",
    "#0e3d7e",
]

STATUS = {
    "good": "#0aac23",
    "warning": "#fbb315",
    "serious": "#f18a59",
    "critical": "#dc3c3d",
}

INK = "#191919"
INK_MUTED = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
SURFACE = "#ffffff"

RESPONSE_COLORS = {"No Response": SERIES[0], "Response": SERIES[1]}

FONT_FAMILY = 'Inter, system-ui, -apple-system, "Segoe UI", sans-serif'

# Page chrome. Charts keep a pure white surface because the palette above was
# validated against white; the page itself sits on a cooler tint so the white
# cards read as raised.
PAGE_BG = "#f4f7fb"
CARD_BORDER = "#e3eaf3"
BRAND_DARK = "#0f2d52"
BRAND_MID = "#1d4e89"


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --brand-dark: #0f2d52;
  --brand-mid: #1d4e89;
  --brand: #257de0;
  --ink: #16202e;
  --ink-muted: #647387;
  --card-border: #e3eaf3;
  --page-bg: #f4f7fb;
  --radius: 14px;
  --shadow: 0 1px 2px rgba(15,45,82,.05), 0 10px 28px -14px rgba(15,45,82,.22);
}

/* Set the UI typeface on the document root only and let it inherit. Targeting
   Streamlit's own class names here is what breaks its icons: the chevrons and
   toggles are glyphs in an icon font, so any rule that reaches those spans
   makes them render as their literal names ("keyboard_double_arrow_right"). */
html, body { font-family: Inter, system-ui, -apple-system, "Segoe UI", sans-serif; }
button, input, textarea, select { font-family: inherit; }

/* Belt and braces: restore the icon font wherever Streamlit draws a glyph. */
[data-testid="stIconMaterial"],
[data-testid="stExpanderToggleIcon"],
[data-testid="stSidebarCollapseButton"] span,
[data-testid="stSidebarCollapsedControl"] span,
span.material-icons, span.material-icons-outlined,
span[class*="material-symbols"], span[translate="no"] {
  font-family: "Material Symbols Rounded", "Material Symbols Outlined",
               "Material Icons" !important;
}

[data-testid="stAppViewContainer"] { background: var(--page-bg); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
#MainMenu, footer { visibility: hidden; }

/* Compact by default: tight gutters, small gaps, no wasted vertical space. */
.block-container { padding: 1rem 2.2rem 2rem; max-width: 1500px; }
[data-testid="stVerticalBlock"] { gap: .5rem; }
[data-testid="stHorizontalBlock"] { gap: .65rem; }
[data-testid="stElementContainer"]:empty { display: none; }

h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.015em; }
p, li { color: #35445a; font-size: .885rem; line-height: 1.55; margin-bottom: .35rem; }
hr { margin: .85rem 0 !important; }

/* ---------------- hero banner ---------------- */
.hero {
  background: linear-gradient(118deg, var(--brand-dark) 0%, var(--brand-mid) 54%, var(--brand) 100%);
  border-radius: 14px;
  padding: .95rem 1.25rem 1rem;
  margin-bottom: .75rem;
  color: #fff;
  box-shadow: 0 14px 28px -20px rgba(15,45,82,.75);
  position: relative;
  overflow: hidden;
}
.hero::after {
  content: "";
  position: absolute;
  right: -60px; top: -110px;
  width: 240px; height: 240px;
  border-radius: 50%;
  background: rgba(255,255,255,.08);
}
.hero .eyebrow {
  font-size: .64rem; font-weight: 700; letter-spacing: .15em;
  text-transform: uppercase; color: rgba(255,255,255,.7); margin-bottom: .2rem;
}
.hero h1 {
  color: #fff; font-size: 1.42rem; font-weight: 800;
  margin: 0 0 .18rem 0; line-height: 1.2; letter-spacing: -0.02em;
  display: flex; align-items: center; gap: .55rem;
}
.hero p { color: rgba(255,255,255,.84); margin: 0; font-size: .85rem; max-width: 86ch; }

/* ---------------- section heading ---------------- */
.section { margin: 1.05rem 0 .1rem; }
.section h3 {
  font-size: 1rem; font-weight: 700; margin: 0 0 .1rem;
  display: flex; align-items: center; gap: .5rem;
}
.section h3 .ico {
  width: 24px; height: 24px; flex: 0 0 24px;
  display: inline-flex; align-items: center; justify-content: center;
  border-radius: 7px; font-size: .82rem;
  background: linear-gradient(135deg, #e8f1fd, #d6e7fb);
  box-shadow: inset 0 0 0 1px rgba(37,125,224,.14);
}
.section p { color: var(--ink-muted); font-size: .82rem; margin: 0 0 .15rem; }

/* ---------------- metric cards ---------------- */
[data-testid="stMetric"] {
  background: #fff;
  border: 1px solid var(--card-border);
  border-radius: 11px;
  padding: .62rem .8rem .58rem;
  box-shadow: 0 1px 2px rgba(15,45,82,.05), 0 6px 16px -12px rgba(15,45,82,.3);
  transition: transform .14s ease, box-shadow .14s ease;
}
[data-testid="stMetric"]:hover {
  transform: translateY(-2px);
  box-shadow: 0 2px 4px rgba(15,45,82,.06), 0 14px 26px -14px rgba(15,45,82,.34);
}
[data-testid="stMetricLabel"] p {
  font-size: .67rem !important; font-weight: 600 !important;
  letter-spacing: .07em; text-transform: uppercase; color: var(--ink-muted) !important;
  margin-bottom: 0 !important;
}
[data-testid="stMetricValue"] {
  font-size: 1.4rem !important; font-weight: 700 !important;
  color: var(--ink) !important; letter-spacing: -.02em; line-height: 1.25;
}
[data-testid="stMetricDelta"] { font-size: .72rem !important; font-weight: 600; padding-top: 0 !important; }
[data-testid="stMetricDelta"] svg { height: .85rem; width: .85rem; }

/* ---------------- chart cards ---------------- */
[data-testid="stPlotlyChart"] {
  background: #fff;
  border: 1px solid var(--card-border);
  border-radius: 12px;
  padding: .45rem .6rem .2rem;
  box-shadow: 0 1px 2px rgba(15,45,82,.05), 0 6px 16px -12px rgba(15,45,82,.3);
  transition: box-shadow .16s ease;
}
[data-testid="stPlotlyChart"]:hover {
  box-shadow: 0 2px 4px rgba(15,45,82,.06), 0 16px 30px -16px rgba(15,45,82,.36);
}

/* ---------------- verdict card (single prediction) ---------------- */
.verdict {
  border-radius: 14px; padding: .85rem 1.05rem .9rem; color: #fff;
  box-shadow: 0 12px 26px -18px rgba(15,45,82,.8);
  position: relative; overflow: hidden;
}
.verdict.go   { background: linear-gradient(120deg, #0b6b18, #12a02a 60%, #22bb3c); }
.verdict.stop { background: linear-gradient(120deg, #2b3a4e, #4a5a70 60%, #67798f); }
.verdict .lab {
  font-size: .62rem; font-weight: 700; letter-spacing: .16em;
  text-transform: uppercase; opacity: .78;
}
.verdict .big { font-size: 1.9rem; font-weight: 800; line-height: 1.1; margin: .1rem 0 .15rem; }
.verdict .sub { font-size: .8rem; opacity: .9; margin: 0; }
/* the global paragraph ink would otherwise win over the inherited white */
.verdict p, .verdict div, .verdict b { color: #fff; }
.verdict .row { display: flex; gap: 1.1rem; margin-top: .55rem; flex-wrap: wrap; }
.verdict .row div { font-size: .75rem; opacity: .95; }
.verdict .row b { display: block; font-size: .98rem; font-weight: 700; }

/* ---------------- readout chips ---------------- */
.chips { display: flex; flex-wrap: wrap; gap: .35rem; margin: .1rem 0 .4rem; }
.chips .chip {
  font-size: .72rem; font-weight: 600; padding: .22rem .55rem; border-radius: 7px;
  background: #eef4fc; color: var(--brand-dark); border: 1px solid rgba(37,125,224,.16);
}
.chips .chip.warn { background: #fff3e4; color: #8a4b12; border-color: rgba(244,114,48,.22); }
.chips .chip.good { background: #e8f8ea; color: #0b6b18; border-color: rgba(10,172,35,.22); }

/* ---------------- tables, tabs, expanders ---------------- */
[data-testid="stDataFrame"], [data-testid="stDataFrameResizable"] {
  border-radius: 12px; overflow: hidden; border: 1px solid var(--card-border);
}
[data-testid="stExpander"] {
  background: #fff; border: 1px solid var(--card-border);
  border-radius: 11px; box-shadow: 0 1px 2px rgba(15,45,82,.04);
}
[data-testid="stExpander"] summary { font-weight: 600; font-size: .85rem; padding: .4rem .75rem; }

.stTabs [data-baseweb="tab-list"] { gap: .3rem; border-bottom: 1px solid var(--card-border); }
.stTabs [data-baseweb="tab"] {
  height: 36px; padding: 0 .95rem; border-radius: 9px 9px 0 0;
  font-weight: 600; font-size: .86rem; color: var(--ink-muted);
}
.stTabs [aria-selected="true"] { color: var(--brand) !important; background: #fff; }

[data-testid="stForm"] {
  background: #fff; border: 1px solid var(--card-border);
  border-radius: 12px; padding: .85rem 1rem .7rem;
  box-shadow: 0 1px 2px rgba(15,45,82,.05), 0 6px 16px -12px rgba(15,45,82,.3);
}
[data-testid="stForm"] label p { font-size: .78rem !important; font-weight: 600; color: var(--ink-muted); }
[data-testid="stWidgetLabel"] p { font-size: .8rem !important; }
[data-testid="stSlider"] { padding-top: .15rem; }

/* compact chips used for the form sub-headings */
.subhead {
  font-size: .72rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase;
  color: var(--brand-mid); margin: .55rem 0 .15rem; display: flex; align-items: center; gap: .4rem;
}

.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {
  border-radius: 10px; font-weight: 600; border: 1px solid var(--card-border);
}
[data-testid="stFormSubmitButton"] button {
  background: linear-gradient(135deg, var(--brand-mid), var(--brand));
  border: none; color: #fff; padding: .55rem 1.6rem;
  box-shadow: 0 8px 18px -10px rgba(37,125,224,.9);
}

[data-testid="stAlert"] { border-radius: 12px; border: 1px solid var(--card-border); }

/* ---------------- sidebar ---------------- */
[data-testid="stSidebar"] {
  background: #fff; border-right: 1px solid var(--card-border);
}
[data-testid="stSidebarNav"] a { border-radius: 9px; font-weight: 500; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .35rem; }
.sidebar-brand {
  background: linear-gradient(135deg, var(--brand-dark), var(--brand));
  color: #fff; border-radius: 11px; padding: .7rem .8rem; margin-bottom: .35rem;
}
.sidebar-brand .k { font-size: .6rem; letter-spacing: .15em; text-transform: uppercase; opacity: .75; }
.sidebar-brand .t { font-size: .88rem; font-weight: 700; line-height: 1.3; margin-top: .1rem; }
.sidebar-note { font-size: .74rem; color: var(--ink-muted); line-height: 1.5; margin: 0; }
.sidebar-facts {
  display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .45rem;
}
.sidebar-facts span, .sidebar-facts a {
  font-size: .68rem; font-weight: 600; padding: .16rem .42rem;
  border-radius: 6px; background: #eef4fc; color: var(--brand-dark);
  border: 1px solid rgba(37,125,224,.16); text-decoration: none;
}
.sidebar-facts a:hover { background: #e2edfb; }

/* ---------------- misc ---------------- */
hr { border-color: var(--card-border) !important; }
[data-testid="stCaptionContainer"] p { color: var(--ink-muted); font-size: .85rem; }
.pill {
  display: inline-block; padding: .2rem .62rem; border-radius: 999px;
  font-size: .73rem; font-weight: 600; letter-spacing: .02em;
  background: #eaf2fd; color: #1b5bab; margin-right: .35rem;
}
</style>
"""


def plotly_layout(**overrides) -> dict:
    """Recessive chrome, readable ink, no chart junk."""
    layout = {
        "font": {"family": FONT_FAMILY, "size": 13, "color": INK},
        "paper_bgcolor": SURFACE,
        "plot_bgcolor": SURFACE,
        # Bottom margin leaves room for category tick labels; without it Plotly
        # clips them against the card edge.
        "margin": {"l": 10, "r": 16, "t": 52, "b": 44},
        "title": {"font": {"size": 16, "color": INK}, "x": 0, "xanchor": "left"},
        "xaxis": {
            "gridcolor": GRID,
            "linecolor": BASELINE,
            "zerolinecolor": BASELINE,
            "tickfont": {"color": INK_MUTED, "size": 12},
            "title": {"font": {"color": INK_MUTED, "size": 12}},
        },
        "yaxis": {
            "gridcolor": GRID,
            "linecolor": BASELINE,
            "zerolinecolor": BASELINE,
            "tickfont": {"color": INK_MUTED, "size": 12},
            "title": {"font": {"color": INK_MUTED, "size": 12}},
        },
        # Right-aligned so it never collides with the left-aligned chart title.
        "legend": {
            "font": {"color": INK_MUTED, "size": 11},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "right",
            "x": 1,
            "title": {"text": ""},
        },
        "hoverlabel": {"font": {"family": FONT_FAMILY, "size": 12}},
        "colorway": SERIES,
        "bargap": 0.28,
    }
    layout.update(overrides)
    return layout


def style_bars(fig, radius: int = 4):
    """4px rounded data-ends and a 2px surface gap between adjacent fills."""
    fig.update_traces(
        marker_line_color=SURFACE,
        marker_line_width=2,
        selector=dict(type="bar"),
    )
    try:
        fig.update_traces(marker_cornerradius=radius, selector=dict(type="bar"))
    except Exception:
        # Older plotly builds do not expose cornerradius; the chart is still fine.
        pass
    return fig


# --------------------------------------------------------------------------- #
# Page scaffolding
# --------------------------------------------------------------------------- #
def configure_page(title: str, icon: str = "📊") -> None:
    st.set_page_config(
        page_title=f"{title} · Marketing Campaign",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(
    title: str,
    subtitle: str,
    icon: str = "",
    eyebrow: str = "Marketing Campaign Analytics",
) -> None:
    """Gradient hero band at the top of every page."""
    icon_html = f"<span>{icon}</span>" if icon else ""
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">{eyebrow}</div>
          <h1>{icon_html}{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, caption: str = "", icon: str = "") -> None:
    """Compact section heading with an icon chip, in place of a bare `####`."""
    icon_html = f'<span class="ico">{icon}</span>' if icon else ""
    caption_html = f"<p>{caption}</p>" if caption else ""
    st.markdown(
        f'<div class="section"><h3>{icon_html}{title}</h3>{caption_html}</div>',
        unsafe_allow_html=True,
    )


def subhead(title: str, icon: str = "") -> None:
    """Small uppercase label for groups of form fields."""
    icon_html = f"<span>{icon}</span>" if icon else ""
    st.markdown(
        f'<div class="subhead">{icon_html}{title}</div>', unsafe_allow_html=True
    )


def pill(text: str) -> str:
    return f'<span class="pill">{text}</span>'


REPO_URL = (
    "https://github.com/nurimammasri/"
    "Marketing-Campaign-Model-Prediction-by-Datalicious"
)


def sidebar_about() -> None:
    """One compact card: what the app does, which model, where the code lives."""
    meta = load_metadata()
    model = meta.get("model_name", "—") if meta else "—"
    trained = meta.get("trained_at", "")[:10] if meta else ""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
              <div class="k">Datalicious</div>
              <div class="t">Marketing Campaign<br>Response Prediction</div>
            </div>
            <p class="sidebar-note">Who to contact in the next campaign, and what
            that targeting is worth.</p>
            <div class="sidebar-facts">
              <span>🌲 {model}</span><span>🗓 {trained}</span>
              <a href="{REPO_URL}" target="_blank">↗ GitHub</a>
            </div>
            """,
            unsafe_allow_html=True,
        )


def missing_artifacts_notice() -> bool:
    """Tell the user how to build the model instead of throwing a traceback."""
    required = [cfg.MODEL_PATH, cfg.PREPROCESSOR_PATH, cfg.METADATA_PATH]
    absent = [p.name for p in required if not p.exists()]
    if not absent:
        return False
    st.error(
        "Model artefacts are missing: "
        + ", ".join(f"`{name}`" for name in absent)
        + ".\n\nBuild them first by running `python scripts/train.py` "
        "from the repository root."
    )
    return True


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(cfg.MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_preprocessor():
    from src.preprocess import Preprocessor

    return Preprocessor.load()


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    if not cfg.METADATA_PATH.exists():
        return {}
    return json.loads(cfg.METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    if not cfg.METRICS_PATH.exists():
        return {}
    return json.loads(cfg.METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_comparison() -> pd.DataFrame:
    if not cfg.COMPARISON_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(cfg.COMPARISON_PATH)


@st.cache_data(show_spinner=False)
def load_raw() -> pd.DataFrame:
    return data_mod.load_raw()


@st.cache_data(show_spinner=False)
def load_clean() -> pd.DataFrame:
    return data_mod.clean(data_mod.load_raw())


@st.cache_data(show_spinner=False)
def load_engineered() -> pd.DataFrame:
    """Cleaned data plus every derived column, with readable category labels."""
    preprocessor = load_preprocessor()
    return preprocessor.engineer_only(load_clean())


@st.cache_data(show_spinner=False)
def load_test_predictions() -> pd.DataFrame:
    path = cfg.REPORTS_DIR / "test_predictions.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_threshold_curve() -> pd.DataFrame:
    path = cfg.REPORTS_DIR / "threshold_curve.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_shap_payload() -> dict:
    from src import explain as explain_mod

    if not cfg.SHAP_PATH.exists():
        return {}
    return explain_mod.load_shap()


@st.cache_data(show_spinner=False)
def load_segments() -> pd.DataFrame:
    """RFM scores and segment labels for every customer."""
    from src import segmentation

    engineered = load_engineered()
    rfm = segmentation.add_rfm_scores(segmentation.build_rfm(engineered))
    labels, _, _ = segmentation.kmeans_clusters(rfm)
    rfm["KMeans_Cluster"] = labels
    return rfm


@st.cache_data(show_spinner=False)
def load_cluster_diagnostics() -> pd.DataFrame:
    from src import segmentation

    return segmentation.cluster_diagnostics(
        segmentation.build_rfm(load_engineered())
    )


# --------------------------------------------------------------------------- #
# Small formatting helpers
# --------------------------------------------------------------------------- #
def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def response_label(df: pd.DataFrame) -> pd.Series:
    return df[cfg.TARGET].map({0: "No Response", 1: "Response"})
