"""Centralized theme configuration and Streamlit/Plotly styling for all 5 student themes."""

from __future__ import annotations

from typing import Any
import streamlit as st

DEFAULT_THEME = "Lavender Study"

THEMES: dict[str, dict[str, Any]] = {
    "Lavender Study": {
        "name": "Lavender Study",
        "tagline": "Soft lavender workspace with muted purple accents",
        "is_dark": False,
        "bg": "#F5F3FF",
        "bg_gradient": "linear-gradient(135deg, #F5F3FF 0%, #EDE9FE 100%)",
        "sidebar_bg": "#EFEAFE",
        "card_bg": "#FFFFFF",
        "card_alt": "#F9F7FF",
        "border": "#DDD6FE",
        "accent": "#7C3AED",
        "accent_hover": "#6D28D9",
        "accent_soft": "#EDE9FE",
        "secondary_accent": "#A78BFA",
        "text": "#1E1B4B",
        "text_muted": "#5B5675",
        "shadow": "0 4px 16px rgba(109, 40, 217, 0.08)",
        "success_bg": "#ECFDF5",
        "success_text": "#065F46",
        "warning_bg": "#FFFBEB",
        "warning_text": "#92400E",
        "danger_bg": "#FEF2F2",
        "danger_text": "#991B1B",
        "chart_palette": ["#7C3AED", "#8B5CF6", "#A78BFA", "#06B6D4", "#10B981", "#F59E0B"],
        "bloom_colors": {
            "Remember": "#6366F1",
            "Understand": "#8B5CF6",
            "Apply": "#10B981",
            "Analyze": "#F59E0B",
            "Evaluate": "#EC4899",
            "Create": "#7C3AED",
        },
        "diff_colors": {"Easy": "#10B981", "Moderate": "#F59E0B", "Hard": "#EF4444"},
    },
    "Sage & Cream": {
        "name": "Sage & Cream",
        "tagline": "Calming pale sage background with warm cream cards",
        "is_dark": False,
        "bg": "#EFF5F0",
        "bg_gradient": "linear-gradient(135deg, #EFF5F0 0%, #E3EDE5 100%)",
        "sidebar_bg": "#E5EFE7",
        "card_bg": "#FCFBF7",
        "card_alt": "#F4F7F2",
        "border": "#CFE0D3",
        "accent": "#3F6E52",
        "accent_hover": "#2F563F",
        "accent_soft": "#DCECE0",
        "secondary_accent": "#6B9B7B",
        "text": "#1C2B22",
        "text_muted": "#526659",
        "shadow": "0 4px 16px rgba(47, 86, 63, 0.08)",
        "success_bg": "#E8F5EC",
        "success_text": "#1E5631",
        "warning_bg": "#FEF7E0",
        "warning_text": "#85580A",
        "danger_bg": "#FCEAEA",
        "danger_text": "#8C2D2D",
        "chart_palette": ["#3F6E52", "#6B9B7B", "#8EB897", "#D97706", "#0D9488", "#64748B"],
        "bloom_colors": {
            "Remember": "#6B9B7B",
            "Understand": "#3F6E52",
            "Apply": "#0D9488",
            "Analyze": "#D97706",
            "Evaluate": "#B45309",
            "Create": "#2F563F",
        },
        "diff_colors": {"Easy": "#4D8B62", "Moderate": "#D97706", "Hard": "#C2410C"},
    },
    "Peach Blossom": {
        "name": "Peach Blossom",
        "tagline": "Warm blush pink backdrop with soft peach accents",
        "is_dark": False,
        "bg": "#FFF1F2",
        "bg_gradient": "linear-gradient(135deg, #FFF1F2 0%, #FFE4E6 100%)",
        "sidebar_bg": "#FFE7EA",
        "card_bg": "#FFFAF8",
        "card_alt": "#FFF5F3",
        "border": "#FECDD3",
        "accent": "#D95D43",
        "accent_hover": "#B8472F",
        "accent_soft": "#FFE4D6",
        "secondary_accent": "#FB923C",
        "text": "#3B1F2B",
        "text_muted": "#7A5361",
        "shadow": "0 4px 16px rgba(217, 93, 67, 0.09)",
        "success_bg": "#ECFDF5",
        "success_text": "#065F46",
        "warning_bg": "#FFFBEB",
        "warning_text": "#92400E",
        "danger_bg": "#FEE2E2",
        "danger_text": "#991B1B",
        "chart_palette": ["#D95D43", "#FB923C", "#F43F5E", "#8B5CF6", "#14B8A6", "#64748B"],
        "bloom_colors": {
            "Remember": "#FB923C",
            "Understand": "#F472B6",
            "Apply": "#14B8A6",
            "Analyze": "#D95D43",
            "Evaluate": "#E11D48",
            "Create": "#9333EA",
        },
        "diff_colors": {"Easy": "#10B981", "Moderate": "#F59E0B", "Hard": "#E11D48"},
    },
    "Midnight Focus": {
        "name": "Midnight Focus",
        "tagline": "Deep navy dark workspace with lavender and sky highlights",
        "is_dark": True,
        "bg": "#0F172A",
        "bg_gradient": "linear-gradient(135deg, #0F172A 0%, #172038 100%)",
        "sidebar_bg": "#111C33",
        "card_bg": "#1E293B",
        "card_alt": "#263449",
        "border": "#334155",
        "accent": "#818CF8",
        "accent_hover": "#6366F1",
        "accent_soft": "#2E2A5E",
        "secondary_accent": "#38BDF8",
        "text": "#F1F5F9",
        "text_muted": "#CBD5E1",
        "shadow": "0 4px 18px rgba(0, 0, 0, 0.35)",
        "success_bg": "#064E3B",
        "success_text": "#A7F3D0",
        "warning_bg": "#78350F",
        "warning_text": "#FDE68A",
        "danger_bg": "#7F1D1D",
        "danger_text": "#FECACA",
        "chart_palette": ["#818CF8", "#38BDF8", "#A78BFA", "#34D399", "#FBBF24", "#F472B6"],
        "bloom_colors": {
            "Remember": "#38BDF8",
            "Understand": "#818CF8",
            "Apply": "#34D399",
            "Analyze": "#FBBF24",
            "Evaluate": "#F472B6",
            "Create": "#A78BFA",
        },
        "diff_colors": {"Easy": "#34D399", "Moderate": "#FBBF24", "Hard": "#F87171"},
    },
    "Ocean Breeze": {
        "name": "Ocean Breeze",
        "tagline": "Crisp pale blue workspace with teal and ocean accents",
        "is_dark": False,
        "bg": "#EFF8FF",
        "bg_gradient": "linear-gradient(135deg, #EFF8FF 0%, #E0F2FE 100%)",
        "sidebar_bg": "#E1F1FD",
        "card_bg": "#FFFFFF",
        "card_alt": "#F2FAFF",
        "border": "#BAE6FD",
        "accent": "#0284C7",
        "accent_hover": "#0369A1",
        "accent_soft": "#E0F2FE",
        "secondary_accent": "#0D9488",
        "text": "#0C2D48",
        "text_muted": "#476A86",
        "shadow": "0 4px 16px rgba(2, 132, 199, 0.08)",
        "success_bg": "#ECFDF5",
        "success_text": "#065F46",
        "warning_bg": "#FFFBEB",
        "warning_text": "#92400E",
        "danger_bg": "#FEF2F2",
        "danger_text": "#991B1B",
        "chart_palette": ["#0284C7", "#0D9488", "#38BDF8", "#6366F1", "#10B981", "#F59E0B"],
        "bloom_colors": {
            "Remember": "#38BDF8",
            "Understand": "#0284C7",
            "Apply": "#0D9488",
            "Analyze": "#F59E0B",
            "Evaluate": "#6366F1",
            "Create": "#0369A1",
        },
        "diff_colors": {"Easy": "#10B981", "Moderate": "#F59E0B", "Hard": "#EF4444"},
    },
}


def get_theme(theme_name: str | None = None) -> dict[str, Any]:
    """Return theme dictionary, defaulting safely to Lavender Study."""
    if theme_name and theme_name in THEMES:
        return THEMES[theme_name]
    return THEMES[DEFAULT_THEME]


def inject_theme_css(theme_name: str | None = None) -> dict[str, Any]:
    """Inject centralized CSS variables and component styles for the selected theme."""
    t = get_theme(theme_name)
    input_bg = t["card_alt"] if t["is_dark"] else "#FFFFFF"
    button_text = "#FFFFFF"

    css = f"""
    <style>
        :root {{
            --bg-main: {t['bg']};
            --sidebar-bg: {t['sidebar_bg']};
            --card-bg: {t['card_bg']};
            --card-alt: {t['card_alt']};
            --border-color: {t['border']};
            --accent: {t['accent']};
            --accent-hover: {t['accent_hover']};
            --accent-soft: {t['accent_soft']};
            --text-main: {t['text']};
            --text-muted: {t['text_muted']};
        }}

        /* Main app background */
        .stApp {{
            background: {t['bg_gradient']} !important;
            color: {t['text']} !important;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {t['sidebar_bg']} !important;
            border-right: 1px solid {t['border']} !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: {t['text']} !important;
        }}

        /* Typography */
        h1, h2, h3, h4, h5, h6, p, li, label, span, div {{
            color: {t['text']};
        }}
        .stCaption, [data-testid="stCaptionContainer"] * {{
            color: {t['text_muted']} !important;
        }}

        /* Cards & containers */
        .study-card {{
            background: {t['card_bg']};
            border: 1px solid {t['border']};
            border-radius: 16px;
            padding: 1.2rem 1.35rem;
            box-shadow: {t['shadow']};
            margin-bottom: 1rem;
        }}
        .study-card-soft {{
            background: {t['card_alt']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
        }}
        .hero-banner {{
            background: linear-gradient(125deg, {t['card_bg']} 0%, {t['accent_soft']} 100%);
            border: 1px solid {t['border']};
            border-radius: 20px;
            padding: 1.6rem 1.8rem;
            box-shadow: {t['shadow']};
            margin-bottom: 1.25rem;
        }}
        .kpi-card {{
            background: {t['card_bg']};
            border: 1px solid {t['border']};
            border-top: 4px solid {t['accent']};
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: {t['shadow']};
            text-align: left;
            height: 100%;
        }}
        .kpi-value {{
            font-size: 1.85rem;
            font-weight: 700;
            color: {t['text']};
            line-height: 1.2;
        }}
        .kpi-label {{
            font-size: 0.8rem;
            font-weight: 600;
            color: {t['text_muted']};
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-top: 0.3rem;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {t['text_muted']};
            margin-top: 0.25rem;
        }}
        .pill-badge {{
            display: inline-block;
            background: {t['accent_soft']};
            color: {t['accent']};
            border: 1px solid {t['border']};
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.35rem;
        }}
        .answer-box {{
            background: {t['card_bg']};
            border: 1px solid {t['border']};
            border-left: 5px solid {t['accent']};
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            box-shadow: {t['shadow']};
            line-height: 1.65;
            overflow-wrap: anywhere;
            max-width: 100%;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: {t['card_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-left: 5px solid {t['accent']} !important;
            border-radius: 14px !important;
            padding: 0.75rem 1rem !important;
            box-shadow: {t['shadow']} !important;
            overflow-wrap: anywhere !important;
        }}

        /* Buttons */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 10px !important;
            border: 1px solid {t['border']} !important;
            background-color: {t['card_bg']} !important;
            color: {t['text']} !important;
            font-weight: 600 !important;
            transition: all 0.15s ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: {t['accent']} !important;
            background-color: {t['accent_soft']} !important;
        }}
        .stButton > button[kind="primary"] {{
            background-color: {t['accent']} !important;
            color: {button_text} !important;
            border-color: {t['accent']} !important;
        }}
        .stButton > button[kind="primary"] * {{
            color: {button_text} !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: {t['accent_hover']} !important;
            border-color: {t['accent_hover']} !important;
        }}

        /* Inputs, textareas, selectboxes */
        .stTextInput input, .stTextArea textarea, .stNumberInput input {{
            background-color: {input_bg} !important;
            color: {t['text']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
        }}
        div[data-baseweb="select"] > div {{
            background-color: {input_bg} !important;
            border-color: {t['border']} !important;
            border-radius: 10px !important;
        }}
        div[data-baseweb="select"] * {{
            color: {t['text']} !important;
        }}

        /* Tabs & Expanders */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {t['card_bg']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 0.45rem 0.9rem;
            color: {t['text']};
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {t['accent']} !important;
            color: #FFFFFF !important;
            border-color: {t['accent']} !important;
        }}
        .stTabs [aria-selected="true"] * {{
            color: #FFFFFF !important;
        }}
        details[data-testid="stExpander"] {{
            background-color: {t['card_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
        }}

        /* Dataframes / tables */
        [data-testid="stDataFrame"], [data-testid="stTable"] {{
            background-color: {t['card_bg']} !important;
            border-radius: 12px !important;
            border: 1px solid {t['border']} !important;
        }}

        /* File uploader */
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {t['card_alt']} !important;
            border: 1.5px dashed {t['accent']} !important;
            border-radius: 14px !important;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    return t


def style_plotly_figure(fig: Any, theme_name: str | None = None, height: int = 360) -> Any:
    """Apply consistent theme colors, background, and typography to any Plotly figure."""
    t = get_theme(theme_name)
    grid_color = "rgba(148, 163, 184, 0.22)" if t["is_dark"] else "rgba(100, 116, 139, 0.14)"
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=t["text"], family="Inter, Segoe UI, sans-serif", size=12),
        title_font=dict(color=t["text"], size=15),
        height=height,
        margin=dict(l=24, r=24, t=48, b=28),
        legend=dict(font=dict(color=t["text"]), bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=grid_color, zerolinecolor=grid_color, tickfont=dict(color=t["text"]))
    fig.update_yaxes(gridcolor=grid_color, zerolinecolor=grid_color, tickfont=dict(color=t["text"]))
    return fig
