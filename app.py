#!/usr/bin/env python3
"""
Nepali Name Generator - Streamlit Web Interface

A beautiful and interactive web interface for generating Nepali names using 
trained neural network models.
"""

import streamlit as st
import sys
import os
import torch
from pathlib import Path
import importlib.util

try:
    from nepali_translator.translator import Converter as PackageConverter  # type: ignore
except Exception:  # pragma: no cover - handled gracefully if dependency missing
    PackageConverter = None

_converter_instance = None
_converter_error = False


def _load_nepali_converter_via_files():
    """Attempt to load the converter by manually executing the package modules."""
    spec = importlib.util.find_spec("nepali_translator")
    if not spec or not spec.origin:
        return None
    package_dir = Path(spec.origin).parent
    translator_path = package_dir / "translator.py"
    mappings_path = package_dir / "mappings.py"
    if not translator_path.exists() or not mappings_path.exists():
        return None

    # Load mappings module under the expected top-level name used in translator.py
    spec_m = importlib.util.spec_from_file_location(
        "mappings", mappings_path
    )
    if not spec_m or not spec_m.loader:
        return None
    mappings_module = importlib.util.module_from_spec(spec_m)
    sys.modules.setdefault("mappings", mappings_module)
    spec_m.loader.exec_module(mappings_module)  # type: ignore[attr-defined]

    if not (package_dir / "words_maps.txt").exists():
        # Gracefully degrade when the published package misses its word map resource.
        def _empty_word_maps():
            return {}

        setattr(mappings_module, "get_word_maps", _empty_word_maps)

    # Load translator module and instantiate the Converter class
    spec_t = importlib.util.spec_from_file_location(
        "nepali_translator_runtime", translator_path
    )
    if not spec_t or not spec_t.loader:
        return None
    translator_module = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(translator_module)  # type: ignore[attr-defined]

    converter_cls = getattr(translator_module, "Converter", None)
    if converter_cls is None:
        return None
    return converter_cls()


def get_nepali_converter():
    """Return a singleton converter instance, loading fallbacks if necessary."""
    global _converter_instance, _converter_error

    if _converter_instance is not None:
        return _converter_instance
    if _converter_error:
        return None

    try:
        if PackageConverter is not None:
            _converter_instance = PackageConverter()
            return _converter_instance

        fallback_converter = _load_nepali_converter_via_files()
        if fallback_converter is not None:
            _converter_instance = fallback_converter
            return _converter_instance
    except Exception:
        pass

    _converter_error = True
    return None

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Import project modules
from config import Config, DataConfig, TrainingConfig, SamplingConfig, SystemConfig
from models import Transformer
from data import create_datasets
from name_generation import generate_filtered_names, normalize_prefix
from settings_ui import describe_settings_changes, format_settings_summary

# Page configuration
st.set_page_config(
    page_title="Nepali Name Generator",
    page_icon="🏔️",
    layout="wide",
    # "auto": expanded on desktop, collapsed on phones so mobile visitors
    # land on the generator with the Generate button immediately tappable.
    initial_sidebar_state="auto"
)

# initialize help flag in session state
if 'show_help' not in st.session_state:
    st.session_state.show_help = False

# Custom CSS for beautiful styling
st.markdown("""
<style>
    :root {
        --text-color: #f5f7fa;
        --subtitle-color: rgba(245,247,250,0.9);
        --helper-color: rgba(255,255,255,0.72);
        --info-panel-bg: linear-gradient(180deg, rgba(17,24,39,0.95), rgba(15,23,42,0.85));
        --info-panel-text-color: rgba(255,255,255,0.95);
        --info-panel-muted-color: rgba(255,255,255,0.74);
        --info-panel-border-color: rgba(255,255,255,0.04);
        --info-panel-shadow: 0 8px 30px rgba(2,6,23,0.6);
        --progress-bar-bg: rgba(255,255,255,0.08);
        --progress-fill-bg: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        --heading-text-shadow: 0 1px 2px rgba(0,0,0,0.45);
        --name-card-text-shadow: 0 1px 2px rgba(0,0,0,0.35);
        --card-border-color: rgba(255,255,255,0.08);
        --card-box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        --card-hover-box-shadow: 0 18px 50px rgba(0,0,0,0.45);
    --divider-gradient: linear-gradient(90deg, rgba(255,255,255,0), rgba(255,255,255,0.14), rgba(255,255,255,0));
        --surface-card-bg: rgba(17,25,40,0.72);
        --surface-card-border: rgba(255,255,255,0.08);
        --surface-card-shadow: 0 18px 45px rgba(2,6,23,0.45);
        --surface-card-hover: 0 22px 55px rgba(2,6,23,0.55);
        --badge-bg: rgba(78,204,196,0.15);
        --badge-text: #4ECDC4;
        --empty-state-bg: rgba(15,23,42,0.75);
        --empty-state-border: rgba(78,204,196,0.3);
        --tip-bg: rgba(15,23,42,0.72);
        --tip-border: rgba(255,255,255,0.04);
    }

    /* Base typography and theme-aware defaults */
    body, .stApp {
        font-family: Inter, "Segoe UI", Roboto, Arial, sans-serif;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
        color: var(--text-color);
    }

    /* Header: simplified flexbox for perfect centering */
    .main-header {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 0.5rem;
        background: linear-gradient(90deg, #FF8A8A, #4ECDC4, #5CC8E6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin: 0 auto 0.6rem auto;
        letter-spacing: -0.3px;
        width: fit-content;
    }

    .subtitle {
        text-align: center;
        color: var(--subtitle-color);
        font-size: 1.06rem;
        margin-bottom: 1.2rem;
    }

    /* Hero wrapper to constrain header and controls so they visually center together */
    .hero {
        max-width: 680px;
        width: 100%;
        margin: 0 auto;
        text-align: center;
        box-sizing: border-box;
        padding: 0 1rem;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
    }

    /* Constrain header and subtitle to the hero width so the button aligns visually */
    .main-header, .subtitle {
        width: 100%;
        text-align: center;
        margin-left: auto;
        margin-right: auto;
    }

    /* Force button container and button to center properly */
    .hero .stButton,
    .hero div[data-testid="stVerticalBlock"] > div > div,
    .hero div[data-testid="baseButton-secondary"] {
        width: 100% !important;
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        text-align: center !important;
    }

    /* CTA block to keep button and helper text perfectly centered together */
    .cta {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 0.5rem;
        width: fit-content;
        margin: 0 auto 1rem auto;
        text-align: center;
    }
    .cta .helper {
        color: var(--helper-color);
        font-size: 0.95rem;
        line-height: 1.35;
        max-width: 640px;
    }

    /* Overview metrics and feature highlights */

    /* Name tiles - premium glass gradients */
    .name-card {
        position: relative;
        /* Self-contained saturated gradient (like male/female cards) so the
           white card text is readable on any page background/theme. */
        background: linear-gradient(135deg, #0f766e 0%, #2563eb 100%);
        border: 1px solid var(--card-border-color);
        color: #ffffff;
        padding: 0.9rem 1rem;
        border-radius: 14px;
        margin: 0.5rem 0.35rem;
        text-align: center;
        font-size: 1.08rem;
        font-weight: 700;
        box-shadow: var(--card-box-shadow);
        text-shadow: var(--name-card-text-shadow);
        backdrop-filter: blur(6px);
        -webkit-backdrop-filter: blur(6px);
        transition: transform 0.22s ease, box-shadow 0.22s ease, filter 0.22s ease;
        min-height: 52px;
    }

    .male-card { background: linear-gradient(135deg, #00D2FF 0%, #3A47D5 100%); }
    .female-card { background: linear-gradient(135deg, #FF6CAB 0%, #7366FF 100%); }
    .name-card:hover { transform: translateY(-6px) scale(1.015); box-shadow: var(--card-hover-box-shadow); filter: saturate(1.05); }

    /* Light blocks (stats, sidebar, generation info) should have dark text */
    .stats-container, .generation-info, .sidebar-content {
        background: #ffffff;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        color: #0f1723; /* dark text for light panels */
        border: 1px solid #e6e9ee;
    }

    .generation-info { border-left: 4px solid #007bff; background: #f1f9ff; }

    /* Buttons - simple, robust centering */
    .stButton > button {
        position: relative !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 0.55rem !important;
        padding: 0.85rem 2.2rem !important;
        border-radius: 16px !important;
        font-weight: 700 !important;
        letter-spacing: 0.28px !important;
        text-transform: uppercase;
        border: 1px solid rgba(255,255,255,0.12) !important;
        background: rgba(255,255,255,0.05) !important;
        color: var(--text-color) !important;
        box-shadow: 0 12px 28px rgba(2,6,23,0.28) !important;
        transition: transform 0.18s ease, box-shadow 0.18s ease, background 0.18s ease !important;
        overflow: hidden !important;
    }

    .stButton > button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 18px 38px rgba(2,6,23,0.32) !important;
        background: rgba(255,255,255,0.09) !important;
    }

    .stButton > button:active {
        transform: translateY(0) scale(0.98) !important;
        box-shadow: 0 10px 22px rgba(2,6,23,0.25) !important;
    }

    .stButton > button:focus-visible {
        outline: 2px solid rgba(78,204,196,0.6) !important;
        outline-offset: 2px !important;
    }

    .generate-button-wrapper .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        background-size: 200% 200% !important;
        color: #ffffff !important;
        padding: 1.5rem 4.2rem !important;
        font-size: 1.35rem !important;
        font-weight: 800 !important;
        border: none !important;
        border-radius: 30px !important;
        letter-spacing: 0.5px !important;
        box-shadow: 0 25px 60px rgba(102, 126, 234, 0.4), 0 0 0 1px rgba(255,255,255,0.1) inset !important;
        animation: gradientFlow 8s ease infinite, buttonGlow 3s ease-in-out infinite;
        isolation: isolate;
        position: relative !important;
        overflow: hidden !important;
        text-transform: none !important;
        min-width: 280px !important;
    }

    .generate-button-wrapper .stButton > button p {
        margin: 0 !important;
        text-transform: none !important;
        letter-spacing: 0.3px;
        font-weight: 800;
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        color: #ffffff !important;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
        font-size: inherit;
    }

    .generate-button-wrapper .stButton > button::before {
        content: "";
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: left 0.8s ease;
    }

    .generate-button-wrapper .stButton > button::after {
        content: "";
        position: absolute;
        inset: -8px;
        border-radius: 28px;
        background: radial-gradient(circle at top, rgba(255,255,255,0.55), rgba(255,255,255,0.05));
        opacity: 0.45;
        filter: blur(18px);
        z-index: -1;
        transition: opacity 0.32s ease, filter 0.32s ease;
        animation: buttonAura 4.6s ease-in-out infinite;
    }

    .generate-button-wrapper .stButton > button:hover {
        transform: translateY(-10px) scale(1.06) !important;
        box-shadow: 0 40px 80px rgba(102, 126, 234, 0.5) !important;
        background: linear-gradient(135deg, #7c3aed 0%, #a855f7 100%) !important;
    }

    .generate-button-wrapper .stButton > button:hover::before {
        left: 100%;
    }

    .generate-button-wrapper .stButton > button:hover::after {
        opacity: 0.8;
        filter: blur(25px);
    }

    .generate-button-wrapper .stButton > button:active {
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 20px 50px rgba(102, 126, 234, 0.4) !important;
    }

    /* Generate area styling */
    .generate-card {
        display: flex;
        gap: 1rem;
        align-items: center;
    }

    .info-panel {
        background: var(--info-panel-bg);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        color: var(--info-panel-text-color);
        box-shadow: var(--info-panel-shadow);
        border: 1px solid var(--info-panel-border-color);
        font-weight: 500;
        line-height: 1.35;
    }

    .info-panel .muted { color: var(--info-panel-muted-color); font-weight: 400; font-size: 0.95rem; }

    .summary-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 1rem;
        margin: 1rem 0 1.5rem;
    }

    .summary-card {
        background: var(--surface-card-bg);
        border: 1px solid var(--surface-card-border);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: var(--surface-card-shadow);
        display: flex;
        flex-direction: column;
        gap: 0.35rem;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }

    .summary-card:hover {
        transform: translateY(-3px);
        box-shadow: var(--surface-card-hover);
    }

    .summary-header {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.16rem;
        color: rgba(255,255,255,0.78);
    }


    .summary-value {
        font-size: 1.2rem;
        font-weight: 700;
        color: inherit;
    }

    .summary-caption {
        font-size: 0.9rem;
        color: var(--helper-color);
        line-height: 1.35;
    }

    .empty-state {
        background: var(--empty-state-bg);
        border: 1px solid var(--empty-state-border);
        border-radius: 18px;
        padding: 2.4rem 2rem;
        text-align: center;
        max-width: 720px;
        margin: 1.4rem auto 0;
        box-shadow: var(--surface-card-shadow);
        color: var(--text-color);
    }

    .empty-state h3 {
        font-size: 1.6rem;
        margin-bottom: 0.6rem;
    }

    .empty-state p {
        font-size: 0.98rem;
        color: var(--helper-color);
        margin-bottom: 0;
    }

    .tips-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
        gap: 1rem;
        margin: 1rem 0 0;
    }

    .tip-card {
        background: var(--tip-bg);
        border: 1px solid var(--tip-border);
        border-radius: 16px;
        padding: 1.2rem 1.3rem;
        box-shadow: var(--surface-card-shadow);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }

    .tip-card:hover {
        transform: translateY(-3px);
        box-shadow: var(--surface-card-hover);
    }

    .tip-card h4 {
        margin: 0 0 0.4rem 0;
        font-size: 1.05rem;
        font-weight: 700;
    }

    .tip-card p {
        margin: 0;
        font-size: 0.95rem;
        line-height: 1.45;
        color: var(--helper-color);
    }

    /* Remove duplicate/conflicting button styles */

    /* Center info panel content and match height with button area */
    .generate-card { align-items: center; display: flex; gap: 1rem; justify-content: center; }
    .info-panel { display: flex; align-items: center; justify-content: center; }

    /* Ensure markdown and text widgets inherit correct color depending on container */
    .stMarkdownContainer, div[data-testid="stVerticalBlock"], [data-testid*="markdown"] {
        color: inherit !important;
    }

    /* Headings: inherit color and subtle shadow for legibility */
    h1, h2, h3, h4, h5, h6 {
        color: inherit;
        text-shadow: var(--heading-text-shadow);
        margin: 0.25rem 0;
    }

    /* Animations and micro-interactions (kept) */
    .skeleton { background: linear-gradient(90deg, #e6e6e6 25%, #dddddd 50%, #e6e6e6 75%); background-size: 200% 100%; animation: loading 1.5s infinite; border-radius: 8px; }
    @keyframes loading { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }
    @keyframes gradientFlow { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
    @keyframes buttonAura { 0%, 100% { opacity: 0.35; transform: scale(0.96); } 50% { opacity: 0.8; transform: scale(1.06); } }
    @keyframes buttonGlow { 0%, 100% { box-shadow: 0 25px 60px rgba(102, 126, 234, 0.4); } 50% { box-shadow: 0 30px 70px rgba(102, 126, 234, 0.6); } }

    /* Name cards: center text and ensure consistent vertical alignment */
    .name-card { transition: all 0.28s cubic-bezier(0.4, 0, 0.2, 1); cursor: pointer; display: flex; align-items: center; justify-content: center; min-height: 52px; }
    .name-card:hover { transform: translateY(-6px) scale(1.02); box-shadow: var(--card-hover-box-shadow); }

    .typing-animation { border-right: 2px solid #FF6B6B; animation: blink 1s infinite; white-space: nowrap; overflow: hidden; }
    @keyframes blink { 0%,50% { border-color: #FF6B6B; } 51%,100% { border-color: transparent; } }

    .progress-bar { width: 100%; height: 8px; background-color: var(--progress-bar-bg); border-radius: 4px; overflow: hidden; margin: 1rem 0; }
    .progress-fill { height: 100%; background: var(--progress-fill-bg); border-radius: 4px; animation: progress 2s ease-in-out; }
    @keyframes progress { 0% { width: 0%; } 100% { width: 100%; } }

    .name-reveal { animation: fadeInUp 0.6s ease-out forwards; opacity: 0; transform: translateY(20px); }
    .name-static { opacity: 1; transform: translateY(0); }
    .name-reveal:nth-child(1) { animation-delay: 0.08s; }
    .name-reveal:nth-child(2) { animation-delay: 0.16s; }
    .name-reveal:nth-child(3) { animation-delay: 0.24s; }
    .name-reveal:nth-child(4) { animation-delay: 0.32s; }
    .name-reveal:nth-child(5) { animation-delay: 0.40s; }
    @keyframes fadeInUp { to { opacity: 1; transform: translateY(0); } }

    /* small utility adjustments */
    .names-container { display: block; max-width: 1200px; margin: 0 auto; padding: 0 1rem; }
    .stats-container strong, .generation-info strong { font-weight: 700; }

    /* Ensure stats/info panels take full width of the sidebar column and align text nicely */
    .stats-container, .generation-info { width: 100%; box-sizing: border-box; }

    /* Reduce default top padding added by Streamlit so hero sits closer to the top */
    div[data-testid="stAppViewContainer"],
    div[data-testid="stAppViewContainer"] > div,
    div[data-testid="stAppViewContainer"] > div > div,
    div[data-testid="root"] > div > div {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    /* Also reduce .block-container top padding */
    .main .block-container { padding-top: 0.4rem !important; }

    /* Top hero slight nudge */
    .hero.hero-top { margin-top: 0.25rem; }

    /* Section divider under hero */
    .section-divider { height: 1px; width: 92%; max-width: 900px; margin: 1rem auto 1.6rem; background: var(--divider-gradient); border-radius: 999px; }

    /* Nudge first markdown container up if Streamlit still applies spacing */
    div[data-testid="stMarkdownContainer"]:first-of-type {
        margin-top: 0 !important;
        padding-top: 0 !important;
    }

    /* --- Theme safety ---------------------------------------------------
       The theme is pinned to dark in .streamlit/config.toml, and the rules
       below give the app its own dark surfaces so headings, cards and
       buttons stay readable even if a visitor switches Streamlit theme.
       (Previously the CSS assumed dark text variables on whatever
       background the visitor's theme provided, which rendered white text
       on white in light mode.) */
    .stApp {
        background: radial-gradient(1200px 700px at 50% -10%, #16263f 0%, #0b1220 55%) !important;
        color: #f5f7fa !important;
    }
    [data-testid="stHeader"] { background: transparent !important; }
    section[data-testid="stSidebar"] {
        background: #0f172a !important;
        color: #f5f7fa !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {
        color: #f5f7fa !important;
    }
    .subtitle { color: rgba(245,247,250,0.88) !important; }
    .generated-heading {
        color: #f5f7fa !important;
        text-align: center;
        font-size: 1.9rem;
        font-weight: 800;
        margin: 1.2rem 0 0.6rem 0;
    }
    .empty-state, .summary-card, .tip-card, .info-panel { color: #f5f7fa !important; }
    .empty-state p, .summary-caption, .tip-card p { color: rgba(245,247,250,0.82) !important; }
    [data-testid="stExpander"] details {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        border-radius: 12px;
    }
    [data-testid="stExpander"] summary { color: #f5f7fa !important; }

    /* Primary (Generate) button: gradient with white text in any theme.
       Streamlit renders the button outside the .generate-button-wrapper
       markdown div, so target the primary button kind directly. */
    button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 30px !important;
        padding: 1.1rem 3.2rem !important;
        font-size: 1.25rem !important;
        font-weight: 800 !important;
        text-transform: none !important;
        min-width: min(320px, 90vw) !important;
        width: min(440px, 100%) !important;
        box-shadow: 0 20px 50px rgba(102, 126, 234, 0.4) !important;
    }
    button[kind="primary"] p { color: #ffffff !important; margin: 0 !important; }
    .st-key-generate {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
    }
    .st-key-generate .stButton {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
    }
    /* Centre the Live update toggle and the split action buttons. */
    .st-key-live_update,
    .st-key-apply_settings,
    .st-key-generate_more,
    .st-key-generate_more_old,
    .st-key-revert_settings {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
    }
    .st-key-live_update label p { color: #f5f7fa !important; font-weight: 600; }
    .batch-caption {
        text-align: center;
        color: rgba(245,247,250,0.82);
        font-size: 0.95rem;
        margin: 0.2rem 0 0.8rem 0;
    }
    button[kind="primary"]:hover {
        background: linear-gradient(135deg, #7c3aed 0%, #a855f7 100%) !important;
    }

    /* Download button: explicit dark surface, readable in any theme. */
    [data-testid="stDownloadButton"] > button {
        background: #16263f !important;
        color: #f5f7fa !important;
        border: 1px solid rgba(78,204,196,0.55) !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        text-transform: none !important;
    }
    [data-testid="stDownloadButton"] > button p { color: #f5f7fa !important; }
    [data-testid="stDownloadButton"] > button:hover { background: #1d3355 !important; }

    /* "Existing name" badge shown when the only-new filter is off. */
    .name-card { flex-direction: column; gap: 0.3rem; }
    .existing-badge {
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.08rem;
        text-transform: uppercase;
        background: rgba(0,0,0,0.35);
        color: #ffffff;
        border: 1px solid rgba(255,255,255,0.45);
        border-radius: 999px;
        padding: 0.12rem 0.55rem;
    }

    /* Phone layout: smaller hero, full-width Generate, tighter cards. */
    @media (max-width: 640px) {
        .main-header { font-size: 2.1rem !important; }
        .subtitle { font-size: 0.98rem !important; }
        .generated-heading { font-size: 1.5rem; }
        button[kind="primary"] {
            min-width: 0 !important;
            width: min(320px, 90vw) !important;
            padding: 1rem 1.2rem !important;
            font-size: 1.1rem !important;
        }
        .name-card { font-size: 1rem; margin: 0.35rem 0; }
        .empty-state { padding: 1.6rem 1.1rem; }
    }
    </style>
""", unsafe_allow_html=True)

# Note: JavaScript for typing/reveal removed to avoid script tags rendering as text in Streamlit.
# Animations are handled by CSS-only rules in the stylesheet above.

@st.cache_resource
def load_model_and_data(gender_preference):
    """Load the trained model and prepare data with caching."""
    try:
        # Get data files based on gender preference
        if gender_preference.lower() == "male":
            data_files = ["data/male.txt"]
            model_dir = "models/male_finetuned"
        elif gender_preference.lower() == "female":
            data_files = ["data/female.txt"]
            model_dir = "models/female_finetuned"
        else:  # "both"
            data_files = ["data/male.txt", "data/female.txt"]
            model_dir = "models/best_results"

        # Load training data for vocabulary and block_size (use same data as training)
        temp_config = Config(data=DataConfig(input_files=data_files))
        train_dataset, _ = create_datasets(data_files, temp_config.data, use_lowercase=True)

        # Get model parameters
        vocab_size = train_dataset.get_vocab_size()
        block_size = train_dataset.get_output_length()

        # Initialize model
        model_config = Config().model
        model_config.vocab_size = vocab_size
        model_config.block_size = block_size

        model = Transformer(model_config)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model.to(device)

        # Load trained weights
        model_path = os.path.join(model_dir, "model.pt")
        if not os.path.exists(model_path):
            model_path = os.path.join(model_dir, "model_final.pt")
            if not os.path.exists(model_path):
                return None, None, None, f"Model not found at {model_dir}"

        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        # Create dataset for generation
        # Now create dataset for generation using the gender preference
        gen_dataset, _ = create_datasets(data_files, Config(data=DataConfig(input_files=data_files)).data, use_lowercase=True)

        # Full training-name set (not just the train split) for the
        # "only new names" filter and the existing-name badge.
        existing_names = set()
        for data_file in data_files:
            with open(data_file, encoding="utf-8") as f:
                existing_names.update(
                    line.strip().lower() for line in f if line.strip()
                )

        return model, gen_dataset, {
            'vocab_size': vocab_size,
            'block_size': block_size,
            'model_path': model_path,
            'device': device,
            'parameters': sum(p.numel() for p in model.parameters()),
            'existing_names': frozenset(existing_names)
        }, None

    except Exception as e:
        return None, None, None, str(e)

def generate_names(model, dataset, config, num_names, temperature, top_k, max_length, start_with="", only_new=True, existing_names=()):
    """Generate a hygienic batch of names.

    The whole prefix conditions the model (see src/name_generation.py);
    duplicates, names under 3 characters, and -- when ``only_new`` --
    exact training-name matches are filtered out with bounded retries.
    May return fewer than ``num_names`` names for restrictive settings;
    raises ValueError for an unusable prefix instead of returning the
    error text as if it were a name.
    """
    return generate_filtered_names(
        model,
        dataset,
        num_names,
        temperature=temperature,
        top_k=top_k,
        max_length=max_length,
        start_with=start_with,
        existing_names=existing_names,
        only_new=only_new,
    )

def format_roman_name(name: str) -> str:
    """Format the Romanized name for display (title case each word)."""
    if not name:
        return ""
    return " ".join(part.capitalize() for part in name.split())


def transliterate_to_nepali(name: str) -> str:
    """Convert a Romanized Nepali name to Unicode Nepali using the translator package."""
    if not name:
        return ""
    try:
        converter = get_nepali_converter()
        if converter is None:
            return ""
        name_lc = name.lower().strip()
        if not name_lc:
            return ""
        vowels = "eiou"
        last_char = name_lc[-1]
        base = name_lc
        if last_char.isalpha() and last_char not in vowels:
            base = name_lc + "a"
        return converter.convert(base)
    except Exception:
        return ""


def load_help_md():
    """Load the NAME_GENERATION_README.md file and return its markdown text."""
    try:
        help_path = Path(__file__).parent / "NAME_GENERATION_README.md"
        text = help_path.read_text(encoding="utf-8")
        # strip surrounding triple-backtick fences if present
        if text.startswith("```"):
            parts = text.splitlines()
            # remove first fence line
            if parts and parts[0].startswith("```"):
                parts = parts[1:]
            # remove last fence line if present
            if parts and parts[-1].startswith("```"):
                parts = parts[:-1]
            text = "\n".join(parts)
        return text
    except Exception as e:
        return f"Error loading help file: {e}"

SETTING_DEFAULTS = {
    "gender_preference": "both",
    "num_names": 9,
    "temperature": 1.0,
    "top_k": 10,
    "max_length": 12,
    "start_with": "",
    "only_new": True,
    "live_update": False,
}


def _queue_generation(settings):
    """Button callback: ask the next script run to generate a batch.

    Queuing via a callback (instead of acting on the button's return
    value) means generation happens before the action buttons render,
    so their labels always match the batch actually on screen.
    """
    st.session_state.pending_generation = dict(settings)


def _revert_settings(batch_settings):
    """Button callback: restore the sidebar widgets to the batch's
    settings. Callbacks run before widgets are instantiated, which is
    when Streamlit allows writing widget session state."""
    st.session_state.gender_preference = batch_settings["gender"]
    st.session_state.num_names = batch_settings["num_names"]
    st.session_state.temperature = batch_settings["temperature"]
    st.session_state.top_k = batch_settings["top_k"]
    st.session_state.max_length = batch_settings["max_length"]
    prefix = batch_settings.get("start_with") or ""
    st.session_state.start_with = prefix.capitalize()
    st.session_state.only_new = batch_settings.get("only_new", True)


def perform_generation(settings):
    """Generate a batch for ``settings`` and store it in session state.

    The batch being replaced is kept as ``previous_batch`` so applying
    new settings (or generating more) never destroys names the visitor
    was just looking at. Returns True on success.
    """
    with st.spinner("Crafting beautiful names..."):
        model, dataset, model_info, error = load_model_and_data(
            settings["gender"]
        )
        if error:
            st.error(f"❌ Error loading model: {error}")
            st.info("💡 Please make sure you have trained models in the models/ directory")
            return False

        config = Config(
            sampling=SamplingConfig(
                temperature=settings["temperature"],
                top_k=settings["top_k"],
                max_new_tokens=settings["max_length"],
                num_samples=settings["num_names"],
            )
        )
        existing_names = (model_info or {}).get("existing_names", frozenset())
        try:
            names = generate_names(
                model, dataset, config, settings["num_names"],
                settings["temperature"], settings["top_k"],
                settings["max_length"], settings["start_with"],
                only_new=settings["only_new"],
                existing_names=existing_names,
            )
        except ValueError as exc:
            st.error(f"❌ {exc}")
            return False

    formatted_entries = []
    for raw_name in names:
        clean_name = raw_name.strip()
        formatted_entries.append({
            "roman": format_roman_name(clean_name),
            "nepali": transliterate_to_nepali(clean_name),
            "raw": clean_name,
            "existing": clean_name.lower() in existing_names,
        })

    if st.session_state.get("generated_entries"):
        st.session_state.previous_batch = {
            "entries": [dict(e) for e in st.session_state.generated_entries],
            "settings": dict(st.session_state.last_generated_settings),
        }

    st.session_state.generated_entries = formatted_entries
    st.session_state.generated_names = [
        entry["roman"] for entry in formatted_entries
    ]
    st.session_state.generation_settings = {
        **settings,
        "model_info": model_info,
    }
    # Bounded retries can return a short batch for restrictive
    # settings; tell the user instead of silently showing fewer.
    st.session_state.generation_notice = (
        f"Generated {len(formatted_entries)} of {settings['num_names']} names. "
        "Try a higher Creativity, a shorter starting prefix, or "
        "turn off 'Only new names' for more results."
        if len(formatted_entries) < settings["num_names"] else None
    )
    st.session_state.new_names_generated = True
    st.session_state.last_generated_settings = dict(settings)
    st.session_state.settings_changed = False
    st.session_state.pop("live_failed_settings", None)
    return True


def render_name_cards(entries, gender, animation_class="name-static"):
    """Render a batch of name entries as gradient cards, 3 per row."""
    cols_per_row = 3
    for i in range(0, len(entries), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, col in enumerate(cols):
            if i + j < len(entries):
                entry = entries[i + j]
                card_text = entry["roman"]
                if entry["nepali"]:
                    card_text = f"{entry['roman']} | {entry['nepali']}"
                gender_class = (
                    "male-card" if gender == "male"
                    else "female-card" if gender == "female"
                    else "name-card"
                )
                badge = (
                    '<span class="existing-badge">Existing name</span>'
                    if entry.get("existing") else ""
                )
                col.markdown(
                    f'<div class="name-card {gender_class} {animation_class}">'
                    f'<span>{card_text}</span>{badge}</div>',
                    unsafe_allow_html=True,
                )


def main():
    # Widget defaults live in session state so Revert can restore the
    # sidebar to a batch's settings by writing the same keys.
    for key, value in SETTING_DEFAULTS.items():
        st.session_state.setdefault(key, value)

    # Use a centered column so header and button share the exact same alignment grid
    left, center, right = st.columns([1, 5, 1])
    with center:
        st.markdown('<div class="hero hero-top">', unsafe_allow_html=True)
        st.markdown('<h1 class="main-header">Nepali Name Generator</h1>', unsafe_allow_html=True)
        st.markdown('<p class="subtitle">Transformer-based Neural Networks for Nepali Name Generation.</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Sidebar for configuration
    with st.sidebar:
        st.markdown("## ⚙️ Generation Settings")
        
        # Gender preference
        gender_preference = st.selectbox(
            "👥 Gender Preference",
            ["both", "male", "female"],
            key="gender_preference",
            help="Choose the type of names to generate"
        )
        
        # Number of names
        num_names = st.slider(
            "🔢 Number of Names",
            min_value=1,
            max_value=50,
            key="num_names",
            help="How many names to generate"
        )
        
        # Temperature (creativity)
        temperature = st.slider(
            "🎨 Creativity Level",
            min_value=0.1,
            max_value=2.0,
            step=0.1,
            key="temperature",
            help="Lower values = more consistent, Higher values = more creative"
        )
        
        # Top-k sampling
        top_k = st.slider(
            "🎯 Focus Level",
            min_value=1,
            max_value=50,
            key="top_k",
            help="Lower values = more focused, Higher values = more diverse"
        )
        
        # Max length
        max_length = st.slider(
            "📏 Maximum Name Length",
            min_value=3,
            max_value=20,
            key="max_length",
            help="Maximum number of characters in generated names"
        )
        
        # Start with specific letters
        start_with = st.text_input(
            "🔤 Start Names With",
            key="start_with",
            placeholder="e.g., 'A' or 'Ra'",
            help="Generate names starting with specific letters (optional)"
        )

        # Filter out names that already exist in the training data.
        # Default on: the point of the generator is new names.
        only_new = st.toggle(
            "✨ Only new names",
            key="only_new",
            help="Hide names that already exist in the training data. "
                 "Turn off to allow them (they get an 'Existing name' badge)."
        )

        st.markdown("---")
        
        # Model information
        with st.expander("ℹ️ Model Information"):
            st.markdown("""
            This generator uses transformer-based neural networks trained on:
            - **6,212** male Nepali names (cleaned)
            - **2,575** female Nepali names (cleaned)
            - **Only a-z characters** for optimal training
            - Advanced attention mechanisms
            - Character-level language modeling
            
            **Data Cleaning:** All names have been preprocessed to use only lowercase 
            a-z characters, removing special characters, numbers, and mixed case for 
            consistent and stable training.
            """)

        # Help & Documentation - open full help in main area when clicked
        if st.button("📚 Open Help & Documentation"):
            st.session_state.show_help = True


    current_settings = {
        'gender': gender_preference,
        'num_names': num_names,
        'temperature': temperature,
        'top_k': top_k,
        'max_length': max_length,
        'start_with': normalize_prefix(start_with),
        'only_new': only_new
    }

    def batch_state():
        """(has_batch, batch_settings, settings_pending) for right now."""
        batch_settings = st.session_state.get('last_generated_settings')
        has_batch = bool(st.session_state.get('generated_entries'))
        pending = bool(
            has_batch and batch_settings is not None
            and current_settings != batch_settings
        )
        return has_batch, batch_settings, pending

    has_batch, batch_settings, settings_pending = batch_state()

    # Action area in the same centered column as the header; CSS
    # flex-centres it (a 3-column row left it off-centre on phones).
    # The Live update toggle lives here, not in the sidebar, so phone
    # visitors can reach it without opening the collapsed settings.
    with center:
        live_update = st.toggle(
            "⚡ Live update",
            key="live_update",
            help="Regenerate automatically whenever a setting changes. "
                 "Off by default: changes wait until you apply them."
        )

        # Decide whether this run generates a batch: a queued button
        # action, or -- with Live update on -- a settings change (or
        # turning Live on while changes are pending). Generating here,
        # before the buttons render, keeps labels matched to the batch
        # on screen. A failed live generation is remembered so an
        # unrelated rerun does not retry it in a loop.
        generation_request = st.session_state.pop('pending_generation', None)
        live_triggered = False
        if generation_request is None and live_update and settings_pending:
            if current_settings != st.session_state.get('live_failed_settings'):
                generation_request = dict(current_settings)
                live_triggered = True
        if generation_request is not None:
            if not perform_generation(generation_request) and live_triggered:
                st.session_state.live_failed_settings = dict(current_settings)
            has_batch, batch_settings, settings_pending = batch_state()

        st.session_state.settings_changed = settings_pending

        if settings_pending:
            changes = describe_settings_changes(
                batch_settings, current_settings
            )
            st.info(
                "Settings changed: " + " · ".join(changes)
                + ". The names below still use the previous settings "
                "until you apply the new ones."
            )

        if not has_batch:
            st.button(
                "✨ Generate Names",
                key="generate",
                type="primary",
                help="Click to generate beautiful Nepali names with AI!",
                on_click=_queue_generation,
                args=(current_settings,),
            )
        elif settings_pending:
            st.button(
                "🔄 Apply new settings",
                key="apply_settings",
                type="primary",
                help="Generate a new batch with the changed settings",
                on_click=_queue_generation,
                args=(current_settings,),
            )
            more_col, revert_col = st.columns(2)
            with more_col:
                st.button(
                    "Generate more",
                    key="generate_more_old",
                    help="Fresh names with the previous settings, "
                         "ignoring the changes for now",
                    on_click=_queue_generation,
                    args=(batch_settings,),
                )
            with revert_col:
                st.button(
                    "↩ Revert",
                    key="revert_settings",
                    help="Put the settings back to the ones that "
                         "produced the names below",
                    on_click=_revert_settings,
                    args=(batch_settings,),
                )
        else:
            st.button(
                "✨ Generate more",
                key="generate_more",
                type="primary",
                help="Fresh names with the same settings",
                on_click=_queue_generation,
                args=(batch_settings,),
            )


    # Main content area
    content_col = st.container()
    with content_col:
        # If user clicked the Help button, render the full README here with a close control
        if st.session_state.get('show_help', False):
            st.markdown("# 📚 Help & Documentation")
            # Render a Close control and ensure a single click fully closes help by
            # clearing the session flag and triggering an immediate rerun.
            if st.button("Close Help"):
                st.session_state.show_help = False
                # Force a rerun so the help section is removed in the same interaction
                st.rerun()

            # Load and display the help markdown. Keep the return so the rest of
            # the UI does not render while help is visible.
            help_md = load_help_md()
            st.markdown(help_md, unsafe_allow_html=False)
            # stop further UI rendering while help is visible
            return

        # Display generated names, summaries, or onboarding cues
        generated_entries = st.session_state.get('generated_entries')
        if not generated_entries and hasattr(st.session_state, 'generated_names'):
            fallback_names = st.session_state.generated_names
            generated_entries = []
            for fallback_name in fallback_names:
                clean_fallback = fallback_name.strip()
                generated_entries.append({
                    "roman": format_roman_name(clean_fallback),
                    "nepali": transliterate_to_nepali(clean_fallback),
                    "raw": clean_fallback,
                    "existing": False
                })
            st.session_state.generated_entries = generated_entries

        if generated_entries:
            settings = st.session_state.generation_settings

            # Determine animation class for cards
            is_new_generation = getattr(st.session_state, 'new_names_generated', False)
            animation_class = "name-reveal" if is_new_generation else "name-static"
            start_letters = settings['start_with'].strip()

            st.markdown('<h2 class="generated-heading">🎯 Generated Names</h2>', unsafe_allow_html=True)
            # Caption naming the settings this batch actually used, so
            # stale results are never mistaken for the pending ones.
            st.markdown(
                '<p class="batch-caption">Showing: '
                + format_settings_summary(
                    st.session_state.last_generated_settings
                )
                + '</p>',
                unsafe_allow_html=True,
            )
            if st.session_state.get('generation_notice'):
                st.info(st.session_state.generation_notice)
            st.markdown('<div class="names-container">', unsafe_allow_html=True)
            render_name_cards(
                generated_entries, settings['gender'], animation_class
            )
            st.markdown('</div>', unsafe_allow_html=True)

            download_lines = [
                f"{entry['roman']} | {entry['nepali']}" if entry['nepali'] else entry['roman']
                for entry in generated_entries
            ]
            names_text = "\n".join(download_lines)
            st.download_button(
                label="📥 Download Names as Text File",
                data=names_text,
                file_name=f"nepali_names_{settings['gender']}_{len(generated_entries)}.txt",
                mime="text/plain"
            )

            previous_batch = st.session_state.get('previous_batch')
            if previous_batch:
                prev_settings = previous_batch["settings"]
                with st.expander(
                    "Previous batch — "
                    + format_settings_summary(prev_settings),
                    expanded=False,
                ):
                    render_name_cards(
                        previous_batch["entries"], prev_settings['gender']
                    )
                    prev_lines = [
                        f"{e['roman']} | {e['nepali']}" if e['nepali']
                        else e['roman']
                        for e in previous_batch["entries"]
                    ]
                    st.download_button(
                        label="📥 Download Previous Batch",
                        data="\n".join(prev_lines),
                        file_name=(
                            f"nepali_names_previous_"
                            f"{prev_settings['gender']}_"
                            f"{len(previous_batch['entries'])}.txt"
                        ),
                        mime="text/plain",
                        key="download_previous",
                    )

            gender_label = {
                "both": "Blended",
                "male": "Masculine",
                "female": "Feminine"
            }.get(settings['gender'], settings['gender'].title())

            start_value = start_letters.upper() if start_letters else "Any"

            model_info = settings.get('model_info') or {}
            parameter_count = model_info.get('parameters')
            block_size = model_info.get('block_size')
            vocab_size = model_info.get('vocab_size')
            device = model_info.get('device', 'cpu')

            summary_items = [
                {"header": "Gender focus", "value": gender_label, "caption": "Model selection"},
                {"header": "Creativity", "value": f"{settings['temperature']:.1f}", "caption": "Temperature"},
                {"header": "Focus", "value": settings['top_k'], "caption": "Top-k sampling"},
                {"header": "Max length", "value": settings['max_length'], "caption": "Characters"},
                {"header": "Starting letters", "value": start_value, "caption": "Prefix constraint"},
                {"header": "Only new names", "value": "On" if settings.get('only_new', True) else "Off", "caption": "Existing-name filter"},
            ]

            if vocab_size:
                summary_items.append({"header": "Vocabulary", "value": f"{vocab_size:,}", "caption": "Characters modeled"})
            if block_size:
                summary_items.append({"header": "Context window", "value": f"{block_size:,}", "caption": "Model look-back"})
            if parameter_count:
                summary_items.append({"header": "Parameters", "value": f"{parameter_count:,}", "caption": "Trainable weights"})
            if device:
                summary_items.append({"header": "Device", "value": device.upper(), "caption": "Inference"})

            summary_cards_html = "".join(
                (
                    '<div class="summary-card">'
                    f'<div class="summary-header">{item["header"]}</div>'
                    f'<div class="summary-value">{item["value"]}</div>'
                    f'<div class="summary-caption">{item["caption"]}</div>'
                    '</div>'
                )
                for item in summary_items
            )

            with st.expander("Generation summary", expanded=False):
                st.markdown('<div class="summary-grid">' + summary_cards_html + '</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <p style="font-size:0.95rem; line-height:1.5; margin-top:0.5rem;">
                        These settings shape the character-level Transformer to balance tradition and novelty. 
                        Try lowering <strong>Creativity</strong> for classic spellings, or increasing <strong>Focus</strong> for broader exploration.
                    </p>
                    """,
                    unsafe_allow_html=True
                )

            tips = [
                {
                    "title": "Blend heritage with freshness",
                    "body": "Keep creativity around 0.8–1.1 for modern-yet-recognizable name suggestions."
                },
                {
                    "title": "Guide pronunciations",
                    "body": "Use starting letters like <strong>Pr</strong>, <strong>Ksh</strong>, or <strong>Mi</strong> to favor certain phonetics."
                },
                {
                    "title": "Export & shortlist",
                    "body": "Download generated names, group them by vibe, and share with friends or family for quick feedback."
                }
            ]

            if settings['temperature'] > 1.3:
                tips.insert(0, {
                    "title": "Too wild? Dial it back",
                    "body": "Lower the creativity slider towards 0.9 to reduce unexpected syllable combinations."
                })
            elif settings['temperature'] < 0.7:
                tips.insert(0, {
                    "title": "Add variety",
                    "body": "Increase creativity above 1.0 to unlock more adventurous name blends."
                })

            if settings['top_k'] < 6:
                tips.append({
                    "title": "Widen the search",
                    "body": "Raise the focus slider to sample from a broader set of likely next characters."
                })

            if start_letters:
                tips.append({
                    "title": "Try multiple prefixes",
                    "body": "Rotate through different starting letters to discover families of related names."
                })

            tips_html = "".join(
                (
                    '<div class="tip-card">'
                    f'<h4>{tip["title"]}</h4>'
                    f'<p>{tip["body"]}</p>'
                    '</div>'
                )
                for tip in tips
            )

            with st.expander("Tips & inspiration", expanded=False):
                st.markdown('<div class="tips-grid">' + tips_html + '</div>', unsafe_allow_html=True)

            if is_new_generation:
                st.session_state.new_names_generated = False

        else:
            st.markdown(
                """
                <div class="empty-state">
                    <h3>Ready to craft distinctive Nepali names?</h3>
                    <p>Pick a gender focus, tweak creativity and focus, then click <strong>Generate Names</strong> to begin.</p>
                    <ul style="margin-top:1rem; text-align:left; line-height:1.6;">
                        <li>Switch between masculine, feminine, or blended models instantly.</li>
                        <li>Tune creativity and focus to balance tradition with fresh spellings.</li>
                        <li>Download your shortlist and share it with family or friends.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True
            )
    #     <p>🏔️ <strong>Nepali Name Generator</strong> - Powered by Transformer Neural Networks</p>
    #     <p>Built with ❤️ using Streamlit and PyTorch</p>
    # </div>
    # """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
