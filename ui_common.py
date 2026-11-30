# ui_common.py
"""Shared UI helpers: executive theme, KPI cards, scenario execution, cached analytics, and AI panel."""
import base64
from datetime import date
import os
import time
from types import SimpleNamespace

import numpy as np
from typing import Optional, Tuple
import pandas as pd
import streamlit as st
from sqlalchemy import text

from config import *
from calculations import apply_prepared
from scenarios import ask_ollama, build_scenario_parameters, scenario_params_from_row
try:
    from database import invalidate_alm_db_cache, update_run_ai_explanation
except ImportError:
    from database import update_run_ai_explanation
    def invalidate_alm_db_cache() -> None:
        pass

_EFFECTIVE_CACHE_TTL = max(int(globals().get("DATA_CACHE_TTL_SECONDS", 1800) or 1800), 1800)
from analytics import (
    build_alm_risk_summary,
    build_data_quality_checks,
    calculation_validation_table,
    comparison_table,
    driver_attribution,
    fmt_amount,
    overall_risk_rating,
    shock_sensitivity,
)

format_large_number = fmt_amount

CUSTOM_CSS = r"""
<style>
.block-container { padding-top: 1.25rem !important; padding-bottom: 2.8rem !important; padding-left: 1.5rem !important; padding-right: 1.5rem !important; max-width: 85% !important; }

/* Soft Alabaster Institutional Canvas */
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main,
section.main {
    background: linear-gradient(180deg, #F3F7F4 0%, #F7FAF8 45%, #F4F7F5 100%) !important;
}
header[data-testid="stHeader"],
[data-testid="stHeader"],
[data-testid="stAppHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    display: none !important;
    height: 0 !important;
    pointer-events: none !important;
}

/* Hide default Streamlit Sidebar & toggle so Command Deck owns 100% viewport width */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
    width: 0 !important;
}

.section-header { font-size: 1.25rem; font-weight: 700; margin: 1rem 0 .5rem 0; color: var(--text-color); border-bottom: 2px solid #EAF5EF; padding-bottom: .4rem; }
[data-testid="stMetric"] { background-color: var(--secondary-background-color); border: 1px solid var(--border-color); border-radius: 14px; padding: 14px; }
/* ============================================================================
   Global Form Controls: Crisp Borders, Pure White Surface & NBE Focus Rings
   (Applies to all TextInputs, Passwords, NumberInputs, TextAreas, Dates & Selects)
   ============================================================================ */
[data-testid="stWidgetLabel"] p {
    color: #173B2A !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
}
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"],
[data-testid="stDateInput"] [data-baseweb="input"],
[data-testid="stTimeInput"] [data-baseweb="input"],
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1.5px solid #B5CCC0 !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 3px rgba(0, 66, 37, 0.05) !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease !important;
}
[data-testid="stTextInput"] [data-baseweb="input"]:hover,
[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:hover,
[data-testid="stDateInput"] [data-baseweb="input"]:hover,
[data-testid="stTimeInput"] [data-baseweb="input"]:hover,
[data-testid="stTextArea"] [data-baseweb="textarea"]:hover,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div:hover {
    border-color: #007A3D !important;
}
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stDateInput"] [data-baseweb="input"]:focus-within,
[data-testid="stTimeInput"] [data-baseweb="input"]:focus-within,
[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div:focus-within {
    border-color: #007A3D !important;
    box-shadow: 0 0 0 3px rgba(0, 122, 61, 0.16) !important;
    background-color: #FFFFFF !important;
}
/* Prevent inner double borders inside composite BaseWeb wrappers */
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="base-input"],
[data-testid="stTextInput"] [data-baseweb="base-input"],
[data-testid="stDateInput"] [data-baseweb="base-input"],
[data-testid="stTimeInput"] [data-baseweb="base-input"],
[data-testid="stTextArea"] [data-baseweb="base-input"] {
    background-color: #FFFFFF !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input,
[data-testid="stTextArea"] textarea {
    background-color: #FFFFFF !important;
    color: #0F261C !important;
}
[data-testid="stNumberInput"] button[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInput"] button[data-testid="stNumberInputStepUp"] {
    background-color: #F4F8F6 !important;
    color: #005B2D !important;
    border-left: 1px solid #DDE8E1 !important;
    min-height: 36px !important;
    border-radius: 0 !important;
    transform: none !important;
    box-shadow: none !important;
}
[data-testid="stNumberInput"] button[data-testid="stNumberInputStepDown"]:hover,
[data-testid="stNumberInput"] button[data-testid="stNumberInputStepUp"]:hover {
    background-color: #E2F1E8 !important;
    color: #004723 !important;
}
.stButton > button {
    border-radius: 11px !important;
    min-height: 42px;
    font-weight: 600;
    transition: transform .22s cubic-bezier(.22,1,.36,1), box-shadow .22s ease, background-color .2s ease, border-color .2s ease, color .2s ease !important;
}
.stButton > button:hover {
    border-color: #007A3D !important;
    color: #005B2D !important;
    transform: translateY(-1.5px);
    box-shadow: 0 6px 16px rgba(0, 91, 45, 0.10) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #005B2D 0%, #007A3D 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 4px 12px rgba(0, 91, 45, 0.18) !important;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #004723 0%, #006633 100%) !important;
    color: #FFFFFF !important;
    transform: translateY(-1.5px);
    box-shadow: 0 8px 20px rgba(0, 91, 45, 0.26) !important;
}
[data-testid="stSidebar"] { border-right: 1px solid var(--border-color); }

/* ============================================================================
   1. Unified Interlocking White-to-Emerald S-Curve Executive Shell
      - Single outer card (#FFFFFF) so the white header extends seamlessly down
        into the left notch and meets the curved emerald terrace with ZERO gap.
   ============================================================================ */
.st-key-nbe_sculpted_shell {
    margin: 0 0 18px 0 !important;
    background: #FFFFFF !important;
    border: 1px solid #D5E4DC !important;
    border-radius: 20px !important;
    box-shadow: 0 12px 30px rgba(2, 43, 26, 0.11), 0 3px 8px rgba(2, 43, 26, 0.04) !important;
    overflow: hidden !important;
}
.st-key-nbe_sculpted_shell,
.st-key-nbe_sculpted_shell > div,
.st-key-nbe_sculpted_shell > [data-testid="stVerticalBlock"],
.st-key-nbe_sculpted_shell > div > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
    row-gap: 0 !important;
}
.st-key-nbe_sculpted_shell [data-testid="stColumn"] {
    overflow: visible !important;
}
.st-key-nbe_sculpted_shell > div > [data-testid="stElementContainer"] {
    margin: 0 !important;
    padding: 0 !important;
}

/* Left Extended White Zone (Pixel-Aligned Single-Row Brand + Status + Docs + Circular Sync Icon) */
.st-key-nbe_white_zone {
    padding: 10px 20px 24px 22px !important;
    background: #FFFFFF !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: flex-start !important;
    flex: 1 1 auto !important;
}
.st-key-nbe_white_zone [data-testid="stVerticalBlock"] {
    gap: 0 !important;
    row-gap: 0 !important;
}
.st-key-nbe_white_zone [data-testid="stHorizontalBlock"] {
    align-items: center !important;
    gap: 0.45rem !important;
}
.st-key-nbe_white_zone [data-testid="stColumn"] {
    display: flex !important;
    align-items: center !important;
}
.st-key-nbe_white_zone [data-testid="stElementContainer"],
.st-key-nbe_white_zone .stMarkdown,
.st-key-nbe_white_zone .stButton {
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
}
.nbe-brand-zone {
    display: flex;
    align-items: center;
    gap: 13px;
    min-width: 0;
    margin: 0 !important;
    padding: 0 !important;
}
.app-logo {
    height: 38px;
    width: auto;
    object-fit: contain;
    display: block;
    flex-shrink: 0;
}
.nbe-brand-sep {
    width: 1.5px;
    height: 32px;
    background: linear-gradient(180deg, rgba(0,122,61,0.08), rgba(0,122,61,0.38), rgba(0,122,61,0.08));
    border-radius: 99px;
    flex-shrink: 0;
}
.app-title-container {
    display: flex;
    flex-direction: column;
    text-align: left;
    min-width: 0;
}
.nbe-title-row {
    display: flex;
    align-items: center;
    gap: 9px;
    flex-wrap: wrap;
}
.app-title {
    color: #0D261B;
    font-size: 1.16rem;
    font-weight: 850;
    letter-spacing: 0.25px;
    line-height: 1.2;
}
.nbe-edition-tag {
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 999px;
    background: #FFF6E6;
    color: #B45309;
    border: 1px solid #FCD8A1;
    font-size: 0.64rem;
    font-weight: 800;
    letter-spacing: 0.75px;
    text-transform: uppercase;
}
.app-subtitle {
    color: #566D61;
    font-size: 0.77rem;
    font-weight: 500;
    margin-top: 2px;
}

/* Market Ticker + Status + Docs Row inside the Extended White Zone */
.nbe-topbar-right {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 8px;
    flex-wrap: nowrap;
    padding: 0;
    margin: 0;
    width: 100%;
}
.nbe-market-strip {
    display: inline-flex;
    align-items: center;
    background: linear-gradient(180deg, #F6FAF8 0%, #EEF5F1 100%);
    border: 1px solid #D7E6DE;
    border-radius: 11px;
    padding: 3px 4px;
    gap: 1px;
    box-shadow: inset 0 1px 2px rgba(0, 66, 37, 0.05);
}
.nbe-market-cell {
    display: flex;
    flex-direction: column;
    padding: 2px 9px;
    border-right: 1px solid #D6E5DD;
}
.nbe-market-cell:last-child {
    border-right: none;
}
.nbe-market-lbl {
    font-size: 0.57rem;
    font-weight: 750;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    color: #60756A;
    line-height: 1.1;
}
.nbe-market-val-row {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    margin-top: 1px;
    white-space: nowrap;
}
.nbe-mkt-before {
    font-size: 0.73rem;
    font-weight: 600;
    font-family: 'Consolas', 'Courier New', monospace;
    color: #64748B;
}
.nbe-mkt-arrow {
    font-size: 0.70rem;
    color: #94A3B8;
    font-weight: 700;
}
.nbe-market-val {
    font-size: 0.80rem;
    font-weight: 850;
    font-family: 'Consolas', 'Courier New', monospace;
    color: #0D3D26;
    white-space: nowrap;
}
.nbe-mkt-pct {
    display: inline-flex;
    align-items: center;
    padding: 1px 5px;
    border-radius: 999px;
    font-size: 0.63rem;
    font-weight: 800;
    font-family: 'Consolas', 'Courier New', monospace;
}
.nbe-mkt-pct.up { background: #DCFCE7; color: #15803D; }
.nbe-mkt-pct.down { background: #FEE2E2; color: #B91C1C; }
.nbe-mkt-pct.flat { background: #E2E8F0; color: #475569; }

.nbe-status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 34px;
    padding: 0 13px;
    border-radius: 999px;
    background: linear-gradient(135deg, #005B2D 0%, #059669 100%);
    color: #FFFFFF;
    font-size: 0.74rem;
    font-weight: 750;
    box-shadow: 0 4px 12px rgba(5, 150, 105, 0.26);
    white-space: nowrap;
}
.nbe-status-badge.offline {
    background: linear-gradient(135deg, #991B1B 0%, #DC2626 100%);
    box-shadow: 0 4px 12px rgba(220, 38, 38, 0.24);
}
.status-dot {
    display: inline-block;
    width: 6.5px;
    height: 6.5px;
    border-radius: 50%;
    background: #A7F3D0;
    box-shadow: 0 0 0 3px rgba(167, 243, 208, 0.34), 0 0 8px #6EE7B7;
}
.nbe-status-badge.offline .status-dot {
    background: #FECACA;
    box-shadow: none;
}
.nbe-docs-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    height: 34px;
    padding: 0 13px;
    border-radius: 999px;
    background: #FFFFFF;
    color: #005B2D !important;
    border: 1.5px solid #CFE2D7;
    font-size: 0.74rem;
    font-weight: 750;
    text-decoration: none !important;
    white-space: nowrap;
    box-shadow: 0 2px 5px rgba(0, 66, 37, 0.05);
    transition: all 0.2s cubic-bezier(.22,1,.36,1);
}
.nbe-docs-pill:hover {
    background: #005B2D;
    border-color: #005B2D;
    color: #FFFFFF !important;
    transform: translateY(-1.5px);
}

/* Sleek Circular DB Sync Icon Button (Exact 34x34 height match with Docs ↗ & MySQL Connected) */
.st-key-unified_sync_db_btn button,
.st-key-nbe_top_sync_btn button {
    min-height: 34px !important;
    height: 34px !important;
    width: 34px !important;
    min-width: 34px !important;
    max-width: 34px !important;
    padding: 0 !important;
    border-radius: 50% !important;
    background: #F4F8F6 !important;
    color: #005B2D !important;
    border: 1.5px solid #CFE2D7 !important;
    font-size: 1.05rem !important;
    font-weight: 800 !important;
    line-height: 1 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 2px 5px rgba(0, 66, 37, 0.06) !important;
    transition: all 0.24s cubic-bezier(.22,1,.36,1) !important;
}
.st-key-unified_sync_db_btn button p,
.st-key-unified_sync_db_btn button span,
.st-key-nbe_top_sync_btn button p,
.st-key-nbe_top_sync_btn button span {
    color: #005B2D !important;
    font-size: 1.05rem !important;
    font-weight: 800 !important;
    line-height: 1 !important;
    margin: 0 !important;
}
.st-key-unified_sync_db_btn button:hover,
.st-key-nbe_top_sync_btn button:hover {
    background: #FFF9F0 !important;
    border-color: #F7941D !important;
    color: #B45309 !important;
    transform: rotate(90deg) scale(1.06);
    box-shadow: 0 5px 12px rgba(247, 148, 29, 0.22) !important;
}
.st-key-unified_sync_db_btn button:hover p,
.st-key-unified_sync_db_btn button:hover span,
.st-key-nbe_top_sync_btn button:hover p,
.st-key-nbe_top_sync_btn button:hover span {
    color: #B45309 !important;
}

/* ============================================================================
   2. Raised Curved Emerald Terrace (Interlocks Directly with White Left Zone)
   ============================================================================ */
/* Force the top interlocking row to stretch both columns to identical full height (eliminates top white gap) */
.st-key-nbe_sculpted_shell > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"],
.st-key-nbe_sculpted_shell > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
}
.st-key-nbe_sculpted_shell > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
.st-key-nbe_sculpted_shell > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
.st-key-nbe_sculpted_shell > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div,
.st-key-nbe_sculpted_shell > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div {
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
}
.st-key-nbe_curve_terrace {
    position: relative !important;
    z-index: 3 !important;
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    background: linear-gradient(90deg, #065B33 0%, #097240 100%) !important;
    border-top-left-radius: 32px !important;
    border-top-right-radius: 0px !important;
    padding: 16px 18px 14px 22px !important;
    margin-bottom: -1px !important;
    overflow: visible !important;
}
/* Smooth Concave S-Curve Fillet Joining the Green Terrace to the White Zone & Lower Deck */
.st-key-nbe_curve_terrace::before {
    content: "";
    position: absolute;
    left: -38px;
    bottom: 0;
    width: 38px;
    height: 38px;
    background: radial-gradient(circle at 0 0, transparent 38px, #065B33 38.5px);
    pointer-events: none;
}
.st-key-nbe_curve_terrace [data-testid="stHorizontalBlock"] {
    align-items: center !important;
    gap: 0.25rem !important;
}

/* Clickable Glowing Circular Page Buttons inside the Curved Terrace */
.st-key-nbe_curve_terrace .stButton > button {
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 7px !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 14px !important;
    min-height: 66px !important;
    height: auto !important;
    padding: 6px 6px !important;
    white-space: nowrap !important;
    transition: transform 0.2s ease, background-color 0.2s ease !important;
}
.st-key-nbe_curve_terrace .stButton > button:hover {
    background: rgba(255, 255, 255, 0.07) !important;
    border: none !important;
    box-shadow: none !important;
    transform: translateY(-2px);
}
.st-key-nbe_curve_terrace .stButton > button::before {
    content: "";
    display: block;
    width: 34px;
    height: 34px;
    border-radius: 50%;
    border: 2px solid rgba(255, 255, 255, 0.42);
    background: rgba(255, 255, 255, 0.08);
    box-sizing: border-box;
    transition: all 0.22s cubic-bezier(.22,1,.36,1);
}
.st-key-nbe_curve_terrace .stButton > button[kind="secondary"]:hover::before {
    border-color: #A7F3D0;
    background: rgba(167, 243, 208, 0.22);
    box-shadow: 0 0 14px rgba(167, 243, 208, 0.40);
    transform: scale(1.06);
}
.st-key-nbe_curve_terrace .stButton > button[kind="secondary"] p,
.st-key-nbe_curve_terrace .stButton > button[kind="secondary"] span {
    color: rgba(226, 245, 235, 0.82) !important;
    font-size: 0.77rem !important;
    font-weight: 600 !important;
    margin: 0 !important;
}
.st-key-nbe_curve_terrace .stButton > button[kind="secondary"]:hover p,
.st-key-nbe_curve_terrace .stButton > button[kind="secondary"]:hover span {
    color: #FFFFFF !important;
}
.st-key-nbe_curve_terrace .stButton > button[kind="primary"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.st-key-nbe_curve_terrace .stButton > button[kind="primary"]:hover {
    background: rgba(255, 255, 255, 0.05) !important;
    transform: translateY(-1px);
}
.st-key-nbe_curve_terrace .stButton > button[kind="primary"]::before {
    border: 2px solid #FDE68A;
    background: radial-gradient(circle, #F7941D 0%, #F7941D 34%, rgba(247, 148, 29, 0.30) 40%, rgba(247, 148, 29, 0.14) 100%);
    box-shadow: 0 0 0 4px rgba(247, 148, 29, 0.22), 0 0 18px rgba(251, 191, 36, 0.75);
}
.st-key-nbe_curve_terrace .stButton > button[kind="primary"] p,
.st-key-nbe_curve_terrace .stButton > button[kind="primary"] span {
    color: #FFFFFF !important;
    font-size: 0.79rem !important;
    font-weight: 800 !important;
    margin: 0 !important;
}

/* Main Sculpted Lower Deck (Color-matched at x=60% to #065B33 for an Invisible Seam) */
.nbe-sculpted-deck {
    position: relative;
    z-index: 1;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    min-height: 132px;
    padding: 26px 26px 28px 26px;
    margin: 0;
    border-radius: 0;
    background:
        radial-gradient(circle at 86% 20%, rgba(247, 148, 29, 0.14) 0%, rgba(247, 148, 29, 0) 38%),
        linear-gradient(90deg, #022B1A 0%, #04492A 32%, #065B33 60%, #097240 100%);
    border-left: 4.5px solid #F7941D;
    color: #FFFFFF;
    flex-wrap: wrap;
}
.nbe-deck-left {
    display: flex;
    flex-direction: column;
    gap: 6px;
    flex: 1 1 300px;
    min-width: 0;
}
.nbe-ws-kicker {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.71rem;
    font-weight: 750;
    letter-spacing: 1.0px;
    text-transform: uppercase;
    color: #FCD34D;
}
.nbe-ws-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #F7941D;
    box-shadow: 0 0 8px rgba(247, 148, 29, 0.9);
}
.nbe-deck-title {
    font-size: 1.46rem;
    font-weight: 850;
    color: #FFFFFF;
    line-height: 1.18;
    letter-spacing: 0.15px;
}
.nbe-deck-desc {
    font-size: 0.81rem;
    color: rgba(234, 245, 239, 0.84);
    line-height: 1.38;
    max-width: 390px;
}

/* Center Zone inside Emerald Hero: Frosted-Glass Live FX & Gold Cards (Before -> After) */
.nbe-hero-markets {
    display: flex;
    align-items: stretch;
    justify-content: center;
    gap: 10px;
    flex-wrap: wrap;
    flex: 1 1 360px;
}
.nbe-hero-mkt-card {
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 9px 13px;
    border-radius: 13px;
    background: linear-gradient(150deg, rgba(255, 255, 255, 0.14) 0%, rgba(255, 255, 255, 0.05) 100%);
    border: 1px solid rgba(167, 243, 208, 0.28);
    box-shadow:
        inset 0 1px 1px rgba(255, 255, 255, 0.22),
        0 6px 16px rgba(0, 24, 14, 0.20);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    min-width: 142px;
    transition: transform 0.22s cubic-bezier(.22,1,.36,1), border-color 0.2s ease, background 0.2s ease;
}
.nbe-hero-mkt-card:hover {
    transform: translateY(-2.5px);
    border-color: rgba(253, 211, 77, 0.70);
    background: linear-gradient(150deg, rgba(255, 255, 255, 0.20) 0%, rgba(255, 255, 255, 0.08) 100%);
}
.nbe-hmkt-lbl {
    font-size: 0.60rem;
    font-weight: 800;
    letter-spacing: 0.7px;
    text-transform: uppercase;
    color: rgba(209, 250, 229, 0.85);
    line-height: 1.1;
}
.nbe-hmkt-row {
    display: inline-flex;
    align-items: baseline;
    gap: 5px;
    margin-top: 4px;
    white-space: nowrap;
}
.nbe-hmkt-before {
    font-size: 0.74rem;
    font-weight: 600;
    font-family: 'Consolas', 'Courier New', monospace;
    color: rgba(209, 250, 229, 0.65);
}
.nbe-hmkt-arrow {
    font-size: 0.70rem;
    color: rgba(253, 211, 77, 0.75);
}
.nbe-hmkt-after {
    font-size: 0.94rem;
    font-weight: 850;
    font-family: 'Consolas', 'Courier New', monospace;
    color: #FFFFFF;
}
.nbe-hmkt-pct {
    display: inline-flex;
    align-items: center;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 0.64rem;
    font-weight: 800;
    font-family: 'Consolas', 'Courier New', monospace;
    margin-left: 2px;
}
.nbe-hmkt-pct.up { background: rgba(16, 185, 129, 0.28); color: #A7F3D0; border: 1px solid rgba(110, 231, 183, 0.45); }
.nbe-hmkt-pct.down { background: rgba(239, 68, 68, 0.30); color: #FECACA; border: 1px solid rgba(252, 165, 165, 0.45); }
.nbe-hmkt-pct.flat { background: rgba(255, 255, 255, 0.14); color: #E2E8F0; border: 1px solid rgba(255, 255, 255, 0.22); }

/* Frosted-Glass Decorative Financial Column & Trend Chart Graphic Panel */
.nbe-hero-art-panel {
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 9px 12px 7px 12px;
    border-radius: 15px;
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.14) 0%, rgba(255, 255, 255, 0.04) 100%);
    border: 1.5px solid rgba(167, 243, 208, 0.28);
    box-shadow:
        inset 0 1px 1px rgba(255, 255, 255, 0.26),
        0 8px 20px rgba(0, 24, 14, 0.22);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    transition: transform 0.25s cubic-bezier(.22,1,.36,1), border-color 0.25s ease, box-shadow 0.25s ease;
    flex-shrink: 0;
}
.nbe-hero-art-panel:hover {
    transform: translateY(-2.5px);
    border-color: rgba(251, 191, 36, 0.65);
    box-shadow:
        inset 0 1px 2px rgba(255, 255, 255, 0.36),
        0 12px 26px rgba(0, 24, 14, 0.32);
}
.nbe-hero-art-svg {
    display: block;
    width: 225px;
    max-width: 100%;
    height: auto;
}

/* Scenario Banner & Chips */
.scn-banner { padding: 16px 20px; border-radius: 15px; border: 1px solid #DCE8E1; background: #FFFFFF; box-shadow: 0 4px 16px rgba(15, 38, 28, 0.045); margin-bottom: 14px; transition: box-shadow 0.2s ease; }
.scn-banner:hover { box-shadow: 0 8px 22px rgba(0, 91, 45, 0.08); }
.scn-title { font-size: 1.2rem; font-weight: 750; }
.scn-meta { font-size: .82rem; opacity: .75; margin: 2px 0 8px 0; }
.chip { display: inline-block; padding: 3px 10px; margin: 2px 6px 2px 0; border-radius: 999px; background: #EAF5EF; color: #005B2D; font-size: .78rem; font-weight: 650; border: 1px solid #BFE0CC; }
.risk-badge { display: inline-block; padding: 5px 14px; border-radius: 999px; font-weight: 800; font-size: .85rem; letter-spacing: .5px; color: #fff; }
.risk-LOW { background: #007A3D; } .risk-MEDIUM { background: #F7941D; } .risk-HIGH { background: #C0392B; }

/* KPI Card Typography */
.kpi-label { font-size: .76rem; text-transform: uppercase; letter-spacing: .6px; opacity: .72; font-weight: 650; }
.kpi-value { font-size: 1.55rem; font-weight: 780; line-height: 1.25; }
.kpi-delta { font-size: .82rem; font-weight: 650; } .kpi-delta.good { color: #007A3D; } .kpi-delta.bad { color: #C0392B; } .kpi-delta.neutral { opacity: .7; }
.kpi-hint { font-size: .72rem; opacity: .6; }
.kpi-formula { font-size: .70rem; font-family: 'Consolas', 'Courier New', monospace; color: #005B2D; background: #EAF5EF; border: 1px dashed #BFE0CC; border-radius: 6px; padding: 4px 7px; margin-top: 6px; line-height: 1.35; }
.insight-box { padding: 14px 18px; border-radius: 14px; border: 1px solid #BFE0CC; background: linear-gradient(135deg,rgba(0,122,61,.07),rgba(247,148,29,.05)); margin: 8px 0 14px 0; }
.ai-card { padding: 16px; border: 1px solid var(--border-color); border-radius: 14px; background: var(--secondary-background-color); }

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #D2E3D9 !important;
    padding-top: 1.5rem;
}
[data-testid="stSidebar"] > div:first-child {
    background-color: #FFFFFF !important;
}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] h1 {
    color: #173B2A !important;
}
[data-testid="stSidebar"] .stButton > button {
    background-color: #FFFFFF !important;
    color: #173B2A !important;
    border: 1px solid #C8DCD1 !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 6px rgba(0, 91, 45, 0.03);
    transition: all 0.2s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #EAF5EF !important;
    border-color: #007A3D !important;
    color: #005B2D !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #005B2D, #007A3D) !important;
    color: #FFFFFF !important;
    border: none !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 15px rgba(0, 91, 45, 0.25) !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
[data-testid="stSidebar"] .stButton > button[kind="primary"] span {
    color: #FFFFFF !important;
}

/* Interactive Clickable Fintech KPI Card */
.kpi-card {
    position: relative;
    min-height: 116px;
    background: linear-gradient(145deg, #FFFFFF 0%, #F7FAF8 100%) !important;
    border: 1px solid #D5E0DA !important;
    border-radius: 12px !important;
    padding: 14px 18px !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04), 0 1px 2px rgba(15, 23, 42, 0.03) !important;
    transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1);
    cursor: pointer;
    overflow: hidden !important;
    margin-bottom: 10px !important;
    box-sizing: border-box;
    pointer-events: none;
}
.kpi-card.good { border-left: 5px solid #007A3D !important; }
.kpi-card.bad { border-left: 5px solid #C93B2B !important; }
.kpi-card.neutral { border-left: 5px solid #5B7065 !important; }

div[data-testid="stElementContainer"]:has(.kpi-clickable-wrap):has(+ div[data-testid="stElementContainer"]:hover) .kpi-card,
.kpi-card:hover {
    transform: translateY(-3px);
    background: #FFFFFF !important;
    border-color: #007A3D !important;
    box-shadow: 0 12px 24px rgba(0, 91, 45, 0.10), 0 4px 8px rgba(0, 91, 45, 0.06) !important;
}

.kpi-calc-pill {
    position: absolute;
    top: 11px;
    right: 12px;
    display: inline-flex;
    align-items: center;
    gap: 0px;
    font-size: 0.76rem;
    font-weight: 600;
    color: #64748B;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 99px;
    padding: 2px 7px;
    transition: all 0.22s ease;
}
.kpi-calc-pill .calc-text {
    max-width: 0;
    opacity: 0;
    overflow: hidden;
    white-space: nowrap;
    font-size: 0.68rem;
    font-weight: 700;
    transition: max-width 0.25s ease, opacity 0.2s ease, margin-left 0.2s ease;
}
div[data-testid="stElementContainer"]:has(.kpi-clickable-wrap):has(+ div[data-testid="stElementContainer"]:hover) .kpi-calc-pill,
.kpi-card:hover .kpi-calc-pill {
    color: #005B2D;
    background: #EAF5EF;
    border-color: #86EFAC;
    padding: 2px 10px;
    box-shadow: 0 2px 5px rgba(0, 91, 45, 0.08);
}
div[data-testid="stElementContainer"]:has(.kpi-clickable-wrap):has(+ div[data-testid="stElementContainer"]:hover) .kpi-calc-pill .calc-text,
.kpi-card:hover .kpi-calc-pill .calc-text {
    max-width: 120px;
    opacity: 1;
    margin-left: 5px;
}

div[data-testid="stElementContainer"]:has(.kpi-clickable-wrap) + div[data-testid="stElementContainer"] {
    margin-top: -126px !important;
    margin-bottom: 14px !important;
    height: 116px !important;
    position: relative !important;
    z-index: 10 !important;
}
div[data-testid="stElementContainer"]:has(.kpi-clickable-wrap) + div[data-testid="stElementContainer"] button {
    width: 100% !important;
    height: 116px !important;
    opacity: 0 !important;
    cursor: pointer !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}
button[data-baseweb="tab"][aria-selected="true"] { color: #007A3D !important; font-weight: 700 !important; }
div[data-baseweb="tab-highlight"] { background-color: #007A3D !important; }
/* Professional NBE Toggle Switch Styling */
div[data-testid="stToggle"] {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    padding: 6px 12px;
    transition: all 0.2s ease;
}
div[data-testid="stToggle"]:hover {
    border-color: #007A3D;
    background: #EAF5EF;
}
div[data-testid="stToggle"] label[data-baseweb="checkbox"] > div:first-child {
    background-color: #007A3D !important;
}
div[data-testid="stToggle"] p {
    font-family: monospace !important;
    font-weight: 700 !important;
    color: #005B2D !important;
}
/* 1. منع تمدد حاويات Streamlit خارج عرض شاشة الموبايل */
html {
    scroll-behavior: smooth !important;
}
html, body, [data-testid="stAppViewContainer"], .main {
    max-width: 100vw !important;
    overflow-x: clip !important;
}
[data-testid="stVerticalBlock"],
[data-testid="stHorizontalBlock"],
[data-testid="stColumn"],
[data-testid="stElementContainer"],
.stMarkdown {
    min-width: 0 !important;
    max-width: 100% !important;
}

/* 2. حاوية التمرير الأفقي السلس للقوائم المالية */
.fs-scroll-wrapper {
    display: block !important;
    width: 100% !important;
    max-width: 100% !important;
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch !important;
    padding-bottom: 6px;
}
.fs-table-inner {
    min-width: 780px;
    width: 100%;
}

/* 3. شاشات التابلت (641px إلى 1024px): عرض كارتين في الصف بدلاً من 4 */
@media (max-width: 1024px) and (min-width: 641px) {
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.75rem !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.75rem) !important;
        min-width: calc(50% - 0.75rem) !important;
        max-width: calc(50% - 0.75rem) !important;
    }
}

/* 4. شاشات الموبايل (أقل من 640px): عمود واحد كامل العرض + تبويبات قابلة للسحب */
@media (max-width: 640px) {
    .block-container {
        padding-top: 0.8rem !important;
        padding-left: 0.6rem !important;
        padding-right: 0.6rem !important;
    }

    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        flex-wrap: nowrap !important;
        gap: 0.45rem !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
    }

    /* الهيدر العلوي للبنك */
    .app-header {
        flex-direction: column !important;
        align-items: flex-start !important;
        gap: 10px !important;
        padding: 14px 16px !important;
        border-radius: 12px !important;
    }
    .app-title {
        font-size: 1.15rem !important;
        line-height: 1.3 !important;
    }
    .app-subtitle {
        font-size: 0.76rem !important;
    }
    .app-left-section {
        width: 100% !important;
        justify-content: space-between !important;
    }
    .app-logo {
        height: 34px !important;
    }

    /* التبويبات (Tabs) قابلة للسحب الأفقي باللمس */
    [data-baseweb="tab-list"] {
        overflow-x: auto !important;
        overflow-y: hidden !important;
        flex-wrap: nowrap !important;
        -webkit-overflow-scrolling: touch !important;
        scrollbar-width: none;
    }
    [data-baseweb="tab-list"]::-webkit-scrollbar {
        display: none;
    }
    button[data-baseweb="tab"] {
        white-space: nowrap !important;
        flex-shrink: 0 !important;
        font-size: 0.85rem !important;
        padding-left: 10px !important;
        padding-right: 10px !important;
    }

    /* كروت المؤشرات KPI Cards + زر التدقيق المخفي */
    .kpi-card {
        min-height: 104px !important;
        padding: 12px 14px !important;
    }
    .kpi-value {
        font-size: 1.32rem !important;
    }
    div[data-testid="stElementContainer"]:has(.kpi-clickable-wrap) + div[data-testid="stElementContainer"] {
        margin-top: -114px !important;
        height: 104px !important;
    }
    div[data-testid="stElementContainer"]:has(.kpi-clickable-wrap) + div[data-testid="stElementContainer"] button {
        height: 104px !important;
    }

    .ai-card {
        padding: 12px !important;
    }
}

/* Responsive rules for Sculpted S-Curve Circular Navigation Shell */
@media (max-width: 1024px) {
    .st-key-nbe_curve_terrace::before {
        display: none !important;
    }
    .st-key-nbe_curve_terrace {
        border-radius: 16px 16px 0 0 !important;
        border-left: 4.5px solid #F7941D !important;
        padding: 12px 14px !important;
    }
    .st-key-nbe_curve_terrace [data-testid="stHorizontalBlock"] {
        flex-direction: row !important;
        flex-wrap: wrap !important;
    }
    .st-key-nbe_curve_terrace [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 calc(25% - 0.35rem) !important;
        min-width: calc(25% - 0.35rem) !important;
        max-width: calc(25% - 0.35rem) !important;
    }
    .nbe-sculpted-deck {
        border-radius: 0 0 18px 18px !important;
        padding: 16px 18px !important;
    }
}
@media (max-width: 640px) {
    .st-key-nbe_topbar_shell {
        padding: 12px 14px !important;
        border-radius: 14px !important;
    }
    .nbe-topbar {
        flex-direction: column !important;
        align-items: flex-start !important;
    }
    .nbe-brand-sep { display: none !important; }
    .nbe-topbar-right { width: 100%; }
    .nbe-market-strip { width: 100%; justify-content: space-between; overflow-x: auto; }
    .st-key-nbe_curve_terrace [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.35rem) !important;
        min-width: calc(50% - 0.35rem) !important;
        max-width: calc(50% - 0.35rem) !important;
    }
    .nbe-deck-title { font-size: 1.28rem !important; }
    .nbe-hero-art-panel { width: 100%; padding: 9px 12px; }
    .nbe-hero-art-svg { width: 100%; }
}

/* ============================================================================
   Global Internal Pages Design System (Matches NBE Sculpted Fusion Shell)
   ============================================================================ */
/* Elevated White Cards for st.container(border=True) */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D8E6DF !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 16px rgba(2, 43, 26, 0.045) !important;
    padding: 16px 20px !important;
    transition: box-shadow 0.2s ease, border-color 0.2s ease !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #BDD8C9 !important;
    box-shadow: 0 8px 22px rgba(0, 91, 45, 0.07) !important;
}

/* Crisp White Expander Cards */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D8E6DF !important;
    border-radius: 14px !important;
    box-shadow: 0 3px 12px rgba(2, 43, 26, 0.04) !important;
    overflow: hidden !important;
}
[data-testid="stExpander"] summary {
    font-weight: 700 !important;
    color: #0D261B !important;
}
[data-testid="stExpander"] summary:hover {
    color: #007A3D !important;
}

/* Modern Segmented Pill-Track Tabs */
[data-baseweb="tab-list"] {
    background-color: #EBF2EE !important;
    padding: 5px 6px !important;
    border-radius: 13px !important;
    border: 1px solid #D5E4DC !important;
    gap: 4px !important;
    margin-bottom: 14px !important;
}
button[data-baseweb="tab"] {
    border-radius: 9px !important;
    padding: 8px 16px !important;
    font-weight: 650 !important;
    font-size: 0.88rem !important;
    color: #2B4C3B !important;
    background: transparent !important;
    transition: all 0.18s ease !important;
}
button[data-baseweb="tab"]:hover {
    background: rgba(255, 255, 255, 0.65) !important;
    color: #005B2D !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: #FFFFFF !important;
    color: #005B2D !important;
    font-weight: 800 !important;
    box-shadow: 0 2px 8px rgba(0, 91, 45, 0.10) !important;
    border-bottom: 2.5px solid #F7941D !important;
}
div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
    display: none !important;
}

/* Reusable Institutional Card Header & Step Badges for Scenarios / Settings */
.nbe-card-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1.5px solid #EAF3EE;
}
.nbe-card-hdr-left {
    display: flex;
    align-items: center;
    gap: 10px;
}
.nbe-step-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border-radius: 8px;
    background: linear-gradient(135deg, #005B2D, #007A3D);
    color: #FFFFFF;
    font-size: 0.80rem;
    font-weight: 800;
    box-shadow: 0 3px 8px rgba(0, 91, 45, 0.22);
    flex-shrink: 0;
}
.nbe-card-title {
    font-size: 1.02rem;
    font-weight: 800;
    color: #0D261B;
    line-height: 1.2;
}
.nbe-card-sub {
    font-size: 0.78rem;
    color: #5C7267;
    margin-top: 1px;
}
.nbe-pill-tag {
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 999px;
    background: #EAF5EF;
    color: #005B2D;
    border: 1px solid #C5E0D0;
    font-size: 0.72rem;
    font-weight: 750;
    white-space: nowrap;
}
.nbe-pill-tag.gold {
    background: #FFF6E6;
    color: #B45309;
    border-color: #FCD8A1;
}

/* Upgraded Scenario Summary Banner */
.scn-banner {
    padding: 15px 20px !important;
    border-radius: 15px !important;
    border: 1px solid #D8E6DF !important;
    border-left: 4.5px solid #007A3D !important;
    background: #FFFFFF !important;
    box-shadow: 0 4px 16px rgba(2, 43, 26, 0.045) !important;
    margin-bottom: 14px !important;
}

/* ============================================================================
   Storytelling Chapter Headers & Polished DataFrame Containers
   ============================================================================ */
.nbe-story-chapter {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 12px 18px;
    margin: 6px 0 14px 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #F7FBF9 100%);
    border: 1px solid #D8E6DF;
    border-left: 4.5px solid #007A3D;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(2, 43, 26, 0.04);
    flex-wrap: wrap;
}
.nbe-ch-left {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
}
.nbe-ch-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 34px;
    height: 30px;
    padding: 0 9px;
    border-radius: 9px;
    background: linear-gradient(135deg, #022B1A 0%, #007A3D 100%);
    color: #FCD34D;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 0.80rem;
    font-weight: 850;
    letter-spacing: 0.6px;
    box-shadow: 0 3px 8px rgba(2, 43, 26, 0.18);
    flex-shrink: 0;
}
.nbe-ch-title {
    font-size: 1.04rem;
    font-weight: 800;
    color: #0D261B;
    line-height: 1.2;
}
.nbe-ch-sub {
    font-size: 0.79rem;
    color: #566D61;
    margin-top: 2px;
}
.nbe-ch-badge {
    display: inline-flex;
    align-items: center;
    padding: 4px 11px;
    border-radius: 999px;
    background: #FFF6E6;
    color: #B45309;
    border: 1px solid #FCD8A1;
    font-size: 0.70rem;
    font-weight: 800;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    white-space: nowrap;
}
[data-testid="stDataFrame"] {
    border: 1px solid #D8E6DF !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: 0 2px 8px rgba(2, 43, 26, 0.03) !important;
}

/* ============================================================================
   Interactive Emerald Navigation Cards (Replaces st.tabs across Statements, Scenarios & Settings)
   ============================================================================ */
.st-key-nbe_em_switch_fs,
.st-key-nbe_em_switch_scn,
.st-key-nbe_em_switch_sys,
.st-key-nbe_em_switch_kpi {
    margin: 4px 0 14px 0 !important;
}
.st-key-nbe_em_switch_fs [data-testid="stHorizontalBlock"],
.st-key-nbe_em_switch_scn [data-testid="stHorizontalBlock"],
.st-key-nbe_em_switch_sys [data-testid="stHorizontalBlock"],
.st-key-nbe_em_switch_kpi [data-testid="stHorizontalBlock"] {
    gap: 0.65rem !important;
}
.st-key-nbe_em_switch_fs .stButton > button,
.st-key-nbe_em_switch_scn .stButton > button,
.st-key-nbe_em_switch_sys .stButton > button,
.st-key-nbe_em_switch_kpi .stButton > button {
    min-height: 46px !important;
    height: 46px !important;
    border-radius: 13px !important;
    font-size: 0.90rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.15px;
    transition: all 0.2s cubic-bezier(.22,1,.36,1) !important;
}
.st-key-nbe_em_switch_fs .stButton > button[kind="secondary"],
.st-key-nbe_em_switch_scn .stButton > button[kind="secondary"],
.st-key-nbe_em_switch_sys .stButton > button[kind="secondary"],
.st-key-nbe_em_switch_kpi .stButton > button[kind="secondary"] {
    background: #FFFFFF !important;
    color: #173B2A !important;
    border: 1.5px solid #D5E4DC !important;
    box-shadow: 0 2px 8px rgba(2, 43, 26, 0.04) !important;
}
.st-key-nbe_em_switch_fs .stButton > button[kind="secondary"]:hover,
.st-key-nbe_em_switch_scn .stButton > button[kind="secondary"]:hover,
.st-key-nbe_em_switch_sys .stButton > button[kind="secondary"]:hover,
.st-key-nbe_em_switch_kpi .stButton > button[kind="secondary"]:hover {
    background: #F4F9F6 !important;
    border-color: #007A3D !important;
    color: #005B2D !important;
    transform: translateY(-2px);
    box-shadow: 0 6px 14px rgba(0, 91, 45, 0.09) !important;
}
.st-key-nbe_em_switch_fs .stButton > button[kind="primary"],
.st-key-nbe_em_switch_scn .stButton > button[kind="primary"],
.st-key-nbe_em_switch_sys .stButton > button[kind="primary"],
.st-key-nbe_em_switch_kpi .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #022B1A 0%, #005B2D 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #005B2D !important;
    border-bottom: 3.5px solid #F7941D !important;
    font-weight: 800 !important;
    box-shadow: 0 6px 18px rgba(2, 43, 26, 0.20) !important;
}
.st-key-nbe_em_switch_fs .stButton > button[kind="primary"] p,
.st-key-nbe_em_switch_scn .stButton > button[kind="primary"] p,
.st-key-nbe_em_switch_sys .stButton > button[kind="primary"] p,
.st-key-nbe_em_switch_kpi .stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
}

/* ============================================================================
   Full-Width Clickable Collapsible Executive Section Headers (Sections 01–06)
   - Entire bar is clickable via transparent absolute button overlay (no Open/Hide button)
   ============================================================================ */
[class*="st-key-nbe_sec_hdr_"] {
    position: relative !important;
    background: linear-gradient(90deg, #FFFFFF 0%, #F7FBF9 100%) !important;
    border: 1px solid #D8E6DF !important;
    border-left: 4.5px solid #007A3D !important;
    border-radius: 14px !important;
    padding: 13px 18px !important;
    margin: 10px 0 12px 0 !important;
    box-shadow: 0 3px 12px rgba(2, 43, 26, 0.04) !important;
    cursor: pointer !important;
    overflow: hidden !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease !important;
}
[class*="st-key-nbe_sec_hdr_"]:hover {
    border-color: #BDD8C9 !important;
    border-left-color: #F7941D !important;
    box-shadow: 0 7px 20px rgba(0, 91, 45, 0.09) !important;
    transform: translateY(-1px);
}
[class*="st-key-nbe_sec_hdr_"] > div,
[class*="st-key-nbe_sec_hdr_"] [data-testid="stVerticalBlock"] {
    position: static !important;
    gap: 0 !important;
    row-gap: 0 !important;
}
[class*="st-key-nbe_sec_hdr_"] [data-testid="stElementContainer"]:not(:has(button)),
[class*="st-key-nbe_sec_hdr_"] .stMarkdown,
[class*="st-key-nbe_sec_hdr_"] [data-testid="stMarkdownContainer"] {
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    pointer-events: none !important;
}
/* Full-bar invisible clickable button overlay */
[class*="st-key-nbe_sec_hdr_"] [data-testid="stElementContainer"]:has(button) {
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 20 !important;
}
[class*="st-key-nbe_sec_hdr_"] .stButton {
    width: 100% !important;
    height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
}
[class*="st-key-nbe_sec_hdr_"] .stButton > button {
    width: 100% !important;
    height: 100% !important;
    min-height: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
    opacity: 0 !important;
    cursor: pointer !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    transform: none !important;
}
.nbe-sec-right-grp {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    flex-shrink: 0;
}
.nbe-sec-chevron {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: #F1F7F4;
    color: #005B2D;
    border: 1.5px solid #CFE2D7;
    font-size: 0.92rem;
    font-weight: 800;
    line-height: 1;
    transition: all 0.2s ease;
}
.nbe-sec-chevron.open {
    background: #005B2D;
    color: #FFFFFF;
    border-color: #005B2D;
}
[class*="st-key-nbe_sec_hdr_"]:hover .nbe-sec-chevron {
    background: #007A3D;
    color: #FFFFFF;
    border-color: #007A3D;
}

/* Subtle Bottom Collapse Pill inside Expanded Dashboard Sections */
[class*="st-key-nbe_sec_ftr_"] {
    margin: 4px 0 14px 0 !important;
}
[class*="st-key-nbe_sec_ftr_"] .stButton > button {
    min-height: 30px !important;
    height: 30px !important;
    padding: 0 14px !important;
    border-radius: 999px !important;
    font-size: 0.75rem !important;
    font-weight: 700 !important;
    background: #FFFFFF !important;
    color: #566D61 !important;
    border: 1px solid #D5E4DC !important;
    box-shadow: 0 2px 6px rgba(2, 43, 26, 0.04) !important;
    white-space: nowrap !important;
}
[class*="st-key-nbe_sec_ftr_"] .stButton > button:hover {
    background: #EAF5EF !important;
    border-color: #007A3D !important;
    color: #005B2D !important;
    transform: translateY(-1px) !important;
}

/* ============================================================================
   Regulatory Compliance Radar (Traffic-Light Pills for LCR, NSFR, ΔEVE, NOP)
   ============================================================================ */
.nbe-radar-wrap {
    display: flex;
    flex-direction: column;
    gap: 6px;
}
.nbe-radar-hdr {
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.75px;
    text-transform: uppercase;
    color: #566D61;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.nbe-radar-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 7px;
}
.nbe-radar-pill {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 6px 10px;
    border-radius: 10px;
    border: 1px solid #DCE8E1;
    background: #F8FBF9;
    font-size: 0.76rem;
    line-height: 1.2;
}
.nbe-radar-pill.green { background: #ECFDF5; border-color: #A7F3D0; color: #065F46; }
.nbe-radar-pill.amber { background: #FFFBEB; border-color: #FDE68A; color: #92400E; }
.nbe-radar-pill.red   { background: #FEF2F2; border-color: #FECACA; color: #991B1B; }
.nbe-radar-left {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-weight: 750;
}
.nbe-radar-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.nbe-radar-dot.green { background: #10B981; box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22); }
.nbe-radar-dot.amber { background: #F59E0B; box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.22); }
.nbe-radar-dot.red   { background: #EF4444; box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.22); }
.nbe-radar-val {
    font-family: 'Consolas', 'Courier New', monospace;
    font-weight: 800;
    font-size: 0.78rem;
    white-space: nowrap;
}

/* ============================================================================
   Attached [MySQL Connected | ↻] Pill Group (Flush, Zero Gap)
   ============================================================================ */
.st-key-nbe_db_status_group {
    display: flex !important;
    justify-content: flex-end !important;
    width: 100% !important;
}
.st-key-nbe_db_status_group [data-testid="stHorizontalBlock"] {
    display: inline-flex !important;
    width: auto !important;
    gap: 0 !important;
    align-items: center !important;
    justify-content: flex-end !important;
    margin-left: auto !important;
}
.st-key-nbe_db_status_group [data-testid="stColumn"],
.st-key-nbe_db_status_group [data-testid="stVerticalBlock"],
.st-key-nbe_db_status_group [data-testid="stElementContainer"],
.st-key-nbe_db_status_group [data-testid="stMarkdownContainer"],
.st-key-nbe_db_status_group .stMarkdown,
.st-key-nbe_db_status_group .stButton,
.st-key-nbe_db_status_group .st-key-nbe_top_sync_btn {
    width: auto !important;
    flex: 0 0 auto !important;
    min-width: 0 !important;
    height: 34px !important;
    min-height: 34px !important;
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
}
.st-key-nbe_db_status_group:has(.st-key-nbe_top_sync_btn) .nbe-status-badge {
    border-top-right-radius: 0 !important;
    border-bottom-right-radius: 0 !important;
    padding-right: 11px !important;
}
.st-key-nbe_db_status_group .st-key-nbe_top_sync_btn button,
.st-key-nbe_db_status_group .st-key-unified_sync_db_btn button {
    border-radius: 0 999px 999px 0 !important;
    width: 36px !important;
    min-width: 36px !important;
    max-width: 36px !important;
    height: 34px !important;
    min-height: 34px !important;
    margin-left: -1px !important;
    background: linear-gradient(135deg, #047857 0%, #059669 100%) !important;
    border: none !important;
    border-left: 1px solid rgba(255, 255, 255, 0.28) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(5, 150, 105, 0.26) !important;
}
.st-key-nbe_db_status_group .st-key-nbe_top_sync_btn button p,
.st-key-nbe_db_status_group .st-key-nbe_top_sync_btn button span,
.st-key-nbe_db_status_group .st-key-unified_sync_db_btn button p,
.st-key-nbe_db_status_group .st-key-unified_sync_db_btn button span {
    color: #FFFFFF !important;
}
.st-key-nbe_db_status_group .st-key-nbe_top_sync_btn button:hover,
.st-key-nbe_db_status_group .st-key-unified_sync_db_btn button:hover {
    background: linear-gradient(135deg, #004723 0%, #047857 100%) !important;
    color: #FCD34D !important;
    transform: none !important;
    box-shadow: 0 4px 14px rgba(0, 91, 45, 0.34) !important;
}
.st-key-nbe_db_status_group .st-key-nbe_top_sync_btn button:hover p,
.st-key-nbe_db_status_group .st-key-nbe_top_sync_btn button:hover span,
.st-key-nbe_db_status_group .st-key-unified_sync_db_btn button:hover p,
.st-key-nbe_db_status_group .st-key-unified_sync_db_btn button:hover span {
    color: #FCD34D !important;
}

/* ============================================================================
   Sticky Compact Top Navigation Bar + Scrollable Hero Deck + Floating Back-to-Top
   ============================================================================ */
/* Ensure Streamlit's main vertical wrapper doesn't trap sticky elements */
[data-testid="stMainBlockContainer"],
.block-container,
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
    overflow: visible !important;
}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.st-key-nbe_sticky_topbar),
[data-testid="stVerticalBlock"] > div:has(> .st-key-nbe_sticky_topbar),
.st-key-nbe_sticky_topbar {
    position: -webkit-sticky !important;
    position: sticky !important;
    top: 0.25rem !important;
    z-index: 99999 !important;
}
.st-key-nbe_sticky_topbar {
    margin: 0 !important;
    background: #FFFFFF !important;
    border: 1px solid #D5E4DC !important;
    border-bottom: none !important;
    border-radius: 20px 20px 0 0 !important;
    box-shadow: 0 8px 24px rgba(2, 43, 26, 0.10), 0 2px 6px rgba(2, 43, 26, 0.04) !important;
    overflow: hidden !important;
}
.st-key-nbe_sticky_topbar,
.st-key-nbe_sticky_topbar > div,
.st-key-nbe_sticky_topbar > [data-testid="stVerticalBlock"],
.st-key-nbe_sticky_topbar > div > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
    row-gap: 0 !important;
}
.st-key-nbe_sticky_topbar > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"],
.st-key-nbe_sticky_topbar > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
}
.st-key-nbe_sticky_topbar > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
.st-key-nbe_sticky_topbar > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
.st-key-nbe_sticky_topbar > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div,
.st-key-nbe_sticky_topbar > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div {
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
}
.st-key-nbe_sticky_topbar .st-key-nbe_white_zone {
    padding: 8px 20px 10px 22px !important;
    justify-content: center !important;
}
.st-key-nbe_sticky_topbar .st-key-nbe_curve_terrace {
    padding: 8px 18px 8px 22px !important;
}
.st-key-nbe_sticky_topbar .st-key-nbe_curve_terrace .stButton > button {
    min-height: 54px !important;
    padding: 3px 6px !important;
    gap: 5px !important;
}
.st-key-nbe_sticky_topbar .st-key-nbe_curve_terrace .stButton > button::before {
    width: 28px !important;
    height: 28px !important;
    pointer-events: none !important;
}
.st-key-nbe_sticky_topbar .st-key-nbe_curve_terrace .stButton > button > * {
    pointer-events: none !important;
}

/* Scrollable Lower Deep-Emerald Hero Deck seamlessly attached below the Sticky Top Bar */
.st-key-nbe_hero_shell {
    margin: -16px 0 18px 0 !important;
    border: 1px solid #D5E4DC !important;
    border-top: none !important;
    border-radius: 0 0 20px 20px !important;
    box-shadow: 0 12px 28px rgba(2, 43, 26, 0.10) !important;
    overflow: hidden !important;
}
.st-key-nbe_hero_shell [data-testid="stElementContainer"],
.st-key-nbe_hero_shell .stMarkdown {
    margin: 0 !important;
    padding: 0 !important;
}

/* Floating Back-to-Top Button (NBE Orange #F7941D) */
.nbe-back-to-top {
    position: fixed !important;
    bottom: 24px !important;
    right: 26px !important;
    z-index: 9999 !important;
    width: 46px !important;
    height: 46px !important;
    border-radius: 50% !important;
    background: linear-gradient(135deg, #F7941D 0%, #E07B0A 100%) !important;
    color: #FFFFFF !important;
    border: 2px solid #FFFFFF !important;
    box-shadow: 0 8px 22px rgba(247, 148, 29, 0.42) !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 1.3rem !important;
    font-weight: 900 !important;
    text-decoration: none !important;
    cursor: pointer !important;
    transition: transform 0.22s cubic-bezier(.22,1,.36,1), box-shadow 0.22s ease, background 0.2s ease !important;
}
.nbe-back-to-top:hover {
    background: linear-gradient(135deg, #E07B0A 0%, #C26300 100%) !important;
    color: #FFFFFF !important;
    transform: translateY(-4px) scale(1.07) !important;
    box-shadow: 0 12px 28px rgba(247, 148, 29, 0.55) !important;
}
</style>
"""


# ----------------------------------------------------------------------------
# Visual components: DataFrames, Plotly themes, Header, and KPI Cards
# ----------------------------------------------------------------------------
def show_df(df, height=None):
    """Render a full-width DataFrame without index."""
    kwargs = {"use_container_width": True, "hide_index": True}
    if height:
        kwargs["height"] = height
    st.dataframe(df, **kwargs)


def doc_button(subpath: str = "", label: str = "📘 Online Documentation"):
    """Render a clean external documentation link button if DOCS_ENABLED is True."""
    if not DOCS_ENABLED:
        return
    url = DOCS_BASE_URL.rstrip("/") + "/" + str(subpath).lstrip("/")
    st.markdown(
        f'<div style="text-align:right; margin-bottom:8px;">'
        f'<a href="{url}" target="_blank" style="text-decoration:none; background:#EAF5EF; color:#005B2D; '
        f'padding:5px 12px; border-radius:8px; font-size:0.8rem; font-weight:700; border:1px solid #BFE0CC;">'
        f'{label} ↗</a></div>',
        unsafe_allow_html=True,
    )


def render_section_banner(section_num: str, title: str, subtitle: str = "", badge: str = ""):
    """Render a clean executive section banner with numbered emerald badge."""
    sub_h = f'<div class="nbe-ch-sub">{subtitle}</div>' if subtitle else ""
    bdg_h = f'<span class="nbe-ch-badge">{badge}</span>' if badge else ""
    html_str = (
        '<div class="nbe-story-chapter">'
        '<div class="nbe-ch-left">'
        f'<span class="nbe-ch-num">{section_num}</span>'
        f'<div><div class="nbe-ch-title">{title}</div>{sub_h}</div>'
        '</div>'
        f'{bdg_h}'
        '</div>'
    )
    st.markdown(html_str, unsafe_allow_html=True)


# Backward-compatible alias
render_story_chapter = render_section_banner


def render_collapsible_section(
    section_num: str,
    title: str,
    subtitle: str = "",
    badge: str = "",
    state_key: str = "sec",
    default_expanded: bool = False,
) -> bool:
    """
    Render a full-width clickable NBE Executive Section Header (numbered emerald badge + title + gold pill + chevron).
    Clicking anywhere on the bar toggles expand/collapse with zero separate Open/Hide button.
    """
    from contextlib import nullcontext

    full_state_key = f"_sec_open_{state_key}"
    if full_state_key not in st.session_state:
        st.session_state[full_state_key] = bool(default_expanded)
    is_open = bool(st.session_state[full_state_key])

    sub_h = f'<div class="nbe-ch-sub">{subtitle}</div>' if subtitle else ""
    bdg_h = f'<span class="nbe-ch-badge">{badge}</span>' if badge else ""
    chev_cls = "nbe-sec-chevron open" if is_open else "nbe-sec-chevron"
    chev_icon = "▾" if is_open else "▸"

    inner_html = (
        '<div style="display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; width:100%;">'
        '<div class="nbe-ch-left">'
        f'<span class="nbe-ch-num">{section_num}</span>'
        f'<div><div class="nbe-ch-title">{title}</div>{sub_h}</div>'
        '</div>'
        '<div class="nbe-sec-right-grp">'
        f'{bdg_h}'
        f'<span class="{chev_cls}">{chev_icon}</span>'
        '</div>'
        '</div>'
    )

    try:
        hdr_ctx = st.container(key=f"nbe_sec_hdr_{state_key}")
    except TypeError:
        hdr_ctx = nullcontext()

    with hdr_ctx:
        st.markdown(inner_html, unsafe_allow_html=True)
        if st.button(" ", key=f"btn_sec_tog_{state_key}", use_container_width=True):
            st.session_state[full_state_key] = not is_open
            try:
                st.rerun(scope="fragment")
            except Exception:
                st.rerun()

    return bool(st.session_state[full_state_key])


def render_section_collapse_footer(state_key: str, label: str = "Collapse section") -> None:
    """Render a sleek right-aligned collapse button at the bottom of an expanded section so users never have to scroll back up."""
    from contextlib import nullcontext

    full_state_key = f"_sec_open_{state_key}"
    try:
        ftr_ctx = st.container(key=f"nbe_sec_ftr_{state_key}")
    except TypeError:
        ftr_ctx = nullcontext()

    with ftr_ctx:
        _, c_btn = st.columns([9.5, 2.2], gap="small")
        with c_btn:
            if st.button(f"▴ {label}", key=f"btn_sec_ftr_{state_key}", use_container_width=True):
                st.session_state[full_state_key] = False
                try:
                    st.rerun(scope="fragment")
                except Exception:
                    st.rerun()


def render_emerald_switcher(options: list, state_key: str, container_key: str) -> str:
    """
    Render Interactive Emerald Navigation Cards (replaces st.tabs).
    Active card: Deep NBE Emerald (#022B1A -> #005B2D) with white text and gold bottom accent (#F7941D).
    Inactive cards: Clean white cards with soft border.
    """
    from contextlib import nullcontext

    if state_key not in st.session_state or st.session_state[state_key] not in options:
        st.session_state[state_key] = options[0]
    active_opt = st.session_state[state_key]

    try:
        ctx_mgr = st.container(key=container_key)
    except TypeError:
        ctx_mgr = nullcontext()

    with ctx_mgr:
        cols = st.columns(len(options), gap="small")
        for idx, opt in enumerate(options):
            is_act = active_opt == opt
            with cols[idx]:
                if st.button(
                    opt,
                    key=f"{container_key}_btn_{idx}",
                    type="primary" if is_act else "secondary",
                    use_container_width=True,
                ):
                    if not is_act:
                        st.session_state[state_key] = opt
                        try:
                            st.rerun(scope="fragment")
                        except Exception:
                            st.rerun()

    return st.session_state[state_key]


def style_nbe_figure(fig, height=None):
    """
    Apply cohesive NBE Sculpted Emerald & Gold styling to every Plotly figure:
      - Legend positioned cleanly at bottom-center (NEVER collides with title or top bar labels)
      - Generous top & bottom margins for zero text clipping
    """
    dark = str(st.get_option("theme.base") or "light").lower() == "dark"
    bg = "rgba(0,0,0,0)"
    text_color = "#EAF5EF" if dark else "#173B2A"
    title_color = "#FCD34D" if dark else "#022B1A"
    grid = "#35684D" if dark else "#E6EFEA"
    axis_line = "#4D8A6B" if dark else "#CFE2D7"
    fig.update_layout(
        autosize=True,
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        colorway=["#007A3D", "#F7941D", "#022B1A", "#10B981", "#D97706", "#34D399"],
        font=dict(color=text_color, family="Segoe UI, Inter, Arial, sans-serif", size=12),
        title=dict(
            font=dict(color=title_color, size=15, family="Segoe UI, Inter, Arial, sans-serif"),
            x=0.01,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        legend=dict(
            font=dict(color=text_color, size=11),
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor=grid, zerolinecolor=axis_line, linecolor=axis_line, showgrid=False, automargin=True),
        yaxis=dict(gridcolor=grid, zerolinecolor=axis_line, linecolor=axis_line, gridwidth=1, automargin=True),
        margin=dict(l=20, r=24, t=58, b=72),
        hoverlabel=dict(bgcolor="#022B1A", bordercolor="#F7941D", font=dict(color="#FFFFFF", size=12)),
        height=height or 400,
    )
    return fig


def _format_ai_briefing_html(raw_text: str) -> str:
    """
    Convert raw AI ALCO report text (from either Online Gemini or Offline Ollama)
    into a clean, compact, institutional HTML memo with icons, section underlines,
    styled tables, and numbered ALCO recommendation badges.
    """
    import html
    import re

    text = str(raw_text or "").strip()
    if not text:
        return ""

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    section_icons = {
        "executive summary": "📋",
        "key financial drivers": "📊",
        "key finanscial drivers": "📊",
        "risk and liquidity impact": "🛡️",
        "risk & liquidity impact": "🛡️",
        "strategic recommendations": "🎯",
        "strategic alco recommendations": "🎯",
        "overall risk": "⚖️",
    }

    def _clean_cell_val(cell_str: str) -> str:
        s = cell_str.strip()
        if re.match(r"^-?\d+\.\d{3,}$", s):
            try:
                return f"{float(s):,.2f}"
            except Exception:
                pass
        return html.escape(s)

    def _render_html_table(table_lines: list) -> str:
        parsed_rows = []
        for t_ln in table_lines:
            if re.match(r"^\|[\s\-:|]+\|$", t_ln):
                continue
            cells = [c.strip() for c in t_ln.strip("|").split("|")]
            parsed_rows.append(cells)

        if not parsed_rows:
            return ""

        headers = parsed_rows[0]
        body_rows = parsed_rows[1:]

        t_html = [
            '<div style="overflow-x:auto; margin:12px 0; border-radius:10px; border:1px solid #CBD5E1;">'
            '<table style="width:100%; border-collapse:collapse; font-size:0.83rem; text-align:left;">'
            '<thead><tr style="background:#005B2D; color:#FFFFFF;">'
        ]
        for h in headers:
            t_html.append(
                f'<th style="padding:8px 10px; font-weight:700; white-space:nowrap; border-bottom:2px solid #004220;">'
                f'{html.escape(h)}</th>'
            )
        t_html.append("</tr></thead><tbody>")

        for r_idx, row in enumerate(body_rows):
            bg = "#FFFFFF" if r_idx % 2 == 0 else "#F8FAFC"
            t_html.append(f'<tr style="background:{bg}; border-bottom:1px solid #E2E8F0;">')
            for c_val in row:
                clean_v = _clean_cell_val(c_val)
                upper_v = clean_v.upper()
                if upper_v in ("ADVERSE", "HIGH"):
                    badge = f'<span style="background:#FEE2E2; color:#991B1B; padding:2px 7px; border-radius:6px; font-weight:700; font-size:0.76rem;">{clean_v}</span>'
                    t_html.append(f'<td style="padding:7px 10px;">{badge}</td>')
                elif upper_v in ("POSITIVE", "OK", "LOW"):
                    badge = f'<span style="background:#DCFCE7; color:#166534; padding:2px 7px; border-radius:6px; font-weight:700; font-size:0.76rem;">{clean_v}</span>'
                    t_html.append(f'<td style="padding:7px 10px;">{badge}</td>')
                else:
                    is_num = bool(re.match(r"^-?[\d,]+(?:\.\d+)?%?$", clean_v))
                    align = "right" if is_num else "left"
                    t_html.append(f'<td style="padding:7px 10px; text-align:{align}; color:#1E293B;">{clean_v}</td>')
            t_html.append("</tr>")

        t_html.append("</tbody></table></div>")
        return "".join(t_html)

    html_parts = [
        '<div style="background:#FFFFFF; border:1px solid #D2E3D9; border-radius:14px; '
        'padding:20px 24px; box-shadow:0 4px 14px rgba(0,91,45,0.05); font-family:inherit; color:#1E293B; overflow-wrap:break-word;">'
    ]

    i = 0
    while i < len(lines):
        line = lines[i]

        # 1. Markdown Tables
        if line.startswith("|") and line.endswith("|"):
            tbl_block = []
            while i < len(lines) and lines[i].startswith("|") and lines[i].endswith("|"):
                tbl_block.append(lines[i])
                i += 1
            html_parts.append(_render_html_table(tbl_block))
            continue

        # 2. Horizontal rules (--- or ***)
        if re.match(r"^[-*_]{3,}$", line):
            html_parts.append('<hr style="border:none; border-top:1px solid #E2E8F0; margin:12px 0;">')
            i += 1
            continue

        clean_ln = re.sub(r"^#{1,6}\s*", "", line).strip()
        esc_ln = html.escape(clean_ln)
        esc_ln = re.sub(r"\*\*(.+?)\*\*", r'<strong style="color:#005B2D;">\1</strong>', esc_ln)

        # 3. Document Main Title Banner (first line if it starts with ALM Executive...)
        if i == 0 and re.match(r"^(?:<strong[^>]*>)?ALM Executive", esc_ln, re.IGNORECASE):
            title_clean = re.sub(r"</?strong[^>]*>", "", esc_ln)
            html_parts.append(
                f'<div style="background:linear-gradient(135deg,#005B2D,#007A3D); color:#FFFFFF; '
                f'padding:10px 16px; border-radius:10px; font-size:1.05rem; font-weight:750; margin-bottom:12px;">'
                f'🏛️ {title_clean}</div>'
            )
            i += 1
            continue

        # 4. Section Headers (matches with OR without colon, and with optional leading number like "1. Executive Summary")
        sec_match = re.match(
            r"^(?:\d+[.)]\s*)?(?:<strong[^>]*>)?(Executive Summary|Key Finans?cial Drivers|Risk (?:and|&) Liquidity Impact|Strategic(?: ALCO)? Recommendations|Overall Risk)(?:</strong>)?(?:\s*[:\-]\s*(.*))?$",
            esc_ln,
            re.IGNORECASE,
        )

        if sec_match:
            sec_title = sec_match.group(1).strip()
            rest_text = (sec_match.group(2) or "").strip()
            icon = section_icons.get(sec_title.lower(), "📌")

            if sec_title.lower() == "overall risk":
                badge_bg = "#FEF2F2" if "HIGH" in rest_text.upper() else ("#FFFBEB" if "MEDIUM" in rest_text.upper() else "#EAF5EF")
                badge_border = "#FCA5A5" if "HIGH" in rest_text.upper() else ("#FCD34D" if "MEDIUM" in rest_text.upper() else "#86EFAC")
                badge_color = "#991B1B" if "HIGH" in rest_text.upper() else ("#92400E" if "MEDIUM" in rest_text.upper() else "#005B2D")
                html_parts.append(
                    f'<div style="margin-top:14px; padding:12px 16px; border-radius:10px; '
                    f'background:{badge_bg}; border:1px solid {badge_border}; color:{badge_color}; font-size:0.92rem; line-height:1.55;">'
                    f'<strong>{icon} {sec_title}:</strong> {rest_text}</div>'
                )
            else:
                html_parts.append(
                    f'<div style="margin-top:16px; margin-bottom:8px; padding-bottom:5px; '
                    f'border-bottom:2px solid #EAF5EF; font-size:1.04rem; font-weight:750; color:#005B2D;">'
                    f'{icon} {sec_title}</div>'
                )
                if rest_text:
                    html_parts.append(
                        f'<p style="margin:4px 0 10px 0; font-size:0.93rem; line-height:1.65; color:#1E293B;">{rest_text}</p>'
                    )
            i += 1
            continue

        # 5. Bullet items (-, •, *)
        bullet_match = re.match(r"^[-•*]\s+(.*)$", esc_ln)
        if bullet_match:
            b_body = bullet_match.group(1)
            b_body = re.sub(r"^([A-Za-z0-9\s/&()%_+-]{2,50}):\s*", r'<strong style="color:#005B2D;">\1:</strong> ', b_body)
            html_parts.append(
                f'<div style="display:flex; align-items:flex-start; gap:9px; margin:6px 0 6px 6px; font-size:0.92rem; line-height:1.62;">'
                f'<span style="color:#007A3D; font-weight:800; font-size:1.05rem; line-height:1.4;">•</span>'
                f'<div style="flex:1;">{b_body}</div></div>'
            )
            i += 1
            continue

        # 6. Numbered recommendations (1., 2., 3.)
        num_match = re.match(r"^(\d+)[.)]\s+(.*)$", esc_ln)
        if num_match:
            n_idx = num_match.group(1)
            n_body = num_match.group(2)
            n_body = re.sub(r"^([A-Za-z0-9\s/&()%_+-]{2,50}):\s*", r'<strong style="color:#005B2D;">\1:</strong> ', n_body)
            html_parts.append(
                f'<div style="display:flex; align-items:flex-start; gap:10px; margin:7px 0 7px 4px; '
                f'background:#F8FAFC; border-left:3px solid #007A3D; padding:8px 12px; border-radius:6px; font-size:0.91rem; line-height:1.6;">'
                f'<span style="background:#005B2D; color:#FFFFFF; font-weight:700; font-size:0.78rem; '
                f'min-width:20px; height:20px; border-radius:50%; display:inline-flex; align-items:center; justify-content:center; margin-top:2px;">{n_idx}</span>'
                f'<div style="flex:1;">{n_body}</div></div>'
            )
            i += 1
            continue

        # 7. Standard paragraph
        html_parts.append(
            f'<p style="margin:6px 0; font-size:0.93rem; line-height:1.65; color:#1E293B;">{esc_ln}</p>'
        )
        i += 1

    html_parts.append("</div>")
    return "".join(html_parts)



def pct_change(before, after):
    """Compute percentage change between two values safely."""
    before = float(before or 0)
    after = float(after) if pd.notna(after) else np.nan
    return ((after - before) / abs(before) * 100.0) if before and pd.notna(after) else np.nan


@st.cache_data(show_spinner=False, max_entries=4)
def _load_logo_b64(path: str) -> str:
    """Read and Base64-encode logo image once instead of reading from disk on every rerun."""
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def render_page_header(
    title,
    subtitle=None,
    status="Connected",
    ticker_items: Optional[list] = None,
    docs_url: Optional[str] = None,
    edition_label: str = "ALCO SUITE",
    mode: str = "full",
):
    """
    Render the NBE Brand Header & Live FX/Gold (Before -> After) Telemetry Strip.
    Supports `mode="brand"` (Logo + Title only), `mode="telemetry"` (Ticker + Status + Docs only),
    or `mode="full"` (both combined). Single-line HTML guarantees zero Markdown code-block risk.
    """
    sub_html = f'<div class="app-subtitle">{subtitle}</div>' if subtitle else ""
    logo_html = ""
    sep_html = ""
    if mode in ("full", "brand"):
        try:
            logo_candidates = [
                globals().get("LOGO_REPORT_COLOR_PATH", ""),
                "nbe_logo.png",
                globals().get("LOGO_SIDEBAR_PATH", ""),
                "nbe_logo_only.png",
            ]
            chosen_logo = next((p for p in logo_candidates if p and os.path.exists(str(p))), "")
            encoded_logo = _load_logo_b64(chosen_logo) if chosen_logo else ""
            if encoded_logo:
                logo_html = f'<img src="data:image/png;base64,{encoded_logo}" class="app-logo" alt="NBE Logo">'
                sep_html = '<div class="nbe-brand-sep"></div>'
        except Exception:
            pass

    ed_html = f'<span class="nbe-edition-tag">{edition_label}</span>' if edition_label else ""
    brand_html = (
        '<div class="nbe-brand-zone">'
        f'{logo_html}{sep_html}'
        '<div class="app-title-container">'
        f'<div class="nbe-title-row"><span class="app-title">{title}</span>{ed_html}</div>'
        f'{sub_html}'
        '</div>'
        '</div>'
    )
    if mode == "brand":
        st.markdown(brand_html, unsafe_allow_html=True)
        return

    ticker_html = ""
    if ticker_items:
        cells = []
        for item in ticker_items:
            if isinstance(item, dict):
                lbl = str(item.get("label", "")).strip()
                b_str = str(item.get("before", "")).strip()
                a_str = str(item.get("after", "")).strip()
                pct_val = item.get("pct", 0.0)
                if not lbl or not b_str:
                    continue
                try:
                    p_num = float(pct_val or 0.0)
                except (TypeError, ValueError):
                    p_num = 0.0
                pct_cls = "up" if p_num > 1e-6 else ("down" if p_num < -1e-6 else "flat")
                pct_txt = f"{p_num:+.1f}%"
                cells.append(
                    '<div class="nbe-market-cell">'
                    f'<span class="nbe-market-lbl">{lbl}</span>'
                    '<span class="nbe-market-val-row">'
                    f'<span class="nbe-mkt-before">{b_str}</span>'
                    '<span class="nbe-mkt-arrow">➔</span>'
                    f'<span class="nbe-market-val">{a_str}</span>'
                    f'<span class="nbe-mkt-pct {pct_cls}">{pct_txt}</span>'
                    '</span>'
                    '</div>'
                )
            elif isinstance(item, (tuple, list)) and len(item) >= 2 and item[1]:
                cells.append(
                    '<div class="nbe-market-cell">'
                    f'<span class="nbe-market-lbl">{item[0]}</span>'
                    f'<span class="nbe-market-val-row"><span class="nbe-market-val">{item[1]}</span></span>'
                    '</div>'
                )
        if cells:
            ticker_html = f'<div class="nbe-market-strip">{"".join(cells)}</div>'

    is_offline = "disconnect" in str(status or "").lower()
    badge_cls = "nbe-status-badge offline" if is_offline else "nbe-status-badge"
    docs_html = (
        f'<a href="{docs_url}" target="_blank" class="nbe-docs-pill" title="Open Project Documentation">Docs ↗</a>'
        if docs_url else ""
    )
    telemetry_html = (
        '<div class="nbe-topbar-right">'
        f'{ticker_html}'
        f'<div class="{badge_cls}"><span class="status-dot"></span>{status}</div>'
        f'{docs_html}'
        '</div>'
    )

    if mode == "telemetry":
        st.markdown(telemetry_html, unsafe_allow_html=True)
        return

    st.markdown(f'<div class="nbe-topbar">{brand_html}{telemetry_html}</div>', unsafe_allow_html=True)


def render_workspace_strip(
    workspace_name: str,
    title: str,
    description: str,
    stats: Optional[list] = None,
    step_index: int = 0,
    steps: Optional[list] = None,
    context_pills: Optional[list] = None,
    show_decorative_chart: bool = True,
    ticker_items: Optional[list] = None,
):
    """
    Render the 3-Zone Balanced Deep-Emerald Hero Deck:
      - Left: Workspace Kicker + Title + Concise Description
      - Center: Frosted-Glass Live Market Cards (USD/EGP, GOLD 24K, GOLD 21K Before -> After)
      - Right: Compact Decorative Financial Column & Trend Chart SVG
    Single-line HTML guarantees zero Markdown code-block risk.
    """
    # Center Frosted-Glass Live FX/Gold Cards
    markets_html = ""
    if ticker_items:
        m_cards = []
        for item in ticker_items:
            if isinstance(item, dict):
                lbl = str(item.get("label", "")).strip()
                b_str = str(item.get("before", "")).strip()
                a_str = str(item.get("after", "")).strip()
                pct_val = item.get("pct", 0.0)
                if not lbl or not b_str:
                    continue
                try:
                    p_num = float(pct_val or 0.0)
                except (TypeError, ValueError):
                    p_num = 0.0
                pct_cls = "up" if p_num > 1e-6 else ("down" if p_num < -1e-6 else "flat")
                pct_txt = f"{p_num:+.1f}%"
                m_cards.append(
                    '<div class="nbe-hero-mkt-card">'
                    f'<span class="nbe-hmkt-lbl">{lbl}</span>'
                    '<span class="nbe-hmkt-row">'
                    f'<span class="nbe-hmkt-before">{b_str}</span>'
                    '<span class="nbe-hmkt-arrow">➔</span>'
                    f'<span class="nbe-hmkt-after">{a_str}</span>'
                    f'<span class="nbe-hmkt-pct {pct_cls}">{pct_txt}</span>'
                    '</span>'
                    '</div>'
                )
        if m_cards:
            markets_html = f'<div class="nbe-hero-markets">{"".join(m_cards)}</div>'

    decorative_chart_svg = (
        '<svg class="nbe-hero-art-svg" viewBox="0 0 340 86" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="nbeBarEm" x1="0" y1="0" x2="0" y2="80" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#6EE7B7" stop-opacity="0.95"/>'
        '<stop offset="100%" stop-color="#10B981" stop-opacity="0.28"/>'
        '</linearGradient>'
        '<linearGradient id="nbeBarGold" x1="0" y1="0" x2="0" y2="80" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#FDE68A" stop-opacity="1.0"/>'
        '<stop offset="100%" stop-color="#F7941D" stop-opacity="0.40"/>'
        '</linearGradient>'
        '<linearGradient id="nbeAreaGlow" x1="0" y1="12" x2="0" y2="78" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#F7941D" stop-opacity="0.26"/>'
        '<stop offset="100%" stop-color="#F7941D" stop-opacity="0.0"/>'
        '</linearGradient>'
        '</defs>'
        '<line x1="8" y1="18" x2="332" y2="18" stroke="rgba(255,255,255,0.12)" stroke-dasharray="4 4"/>'
        '<line x1="8" y1="38" x2="332" y2="38" stroke="rgba(255,255,255,0.12)" stroke-dasharray="4 4"/>'
        '<line x1="8" y1="58" x2="332" y2="58" stroke="rgba(255,255,255,0.12)" stroke-dasharray="4 4"/>'
        '<line x1="8" y1="78" x2="332" y2="78" stroke="rgba(167,243,208,0.30)" stroke-width="1.2"/>'
        '<rect x="16" y="48" width="20" height="30" rx="5" fill="url(#nbeBarEm)" fill-opacity="0.68"/>'
        '<rect x="46" y="36" width="20" height="42" rx="5" fill="url(#nbeBarEm)" fill-opacity="0.80"/>'
        '<rect x="76" y="44" width="20" height="34" rx="5" fill="url(#nbeBarEm)" fill-opacity="0.72"/>'
        '<rect x="106" y="26" width="20" height="52" rx="5" fill="url(#nbeBarEm)" fill-opacity="0.90"/>'
        '<rect x="136" y="34" width="20" height="44" rx="5" fill="url(#nbeBarEm)" fill-opacity="0.82"/>'
        '<rect x="166" y="20" width="20" height="58" rx="5" fill="url(#nbeBarGold)"/>'
        '<rect x="196" y="30" width="20" height="48" rx="5" fill="url(#nbeBarEm)" fill-opacity="0.86"/>'
        '<rect x="226" y="22" width="20" height="56" rx="5" fill="url(#nbeBarEm)" fill-opacity="0.92"/>'
        '<rect x="256" y="14" width="20" height="64" rx="5" fill="url(#nbeBarGold)"/>'
        '<rect x="286" y="26" width="20" height="52" rx="5" fill="url(#nbeBarEm)" fill-opacity="0.84"/>'
        '<rect x="314" y="18" width="16" height="60" rx="5" fill="url(#nbeBarEm)" fill-opacity="0.95"/>'
        '<path d="M26 44C46 34 66 42 86 38C106 34 116 22 146 28C164 31 170 16 176 16C192 16 206 26 236 18C252 14 260 10 266 10C284 10 296 20 322 12V78H26V44Z" fill="url(#nbeAreaGlow)"/>'
        '<path d="M26 44C46 34 66 42 86 38C106 34 116 22 146 28C164 31 170 16 176 16C192 16 206 26 236 18C252 14 260 10 266 10C284 10 296 20 322 12" stroke="#FCD34D" stroke-width="2.3" stroke-linecap="round"/>'
        '<circle cx="116" cy="24" r="3.5" fill="#F7941D" stroke="#FEF3C7" stroke-width="1.3"/>'
        '<circle cx="176" cy="16" r="4" fill="#F7941D" stroke="#FEF3C7" stroke-width="1.4"/>'
        '<circle cx="266" cy="10" r="4.5" fill="#F7941D" stroke="#FFFFFF" stroke-width="1.6"/>'
        '<circle cx="322" cy="12" r="3.5" fill="#A7F3D0" stroke="#FFFFFF" stroke-width="1.3"/>'
        '</svg>'
    )

    right_panel_html = f'<div class="nbe-hero-art-panel">{decorative_chart_svg}</div>' if show_decorative_chart else ""

    deck_html = (
        '<div class="nbe-sculpted-deck">'
        '<div class="nbe-deck-left">'
        f'<div class="nbe-ws-kicker"><span class="nbe-ws-dot"></span>NBE ALM &nbsp;/&nbsp; {workspace_name}</div>'
        f'<div class="nbe-deck-title">{title}</div>'
        f'<div class="nbe-deck-desc">{description}</div>'
        '</div>'
        f'{markets_html}'
        f'{right_panel_html}'
        '</div>'
    )
    st.markdown(deck_html, unsafe_allow_html=True)


def kpi_card(label, value, delta=None, tone="neutral", hint="", formula="", breakdown_rows=None):
    """Render an interactive KPI card with a hover 'View Calculation' pill."""
    arrow = {"good": "▲ ", "bad": "▼ ", "neutral": ""}[tone] if delta else ""
    delta_html = f'<div class="kpi-delta {tone}">{arrow}{delta}</div>' if delta else '<div class="kpi-delta neutral">&nbsp;</div>'
    hint_html = f'<div class="kpi-hint">{hint}</div>' if hint else '<div class="kpi-hint">&nbsp;</div>'

    pill_html = (
        '<span class="kpi-calc-pill">ⓘ<span class="calc-text">View Calculation</span></span>'
        if formula else ""
    )
    wrap_cls = "kpi-card kpi-clickable-wrap" if formula else "kpi-card"

    st.markdown(
        f'<div class="{wrap_cls} {tone}">'
        f'{pill_html}'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{delta_html}{hint_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def tone_for(delta, higher_is_better):
    """Determine card semantic color tone ('good', 'bad', or 'neutral') from delta direction."""
    if higher_is_better is None or delta is None or pd.isna(delta) or abs(delta) < 1e-12:
        return "neutral"
    return "good" if (delta > 0) == bool(higher_is_better) else "bad"


def render_compliance_radar_html(res) -> str:
    """Build a compact 2x2 ALCO Regulatory Compliance Radar (Green / Amber / Red) for LCR, NSFR, ΔEVE & NOP."""
    a = getattr(res, "after", {}) or {}
    k = dict(a) if isinstance(a, dict) else {}
    k_obj = getattr(res, "kpis", None)
    if isinstance(k_obj, dict):
        k.update(k_obj)

    lcr = a.get("CF LCR %", np.nan)
    nsfr = float(k.get("nsfr_scn", 0.0) or 0.0)
    eve_sot = float(k.get("eve_200bp_eq_scn_pct", 0.0) or 0.0)
    nop_eq = float(k.get("nop_eq_scn", 0.0) or 0.0)

    def _lcr_tone(v):
        if v is None or pd.isna(v):
            return "amber", "N/A"
        fv = float(v)
        t = "green" if fv >= 100.0 else ("amber" if fv >= 85.0 else "red")
        return t, f"{fv:,.1f}%"

    def _nsfr_tone(v):
        t = "green" if v >= 100.0 else ("amber" if v >= 90.0 else "red")
        return t, f"{v:,.1f}%"

    def _eve_tone(v):
        t = "green" if v > -12.0 else ("amber" if v > -15.0 else "red")
        return t, f"{v:+.2f}%"

    def _nop_tone(v):
        av = abs(v)
        t = "green" if av <= 10.0 else ("amber" if av <= 20.0 else "red")
        return t, f"{v:+.1f}%"

    items = [
        ("LCR 30d", *_lcr_tone(lcr)),
        ("NSFR", *_nsfr_tone(nsfr)),
        ("ΔEVE +200bp", *_eve_tone(eve_sot)),
        ("NOP / Eq", *_nop_tone(nop_eq)),
    ]
    pills = "".join(
        f'<div class="nbe-radar-pill {tone}">'
        f'<span class="nbe-radar-left"><span class="nbe-radar-dot {tone}"></span>{lbl}</span>'
        f'<span class="nbe-radar-val">{val_s}</span>'
        f'</div>'
        for lbl, tone, val_s in items
    )
    return (
        '<div class="nbe-radar-wrap">'
        '<div class="nbe-radar-hdr"><span>ALCO Compliance Radar</span><span>Basel III · CBE</span></div>'
        f'<div class="nbe-radar-grid">{pills}</div>'
        '</div>'
    )


def risk_badge(level):
    """Return HTML badge for overall risk rating."""
    return f'<span class="risk-badge risk-{level}">OVERALL RISK: {level}</span>'


def active_driver_chips(params):
    """Render pill chips for all non-zero scenario parameters."""
    chips = []
    for k, (label, unit, *_rest, _group) in PARAM_SPECS.items():
        val = float(params.get(k, SCENARIO_DEFAULTS.get(k, 0.0)))
        if abs(val - SCENARIO_DEFAULTS.get(k, 0.0)) > 1e-12:
            chips.append(f'<span class="chip">{label.split(" (")[0]}: {val:+g}{unit}</span>')
    return "".join(chips) or '<span class="chip">Base case - no stress assumptions</span>'


# ----------------------------------------------------------------------------
# Scenario execution & multi-layer caching helpers
# ----------------------------------------------------------------------------
def _items(params):
    return tuple(sorted((k, round(float(v), 10)) for k, v in (params or {}).items()))


@st.cache_data(ttl=_EFFECTIVE_CACHE_TTL, show_spinner=False, max_entries=48)
def _cached_run_scenario_dict(
    _ctx,
    stamp: str,
    params_items: tuple,
    sim_date_str: str,
    hz: int,
    base_key: str,
) -> dict:
    """
    Server-wide shared scenario cache (`@st.cache_data`) so every browser tab, Incognito window,
    and Playwright recording session reuses precomputed scenario outputs in <1ms.
    """
    from fs_engine import build_financial_statements_and_kpis

    params = dict(params_items)
    sim_ts = pd.Timestamp(sim_date_str)
    base_as_of = pd.Timestamp(base_key) if base_key else None

    before, after, detail = apply_prepared(
        _ctx.prep, sim_ts, hz, params, base_as_of=base_as_of
    )
    risk = build_alm_risk_summary(before, after)
    level, reasons = overall_risk_rating(before, after, risk)

    fs_bundle = after.get("_fs_bundle")
    if not fs_bundle:
        fs_bundle = build_financial_statements_and_kpis(
            pos_detail_df=detail,
            params=params,
            before_dict=before,
            after_dict=after,
            horizon_days=hz,
            engine=getattr(_ctx, "engine", None),
            fs_flat_df=getattr(_ctx, "fs_flat", None),
            macro_dict=_ctx.prep.get("macro") if hasattr(_ctx, "prep") and isinstance(_ctx.prep, dict) else None,
            vol_map=_ctx.prep.get("vol_map") if hasattr(_ctx, "prep") and isinstance(_ctx.prep, dict) else None,
            sim_date=sim_ts,
        )

    return {
        "params": params,
        "sim_date": sim_ts,
        "horizon": hz,
        "base_as_of": base_as_of,
        "before": before,
        "after": after,
        "detail": detail,
        "pos_detail": detail,
        "kpis": fs_bundle["fs_kpis"],
        "fs_meta": fs_bundle.get("fs_meta", {}),
        "balance_sheet_df": fs_bundle["balance_sheet_df"],
        "income_statement_df": fs_bundle["income_statement_df"],
        "income_statement_monthly_by_year": fs_bundle.get("income_statement_monthly_by_year", {}),
        "cash_flow_df": fs_bundle.get("cash_flow_df"),
        "comparison": comparison_table(before, after),
        "risk": risk,
        "risk_level": level,
        "risk_reasons": reasons,
        "quality": build_data_quality_checks(
            before, _ctx.positions, _ctx.cashflows, _ctx.market_data, after,
            raw=_ctx.raw, source_notes=_ctx.source_notes,
        ),
        "validation": calculation_validation_table(before, after, detail, params),
        "name": "",
        "type": "",
    }


def clear_scenario_result_cache() -> None:
    """Clear both shared server-wide scenario cache and session-level chart caches."""
    try:
        _cached_run_scenario_dict.clear()
    except Exception:
        pass
    for k in ("_scenario_result_cache", "_dash_artifacts_cache", "_dash_sec02_cache", "_dash_sec03_cache", "_dashboard_tab4_cache"):
        st.session_state.pop(k, None)


def run_scenario(ctx, params, sim_date, horizon_days, base_as_of=None):
    """Execute a complete deterministic scenario backed by server-wide `@st.cache_data`."""
    params = build_scenario_parameters(params)
    sim_ts = pd.Timestamp(sim_date)
    hz = int(horizon_days)
    base_key = str(pd.Timestamp(base_as_of)) if (base_as_of is not None and pd.notna(base_as_of)) else ""
    stamp = str(getattr(ctx, "stamp", ""))

    cached_dict = _cached_run_scenario_dict(
        ctx,
        stamp,
        _items(params),
        str(sim_ts.date()),
        hz,
        base_key,
    )
    return SimpleNamespace(**cached_dict)


def current_session_scenario(ctx):
    """Run the scenario currently configured in Streamlit session_state (cached)."""
    res = run_scenario(
        ctx,
        st.session_state.get("current_params") or {},
        st.session_state.get("current_simulation_date", date.today()),
        st.session_state.get("current_horizon_days", DEFAULT_HORIZON_DAYS),
    )
    res.name = st.session_state.get("current_scenario_name", "Current Session")
    res.type = "Current Scenario"
    return res


def evaluate_saved_scenario(ctx, row):
    """Re-evaluate a saved database scenario row using its historical reference date and horizon (cached)."""
    sim = pd.to_datetime(row.get("simulation_date"), errors="coerce")
    sim = sim if pd.notna(sim) else pd.Timestamp(date.today())
    horizon = int(row.get("horizon_days") or DEFAULT_HORIZON_DAYS)
    base_as_of = row.get("base_as_of_datetime")
    res = run_scenario(ctx, scenario_params_from_row(row), sim, horizon, base_as_of=base_as_of)
    res.name = str(row.get("scenario_name", "Saved scenario"))
    res.type = str(row.get("scenario_type", "SAVED"))
    return res


@st.cache_data(ttl=_EFFECTIVE_CACHE_TTL, show_spinner=False, max_entries=64)
def cached_sensitivity(_prep, stamp, sim, horizon, params_items, key, values):
    return shock_sensitivity(_prep, sim, horizon, dict(params_items), key, list(values))


def _fast_driver_attribution(prep: dict, simulation_date, horizon_days: int, params: dict) -> pd.DataFrame:
    """
    Ultra-fast standalone driver attribution (10x faster than full apply_prepared):
    Runs ONLY the position & cashflow engines per active shock, completely skipping
    the 5-year Financial Statements & 60-month breakdown builder on intermediate drivers.
    """
    from analytics import DRIVER_GROUPS
    from calculations import cashflow_metrics, merge_params, run_position_engine, summarize_positions

    p = merge_params(params)
    sim = pd.Timestamp(simulation_date).normalize()
    hz = max(int(horizon_days), 1)
    q0 = prep.get("q0")
    cf = prep.get("cf")
    cols = ["Driver", "NII Impact", "Total P&L & Value Impact", "LCR %", "Cost of Funds Change (pp)"]
    if q0 is None or q0.empty:
        return pd.DataFrame(columns=cols)

    def _eval_light(par: dict):
        q = run_position_engine(q0, sim, hz, par)
        bef = summarize_positions(q, "Before", hz)
        aft = summarize_positions(q, "After", hz)
        cf_a = cashflow_metrics(cf, q, sim, hz, par, stressed=True)
        d_nii = aft["NII"] - bef["NII"]
        credit = float(q["Credit Cost"].sum()) if not q.empty else 0.0
        reval = float(q["Valuation Effect"].sum()) if not q.empty else 0.0
        mtm = float(q["Investment MTM"].sum()) if not q.empty else 0.0
        pnl_tot = d_nii - credit + reval + mtm
        return bef, aft, cf_a, d_nii, pnl_tot

    base_b, comb_a, comb_cf, comb_dnii, comb_pnl = _eval_light(p)
    neutral = dict(SCENARIO_DEFAULTS)
    rows, sum_nii, sum_tot = [], 0.0, 0.0

    for label, keys in DRIVER_GROUPS.items():
        if all(abs(p.get(k, 0.0) - SCENARIO_DEFAULTS.get(k, 0.0)) < 1e-12 for k in keys):
            continue
        single = dict(neutral)
        single.update({k: p[k] for k in keys})
        _, a_s, cf_s, d_nii, pnl_s = _eval_light(single)
        rows.append([
            label,
            d_nii,
            pnl_s,
            cf_s.get("CF LCR %", np.nan),
            a_s.get("Cost of Funds %", 0.0) - base_b.get("Cost of Funds %", 0.0),
        ])
        sum_nii += d_nii
        sum_tot += pnl_s

    if rows:
        rows.append([
            "Interaction (combined - sum of drivers)",
            comb_dnii - sum_nii,
            comb_pnl - sum_tot,
            np.nan,
            np.nan,
        ])
        rows.append([
            "COMBINED SCENARIO",
            comb_dnii,
            comb_pnl,
            comb_cf.get("CF LCR %", np.nan),
            comb_a.get("Cost of Funds %", 0.0) - base_b.get("Cost of Funds %", 0.0),
        ])
    return pd.DataFrame(rows, columns=cols)


@st.cache_data(ttl=_EFFECTIVE_CACHE_TTL, show_spinner=False, max_entries=64)
def cached_attribution(_prep, stamp, sim, horizon, params_items):
    return _fast_driver_attribution(_prep, sim, horizon, dict(params_items))


def sensitivity(ctx, res, key, values):
    return cached_sensitivity(ctx.prep, ctx.stamp, str(res.sim_date.date()), res.horizon, _items(res.params), key, tuple(values))


def attribution(ctx, res):
    return cached_attribution(ctx.prep, ctx.stamp, str(res.sim_date.date()), res.horizon, _items(res.params))


# ----------------------------------------------------------------------------
# Local / Online AI Executive Scenario Explanation Panel (Zero-Rerun-DB-Spam)
# ----------------------------------------------------------------------------
def _is_ai_error_text(txt: str) -> bool:
    if not txt:
        return True
    s = str(txt).strip()
    return s.startswith((
        "Phi-3 unavailable",
        "Phi-3 explanation unavailable",
        "Phi-3 request",
        "Ollama connection",
        "AI unavailable",
        "AI request",
        "No response",
    ))


def get_cached_ai_run_info(engine, scenario_name: str, force_refresh: bool = False) -> Tuple[Optional[int], Optional[str]]:
    """
    Fetch `(latest_run_id, ai_explanation)` in ONE single SQL JOIN query and cache in session_state
    so viewing/clicking around the dashboard NEVER hits MySQL repeatedly.
    """
    cache = st.session_state.setdefault("_ai_run_lookup_cache", {})
    key = str(scenario_name or "").strip()
    if not force_refresh and key in cache:
        return cache[key]

    run_id, ai_text = None, None
    if engine is not None and key:
        try:
            with engine.connect() as conn:
                row = conn.execute(
                    text("""
                        SELECT sr.run_id, sr.ai_explanation
                        FROM simulation_runs sr
                        JOIN scenarios s ON sr.scenario_id = s.scenario_id
                        WHERE s.scenario_name = :sname
                        ORDER BY sr.run_id DESC LIMIT 1
                    """),
                    {"sname": key},
                ).fetchone()
                if row:
                    run_id = int(row[0]) if row[0] is not None else None
                    raw_exp = str(row[1]).strip() if row[1] else ""
                    if raw_exp and not _is_ai_error_text(raw_exp):
                        ai_text = raw_exp
        except Exception:
            pass

    cache[key] = (run_id, ai_text)
    return run_id, ai_text


def render_ai_scenario_panel(ctx, res, scenario_name, scenario_type, panel_key="scenario", insights=None):
    """
    Render the interactive AI explanation panel with:
      - Zero DB writes on page view (only creates/updates simulation_runs when user clicks Explain/Regenerate)
      - Cached single-JOIN DB lookup (0 SQL queries on reruns)
      - Targeted cache updates (NO nuclear st.cache_data.clear())
    """
    st.markdown('<div class="ai-card">', unsafe_allow_html=True)

    scn_key = str(scenario_name or "").strip()
    run_id, existing_insight = get_cached_ai_run_info(getattr(ctx, "engine", None), scn_key)

    # st.caption(f"Current Run ID: {run_id if run_id is not None else 'Not persisted yet'}")
    st.markdown(f"### AI scenario explanation — {scenario_name}")
    st.caption(f"Scenario: {scenario_name} | Type: {scenario_type} | Date: {res.sim_date:%Y-%m-%d} | Horizon: {res.horizon} days")

    unique_key = f"{panel_key}_{run_id if run_id is not None else scn_key}"
    insight_state_key = f"ai_insight_{unique_key}"
    meta_state_key = f"ai_insight_meta_{unique_key}"

    def _ensure_run_id_in_db() -> Optional[int]:
        """Lazily resolve or create a simulation_runs record ONLY when the user explicitly generates an explanation."""
        nonlocal run_id
        if run_id is not None or ctx.engine is None:
            return run_id
        try:
            with ctx.engine.begin() as conn:
                r_scn = conn.execute(
                    text("SELECT scenario_id FROM scenarios WHERE scenario_name = :sname LIMIT 1"),
                    {"sname": scn_key},
                ).fetchone()
                if r_scn:
                    scen_id = int(r_scn[0])
                else:
                    res_ins = conn.execute(
                        text(
                            "INSERT INTO scenarios (scenario_code, scenario_name, scenario_type, simulation_date, horizon_days) "
                            "VALUES (:scode, :name, :stype, :sdate, :hz)"
                        ),
                        {
                            "scode": f"SCN-{int(time.time())}",
                            "name": scn_key,
                            "stype": str(scenario_type),
                            "sdate": res.sim_date.date(),
                            "hz": int(res.horizon),
                        },
                    )
                    scen_id = int(res_ins.lastrowid)

                res_run = conn.execute(
                    text(
                        "INSERT INTO simulation_runs (scenario_id, simulation_date, horizon_days, run_status) "
                        "VALUES (:sid, :sdate, :hz, 'COMPLETED')"
                    ),
                    {"sid": scen_id, "sdate": res.sim_date.date(), "hz": int(res.horizon)},
                )
                run_id = int(res_run.lastrowid)
        except Exception as db_init_err:
            st.warning(f"Database run_id resolution warning: {db_init_err}")
        return run_id

    def _hard_delete_old_and_save_new(new_explanation: Optional[str] = None) -> Tuple[bool, str]:
        """Wipe old explanation for this scenario in DB and save the new one without clearing global caches."""
        if ctx.engine is None:
            return False, "No active database connection."
        target_rid = _ensure_run_id_in_db()
        try:
            with ctx.engine.begin() as conn:
                conn.execute(
                    text("""
                        UPDATE simulation_runs sr
                        JOIN scenarios s ON sr.scenario_id = s.scenario_id
                        SET sr.ai_explanation = NULL
                        WHERE s.scenario_name = :sname
                    """),
                    {"sname": scn_key},
                )
                if target_rid:
                    conn.execute(
                        text("UPDATE simulation_runs SET ai_explanation = NULL WHERE run_id = :rid"),
                        {"rid": int(target_rid)},
                    )
                if new_explanation and target_rid:
                    conn.execute(
                        text("UPDATE simulation_runs SET ai_explanation = :exp WHERE run_id = :rid"),
                        {"exp": str(new_explanation).strip(), "rid": int(target_rid)},
                    )
            # Targeted cache update only (preserves scenario, attribution, sensitivity & schema caches!)
            ai_cache = st.session_state.setdefault("_ai_run_lookup_cache", {})
            ai_cache[scn_key] = (target_rid, str(new_explanation).strip() if new_explanation else None)
            invalidate_alm_db_cache()
            return True, f"✅ Old explanation wiped & new AI explanation saved (Run ID: {target_rid})."
        except Exception as exc:
            return False, f"Database update error: {exc}"

    session_val = st.session_state.get(insight_state_key)
    if session_val and not _is_ai_error_text(session_val):
        valid_insight = session_val
        last_error = None
    elif session_val and _is_ai_error_text(session_val):
        valid_insight = existing_insight
        last_error = str(session_val)
    else:
        valid_insight = existing_insight
        last_error = None

    # Sync with page_dashboard.py PDF/PPTX exporter key
    st.session_state[f"ai_insight_{panel_key}"] = valid_insight

    def _build_payload():
        return {
            "scenario_name": scenario_name,
            "scenario_type": scenario_type,
            "simulation_date": str(res.sim_date.date()),
            "horizon_days": res.horizon,
            "inputs": res.params,
            "before": {k: v for k, v in res.before.items() if not str(k).startswith(("Macro", "_")) and not isinstance(v, (dict, pd.DataFrame))},
            "after": {k: v for k, v in res.after.items() if not str(k).startswith(("Macro", "_")) and not isinstance(v, (dict, pd.DataFrame))},
            "risk": res.risk.to_dict(orient="records"),
            "overall_risk": res.risk_level,
            "deterministic_insights": insights or [],
        }

    def _trigger_fresh_generation():
        st.session_state.pop(insight_state_key, None)
        st.session_state.pop(f"ai_insight_{panel_key}", None)
        _hard_delete_old_and_save_new(new_explanation=None)

        with st.spinner("Wiping old explanation & generating fresh AI briefing from scratch..."):
            cfg_mode = str(st.session_state.get("ai_provider", AI_PROVIDER)).lower()
            host = st.session_state.get("ollama_host", OLLAMA_HOST)
            model = (
                st.session_state.get("gemini_model", GEMINI_MODEL)
                if cfg_mode == "online"
                else st.session_state.get("ollama_model", OLLAMA_MODEL)
            )
            new_text = ask_ollama(host, model, _build_payload())

            st.session_state[insight_state_key] = new_text
            st.session_state[f"ai_insight_{panel_key}"] = new_text
            st.session_state[meta_state_key] = {"scenario_name": scenario_name, "model": model}

            if not _is_ai_error_text(new_text) and ctx.engine is not None:
                ok, msg = _hard_delete_old_and_save_new(new_explanation=str(new_text))
                if ok:
                    st.session_state[f"ai_db_saved_msg_{unique_key}"] = msg
                else:
                    st.session_state[f"ai_db_err_msg_{unique_key}"] = msg

    if st.session_state.get(f"ai_db_saved_msg_{unique_key}"):
        st.success(st.session_state.pop(f"ai_db_saved_msg_{unique_key}"))
    if st.session_state.get(f"ai_db_err_msg_{unique_key}"):
        st.error(st.session_state.pop(f"ai_db_err_msg_{unique_key}"))

    if not valid_insight:
        if last_error:
            st.warning(last_error)
            st.session_state.pop(insight_state_key, None)
        if st.button("Explain this scenario", type="primary", key=f"ai_explain_{unique_key}"):
            _trigger_fresh_generation()
            st.rerun()
    else:
        if existing_insight and valid_insight == existing_insight:
            ""

        if last_error:
            st.warning(f"Last regeneration attempt failed ({last_error}). Showing previously saved report:")

        st.markdown(_format_ai_briefing_html(valid_insight), unsafe_allow_html=True)
        meta = st.session_state.get(meta_state_key, {})
        st.caption(f"Explained scenario: {meta.get('scenario_name', scenario_name)} | Model: {meta.get('model', OLLAMA_MODEL)}")

        if st.button("Regenerate & Save AI Explanation", type="primary", key=f"ai_regen_{unique_key}"):
            _trigger_fresh_generation()
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
