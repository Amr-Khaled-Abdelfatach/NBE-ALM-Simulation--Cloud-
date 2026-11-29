# page_documentation.py
"""
NBE ALM Simulation Center — Interactive Documentation-as-Code Portal.
100% Synchronized with live code constants (`config.py`), SQL schema, Official NBE
Product Taxonomy, 100% DB-driven FTP Engine, and the active session scenario.
Matches the NBE Sculpted Emerald & Gold identity with full-width clickable collapsible sections.
"""
import numpy as np
import pandas as pd
import streamlit as st

from analytics import build_product_ftp_profitability
from config import (
    AI_PROVIDER,
    APP_NAME,
    APP_VERSION,
    CALCULATION_ENGINE_VERSION,
    CALCULATION_TOLERANCE,
    CREDIT_COST_BPS_PER_GDP_DROP_PP,
    CREDIT_COST_BPS_PER_UNEMP_PP,
    DAYS_PER_YEAR,
    DEFAULT_HORIZON_DAYS,
    EXCLUDE_MATURED_POSITIONS,
    FLAT_CASHFLOWS_VIEW,
    FLAT_POSITIONS_VIEW,
    GEMINI_MODEL,
    LCR_INFLOW_CAP,
    LCR_WARNING_THRESHOLD,
    LCR_WINDOW_DAYS,
    MACRO_CODES,
    OLLAMA_MODEL,
    PARAM_SPECS,
    RATE_FLOOR,
    REQUIRED_TABLES,
    RISK_COF_MEDIUM_RISE_BPS,
    RISK_LCR_MEDIUM_RELATIVE_DROP_PCT,
    RISK_NII_HIGH_DROP_PCT,
    RISK_NII_MEDIUM_DROP_PCT,
    ROLLOVER_AT_MATURITY,
    UNIFIED_BS_VIEW,
    VALUATION_INSTRUMENTS,
)
from ui_common import (
    current_session_scenario,
    format_large_number,
    kpi_card,
    render_collapsible_section,
    render_section_collapse_footer,
    show_df,
)

# Single source of truth for downloadable requirements.txt
REQUIREMENTS_CONTENT = """# ============================================================================
# National Bank of Egypt (NBE) — ALM Simulation Center
# Python Dependencies (requirements.txt)
# Tested on Python 3.10+ (Windows / Linux / Streamlit Cloud)
# ============================================================================

# --- Core Web UI & Interactive Visualization ---
streamlit>=1.38.0
plotly>=5.20.0

# --- Data Engineering & Quantitative Computation ---
pandas>=2.1.0
numpy>=1.26.0

# --- MySQL Database Connectivity (SQLAlchemy + PyMySQL) ---
SQLAlchemy>=2.0.25
PyMySQL>=1.1.0
cryptography>=42.0.0

# --- HTTP Client (Online Gemini API & Local Ollama Integration) ---
requests>=2.31.0

# --- Executive Excel Workbook Exporter (8 Sheets, 100% Live Formulas) ---
openpyxl>=3.1.2

# --- Board-Ready Reporting (PDF, PowerPoint & Static Chart Rendering) ---
reportlab>=4.1.0
python-pptx>=0.6.23
kaleido==0.2.1
Pillow>=10.2.0

# --- Arabic Text Shaping for PDF Exports & Environment Management ---
arabic-reshaper>=3.0.0
python-bidi>=0.4.2
python-dotenv>=1.0.0
"""

DOC_LOCAL_CSS = r"""
<style>
.doc-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin: 6px 0 14px 0;
}
@media (max-width: 960px) {
    .doc-grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
    .doc-grid-3 { grid-template-columns: 1fr; }
}
.doc-feature-card {
    background: linear-gradient(160deg, #FFFFFF 0%, #F7FBF9 100%);
    border: 1px solid #D8E6DF;
    border-top: 3.5px solid #007A3D;
    border-radius: 14px;
    padding: 15px 17px;
    box-shadow: 0 3px 10px rgba(2, 43, 26, 0.04);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
.doc-feature-card:hover {
    transform: translateY(-2px);
    border-top-color: #F7941D;
    box-shadow: 0 8px 20px rgba(0, 91, 45, 0.08);
}
.doc-feature-title {
    font-size: 0.96rem;
    font-weight: 800;
    color: #022B1A;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 7px;
}
.doc-feature-body {
    font-size: 0.83rem;
    color: #3F574B;
    line-height: 1.55;
}
.doc-principle-list {
    display: flex;
    flex-direction: column;
    gap: 9px;
    margin: 6px 0 4px 0;
}
.doc-principle-item {
    display: flex;
    align-items: flex-start;
    gap: 11px;
    padding: 10px 14px;
    background: #F8FBF9;
    border: 1px solid #E1ECE5;
    border-left: 3.5px solid #007A3D;
    border-radius: 10px;
    font-size: 0.86rem;
    color: #1E3A2D;
    line-height: 1.55;
}
.doc-p-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 24px;
    height: 24px;
    border-radius: 50%;
    background: linear-gradient(135deg, #022B1A, #007A3D);
    color: #FCD34D;
    font-size: 0.76rem;
    font-weight: 800;
    flex-shrink: 0;
    margin-top: 1px;
}
.doc-formula-box {
    background: #F4F9F6;
    border: 1px solid #CFE2D7;
    border-left: 4px solid #F7941D;
    border-radius: 10px;
    padding: 11px 15px;
    margin: 7px 0;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 0.83rem;
    color: #0D261B;
    line-height: 1.6;
}
.doc-arch-wrap {
    width: 100%;
    overflow-x: auto;
    padding: 8px 4px;
    background: #FAFDFB;
    border: 1px solid #DDEAE2;
    border-radius: 14px;
    margin: 8px 0 12px 0;
}
.doc-sub-title {
    font-size: 0.98rem;
    font-weight: 800;
    color: #022B1A;
    margin: 10px 0 8px 0;
    padding-bottom: 5px;
    border-bottom: 1.5px solid #E4EFE8;
}
</style>
"""


def _fmt_pct(val, decimals: int = 2) -> str:
    """Safely format a numeric percentage value."""
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):,.{decimals}f}%"


def _fmt_mn(val) -> str:
    """Safely format EGP Million values."""
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):,.1f} M EGP"


def _architecture_svg() -> str:
    """Render a crisp, NBE-branded SVG system architecture diagram ('How the pieces fit')."""
    return (
        '<div class="doc-arch-wrap">'
        '<svg viewBox="0 0 1060 230" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg" style="min-width:760px; display:block;">'
        '<defs>'
        '<marker id="arrG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#005B2D"/>'
        '</marker>'
        '<marker id="arrO" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#F7941D"/>'
        '</marker>'
        '<linearGradient id="gDb" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#022B1A"/><stop offset="100%" stop-color="#005B2D"/>'
        '</linearGradient>'
        '<linearGradient id="gCard" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#FFFFFF"/><stop offset="100%" stop-color="#F2F8F4"/>'
        '</linearGradient>'
        '</defs>'

        # 1. MySQL Cylinder
        '<rect x="16" y="72" width="136" height="86" rx="14" fill="url(#gDb)" stroke="#F7941D" stroke-width="2"/>'
        '<text x="84" y="100" text-anchor="middle" fill="#FCD34D" font-family="Segoe UI, Arial" font-size="13" font-weight="800">MySQL Database</text>'
        '<text x="84" y="120" text-anchor="middle" fill="#EAF5EF" font-family="Segoe UI, Arial" font-size="10.5">8 Tables + 3 Views</text>'
        '<text x="84" y="138" text-anchor="middle" fill="#A7F3D0" font-family="Consolas, monospace" font-size="9.5">nbe_alm_simulation</text>'

        # 2. database.py & scenarios.py
        '<rect x="190" y="34" width="136" height="58" rx="11" fill="url(#gCard)" stroke="#007A3D" stroke-width="1.6"/>'
        '<text x="258" y="59" text-anchor="middle" fill="#022B1A" font-family="Consolas, monospace" font-size="12" font-weight="700">database.py</text>'
        '<text x="258" y="77" text-anchor="middle" fill="#476355" font-family="Segoe UI, Arial" font-size="10">Pooled SQL &amp; Cache</text>'

        '<rect x="190" y="124" width="136" height="58" rx="11" fill="url(#gCard)" stroke="#007A3D" stroke-width="1.6"/>'
        '<text x="258" y="149" text-anchor="middle" fill="#022B1A" font-family="Consolas, monospace" font-size="12" font-weight="700">scenarios.py</text>'
        '<text x="258" y="167" text-anchor="middle" fill="#476355" font-family="Segoe UI, Arial" font-size="10">10 Drivers &amp; AI Client</text>'

        # 3. calculations.py + fs_engine.py
        '<rect x="368" y="68" width="174" height="84" rx="12" fill="#EAF5EF" stroke="#005B2D" stroke-width="2"/>'
        '<text x="455" y="96" text-anchor="middle" fill="#022B1A" font-family="Consolas, monospace" font-size="12" font-weight="800">calculations.py</text>'
        '<text x="455" y="114" text-anchor="middle" fill="#007A3D" font-family="Consolas, monospace" font-size="11.5" font-weight="700">+ fs_engine.py</text>'
        '<text x="455" y="135" text-anchor="middle" fill="#375346" font-family="Segoe UI, Arial" font-size="10">ALM, Benchmarks &amp; 5Y FS</text>'

        # 4. analytics.py
        '<rect x="582" y="74" width="144" height="72" rx="12" fill="url(#gCard)" stroke="#007A3D" stroke-width="1.6"/>'
        '<text x="654" y="100" text-anchor="middle" fill="#022B1A" font-family="Consolas, monospace" font-size="12" font-weight="700">analytics.py</text>'
        '<text x="654" y="118" text-anchor="middle" fill="#476355" font-family="Segoe UI, Arial" font-size="10">FTP, 24 KPIs &amp; Audit</text>'
        '<text x="654" y="133" text-anchor="middle" fill="#476355" font-family="Segoe UI, Arial" font-size="10">8-Sheet Live Excel</text>'

        # 5. Streamlit 4-Page UI
        '<rect x="764" y="74" width="128" height="72" rx="12" fill="url(#gDb)" stroke="#007A3D" stroke-width="1.8"/>'
        '<text x="828" y="101" text-anchor="middle" fill="#FFFFFF" font-family="Segoe UI, Arial" font-size="12" font-weight="800">Streamlit UI</text>'
        '<text x="828" y="119" text-anchor="middle" fill="#A7F3D0" font-family="Segoe UI, Arial" font-size="9.5">7-Sec Lazy Dashboard</text>'
        '<text x="828" y="134" text-anchor="middle" fill="#FCD34D" font-family="Segoe UI, Arial" font-size="9.5">Scenarios · Docs · Sys</text>'

        # 6. Right-side Outputs: reporting.py | AI Engine | DB Persist
        '<rect x="926" y="14" width="122" height="54" rx="10" fill="#FFF8EB" stroke="#F7941D" stroke-width="1.6"/>'
        '<text x="987" y="38" text-anchor="middle" fill="#92400E" font-family="Consolas, monospace" font-size="11" font-weight="700">reporting.py</text>'
        '<text x="987" y="54" text-anchor="middle" fill="#78350F" font-family="Segoe UI, Arial" font-size="9.5">PDF / PPTX / ZIP</text>'

        '<rect x="926" y="83" width="122" height="54" rx="10" fill="#FFF8EB" stroke="#F7941D" stroke-width="1.6"/>'
        '<text x="987" y="106" text-anchor="middle" fill="#92400E" font-family="Segoe UI, Arial" font-size="11" font-weight="800">AI Briefing</text>'
        '<text x="987" y="122" text-anchor="middle" fill="#78350F" font-family="Segoe UI, Arial" font-size="9.5">Gemini / Ollama</text>'

        '<rect x="926" y="152" width="122" height="54" rx="10" fill="#EAF5EF" stroke="#005B2D" stroke-width="1.6"/>'
        '<text x="987" y="175" text-anchor="middle" fill="#022B1A" font-family="Segoe UI, Arial" font-size="10.5" font-weight="800">Persist Results</text>'
        '<text x="987" y="191" text-anchor="middle" fill="#375346" font-family="Segoe UI, Arial" font-size="9.5">Runs &amp; KPI Audit</text>'

        # Connecting Arrows
        '<path d="M152 100 C170 92 174 68 188 63" fill="none" stroke="#005B2D" stroke-width="1.8" marker-end="url(#arrG)"/>'
        '<path d="M152 128 C170 136 174 148 188 152" fill="none" stroke="#005B2D" stroke-width="1.8" marker-end="url(#arrG)"/>'
        '<path d="M326 63 C346 63 350 96 366 100" fill="none" stroke="#005B2D" stroke-width="1.8" marker-end="url(#arrG)"/>'
        '<path d="M326 153 C346 153 350 124 366 120" fill="none" stroke="#005B2D" stroke-width="1.8" marker-end="url(#arrG)"/>'
        '<line x1="542" y1="110" x2="580" y2="110" stroke="#005B2D" stroke-width="1.8" marker-end="url(#arrG)"/>'
        '<line x1="726" y1="110" x2="762" y2="110" stroke="#005B2D" stroke-width="1.8" marker-end="url(#arrG)"/>'
        '<path d="M892 92 C908 82 910 46 924 41" fill="none" stroke="#F7941D" stroke-width="1.8" marker-end="url(#arrO)"/>'
        '<line x1="892" y1="110" x2="924" y2="110" stroke="#F7941D" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arrO)"/>'
        '<path d="M892 128 C908 138 910 174 924 179" fill="none" stroke="#005B2D" stroke-width="1.8" marker-end="url(#arrG)"/>'
        # Return feedback loop from Persist Results -> MySQL
        '<path d="M987 206 L987 220 L84 220 L84 160" fill="none" stroke="#005B2D" stroke-width="1.4" stroke-dasharray="5 4" marker-end="url(#arrG)"/>'
        '</svg>'
        '</div>'
    )


def page_documentation(ctx):
    """Render the complete Documentation-as-Code technical portal using collapsible executive sections."""
    st.markdown(DOC_LOCAL_CSS, unsafe_allow_html=True)

    res = current_session_scenario(ctx)
    b, a, p = res.before, res.after, res.params
    k = dict(a) if isinstance(a, dict) else {}
    k_obj = getattr(res, "kpis", None)
    if isinstance(k_obj, dict):
        k.update(k_obj)
    meta = getattr(res, "fs_meta", {}) or k.get("fs_meta", {})

    # ------------------------------------------------------------------------
    # Top Live Documentation-as-Code Telemetry Strip (4 KPI Anchors)
    # ------------------------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card(
            "ENGINE VERSION",
            f"v{APP_VERSION}",
            f"Core Engine v{CALCULATION_ENGINE_VERSION}",
            "good",
            f"Active Scenario: {res.name}",
        )
    with c2:
        val_df = getattr(res, "validation", pd.DataFrame())
        n_pass = int((val_df["Status"] == "PASS").sum()) if (val_df is not None and not val_df.empty) else 0
        n_tot = int(len(val_df)) if val_df is not None else 0
        kpi_card(
            "LIVE FORMULA AUDIT",
            f"{n_pass} / {n_tot} PASS",
            f"Tolerance ≤ {CALCULATION_TOLERANCE:g}" if n_pass == n_tot else "Check Failures",
            "good" if n_pass == n_tot else "bad",
            f"Horizon: {res.horizon}d | Base: {DAYS_PER_YEAR:.0f}d",
        )
    with c3:
        kpi_card(
            "MODEL COVERAGE",
            "24 KPIs · 10 Drivers",
            "8 Tables · 3 Views · DB FTP",
            "neutral",
            f"Base Date: {meta.get('base_date_str', 'Latest SQL')}",
        )
    with c4:
        ai_mode = str(st.session_state.get("ai_provider", AI_PROVIDER)).upper()
        ai_mdl = (
            st.session_state.get("gemini_model", GEMINI_MODEL)
            if ai_mode == "ONLINE"
            else st.session_state.get("ollama_model", OLLAMA_MODEL)
        )
        kpi_card(
            "ACTIVE AI ENGINE",
            ai_mode,
            ai_mdl,
            "neutral",
            "Explanation Only (Zero Calc)",
        )

    # ========================================================================
    # SECTION 01: System Overview, Architecture & Design Principles
    # ========================================================================
    if render_collapsible_section(
        "01",
        "System Overview, Architecture & Design Principles",
        "Core capabilities, end-to-end data flow diagram, performance architecture & governance rules.",
        "Architecture",
        state_key="doc_sec_01_overview",
        default_expanded=True,
    ):
        with st.container(border=True):
            st.markdown('<div class="doc-sub-title">What It Does</div>', unsafe_allow_html=True)
            features_html = (
                '<div class="doc-grid-3">'
                '<div class="doc-feature-card">'
                '<div class="doc-feature-title">🎯 Split-Screen Scenario Lab</div>'
                '<div class="doc-feature-body">Configure 10 market, liquidity &amp; macro drivers inside a <code>@st.fragment</code> workspace with an instant 8-KPI + 4-Statement Live Result Preview and multi-scenario comparator.</div>'
                '</div>'
                '<div class="doc-feature-card">'
                '<div class="doc-feature-title">⏱️ Event-Based Repricing Engine</div>'
                '<div class="doc-feature-body">Accrues interest per position over the horizon with stepped repricing dates, maturity rollover, and dynamic SQL benchmark lookup from <code>market_data</code>.</div>'
                '</div>'
                '<div class="doc-feature-card">'
                '<div class="doc-feature-title">🏦 100% DB-Driven FTP &amp; Profitability</div>'
                '<div class="doc-feature-body">Decomposes Total NII into Asset Commercial Margin, Liability Commercial Margin &amp; Treasury Mismatch using <code>products.ftp_rate</code> and SQL benchmarks (zero hardcoded rates).</div>'
                '</div>'
                '<div class="doc-feature-card">'
                '<div class="doc-feature-title">🏛️ Multi-Year Financial Statements</div>'
                '<div class="doc-feature-body">Builds articulated Balance Sheet (<code>BS_CHECK=0.00</code>), IFRS 18 Income Statement (Annual &amp; 12-Month Breakdown), IAS 7 Cash Flows (<code>CF_CHECK=0.00</code>), and 5Y Product Cash Flows.</div>'
                '</div>'
                '<div class="doc-feature-card">'
                '<div class="doc-feature-title">🤖 Dual AI Briefing (Explanation Only)</div>'
                '<div class="doc-feature-body">Supports Online Google Gemini REST API and Offline local Ollama (Phi-3) with single-JOIN DB caching. Python remains the sole source of every financial number.</div>'
                '</div>'
                '<div class="doc-feature-card">'
                '<div class="doc-feature-title">📄 Board-Ready Exports &amp; Lazy Speed</div>'
                '<div class="doc-feature-body">7-section lazy-rendered Executive Dashboard exporting customizable PDF, PowerPoint (PPTX), ZIP bundles (including FTP charts), and an 8-sheet 100% live-formula Excel workbook.</div>'
                '</div>'
                '</div>'
            )
            st.markdown(features_html, unsafe_allow_html=True)

            st.markdown('<div class="doc-sub-title">How the Pieces Fit (System Architecture)</div>', unsafe_allow_html=True)
            st.markdown(_architecture_svg(), unsafe_allow_html=True)

            st.markdown('<div class="doc-sub-title">Core Design Principles</div>', unsafe_allow_html=True)
            principles_html = (
                '<div class="doc-principle-list">'
                '<div class="doc-principle-item"><span class="doc-p-num">1</span><div><strong>100% Database-Driven &amp; Zero Hardcoding:</strong> Every rate, FX/Gold price, benchmark (<code>CBE_BID_CORRIDOR</code>, <code>CBE_ASK_CORRIDOR</code>, <code>BENCH_SOFR</code>), FTP rate (<code>products.ftp_rate</code>), NSFR weight, and Core Deposit ratio comes directly from MySQL.</div></div>'
                '<div class="doc-principle-item"><span class="doc-p-num">2</span><div><strong>Official NBE Core Banking Taxonomy:</strong> Active products and views align with NBE Core Banking <code>LEVEL_17_NAME</code> classifications (<code>CA</code>, <code>CDs</code>, <code>L AND A: Loans/OVDs</code>, <code>Financial Investments: FVOCI/AMC/FVTPL</code>, <code>CBE Reserve</code>, <code>DFB/DTB</code>, <code>Banks AND FIs loans</code>) with 0.00 variance against Audited FY 2025 statements.</div></div>'
                '<div class="doc-principle-item"><span class="doc-p-num">3</span><div><strong>Deterministic Numbers, AI Explanations Only:</strong> Every figure comes from vectorized Python formulas and is 100% reproducible. The AI layer explains results only and never calculates values.</div></div>'
                '<div class="doc-principle-item"><span class="doc-p-num">4</span><div><strong>Lazy Rendering &amp; Fragment Performance:</strong> Collapsed dashboard sections (<code>02–07</code>) defer Plotly chart construction until expanded, while KPI cards, Financial Statements, FTP, and the Scenario Lab run inside isolated <code>@st.fragment</code> blocks.</div></div>'
                '<div class="doc-principle-item"><span class="doc-p-num">5</span><div><strong>Existing Database, No DDL &amp; Graceful Degradation:</strong> Reads from existing MySQL tables &amp; analytical views and writes only simulation runs, results, and AI commentary — continuing cleanly if optional services are offline.</div></div>'
                '</div>'
            )
            st.markdown(principles_html, unsafe_allow_html=True)

        render_section_collapse_footer("doc_sec_01_overview", "Collapse Overview & Architecture")

    # ========================================================================
    # SECTION 02: Complete 24-KPI Formula Catalog & Live Calculation Audit
    # ========================================================================
    if render_collapsible_section(
        "02",
        "Complete 24-KPI Formula Catalog & Live Session Audit",
        "All 3 dashboard KPI switcher groups (24 clickable cards) synced live with current scenario values plus independent PASS/FAIL audit.",
        "24 KPIs · Live",
        state_key="doc_sec_02_kpis",
        default_expanded=False,
    ):
        with st.container(border=True):
            cof_b = float(k.get("cof_fs_base", b.get("Cost of Funds %", 0.0)))
            cof_a = float(k.get("cof_fs_scn", a.get("Cost of Funds %", 0.0)))

            kpi_doc_rows = [
                # Group 1: Profitability & Earnings (8)
                ("Profitability · 01", "NII (Horizon)", "∑ Interest_Assets − ∑ Interest_Liabilities", format_large_number(b.get("NII", 0.0)), format_large_number(a.get("NII", 0.0)), "Stepped repricing accrual over horizon with maturity rollover."),
                ("Profitability · 02", "NIM %", "[NII × (365 / Horizon) ÷ Earning Assets] × 100", _fmt_pct(b.get("NIM %", 0.0)), _fmt_pct(a.get("NIM %", 0.0)), "Earning Assets dynamically exclude `BS_AST_CASH`."),
                ("Profitability · 03", "Yield on Earning Assets %", "(Annualized Interest Income ÷ Avg Earning Assets) × 100", _fmt_pct(k.get("yield_ea_base", 0.0)), _fmt_pct(k.get("yield_ea_scn", 0.0)), "Averages prior fiscal year and current period earning assets."),
                ("Profitability · 04", "Cost of Funds & Spread %", "COF = Interest Exp ÷ Costed Liab | Spread = Yield − COF", f"{cof_b:.2f}% | {k.get('spread_base', 0.0):.2f}%", f"{cof_a:.2f}% | {k.get('spread_scn', 0.0):.2f}%", "Excludes non-interest-bearing accounts (`Rate_Type = Non-Interest`)."),
                ("Profitability · 05", "Total P&L Impact", "ΔNII + FX/Gold Reval + Fair-Value MTM − Macro ECL", "0.00", format_large_number(a.get("PnL Total Impact", 0.0)), "Unified pre-tax earnings & valuation impact proxy."),
                ("Profitability · 06", "Cost-to-Income & Net Profit", "CTI = |G&A| ÷ Operating Income | NP = EBT × (1 − Tax)", f"{k.get('cti_base', 0.0):.2f}% | {_fmt_mn(k.get('base_net_profit_mn', 0.0))}", f"{k.get('cti_scn', 0.0):.2f}% | {_fmt_mn(k.get('scn_net_profit_mn', 0.0))}", "Dynamic effective tax rate from SQL `EFFECTIVE_TAX_RATE`."),
                ("Profitability · 07", "Return on Equity (ROE %)", "(Annualized Net Profit After Tax ÷ Avg Equity) × 100", _fmt_pct(k.get("roe_base", 0.0)), _fmt_pct(k.get("roe_scn", 0.0)), "Uses average of prior year SQL equity and current equity."),
                ("Profitability · 08", "Return on Assets (ROA %)", "(Annualized Net Profit After Tax ÷ Avg Assets) × 100", _fmt_pct(k.get("roa_base", 0.0)), _fmt_pct(k.get("roa_scn", 0.0)), "Uses average of prior year SQL assets and current assets."),
                # Group 2: Liquidity & Funding (8)
                ("Liquidity · 09", f"LCR Proxy ({LCR_WINDOW_DAYS}d Stress)", "HQLA ÷ Max(30d Outflows + Runoff − Min(Inflow, 75% Out), 1)", _fmt_pct(b.get("CF LCR %", np.nan), 1), _fmt_pct(a.get("CF LCR %", np.nan), 1), f"Basel III {int(LCR_INFLOW_CAP*100)}% inflow cap; alert < {LCR_WARNING_THRESHOLD:.0f}%."),
                ("Liquidity · 10", "NSFR Proxy (Basel III %)", "[(Equity + ∑ Bal×ASF_W) ÷ (∑ Bal×RSF_W)] × 100", _fmt_pct(k.get("nsfr_base", 0.0), 1), _fmt_pct(k.get("nsfr_scn", 0.0), 1), "Reads `nsfr_asf_weight` & `nsfr_rsf_weight` from SQL."),
                ("Liquidity · 11", "Liquid Assets / Deposits %", "[∑ Balance(Is_Liquid_Asset=1) ÷ Customer Deposits] × 100", _fmt_pct(k.get("liq_dep_base", 0.0)), _fmt_pct(k.get("liq_dep_scn", 0.0)), "Driven by `products.is_liquid_asset` (Cash, Banks, T-Bills)."),
                ("Liquidity · 12", "CASA Ratio %", "[(Current + Savings Accounts) ÷ Total Deposits] × 100", _fmt_pct(k.get("casa_ratio_base", 0.0)), _fmt_pct(k.get("casa_ratio_scn", 0.0)), "Identified via `Product_Type = 'CA'` / `Product_Family` (`CASA`)."),
                ("Liquidity · 13", "Loan-to-Deposit (LDR %)", "(Stressed Net Loans ÷ Stressed Deposits) × 100", _fmt_pct(b.get("Loan Deposit %", 0.0), 1), _fmt_pct(a.get("Loan Deposit %", 0.0), 1), "Captures loan/deposit growth, deposit run-off & FX shifts."),
                ("Liquidity · 14", "Core Deposits Ratio %", "[∑(Deposit × Core_Deposit_Pct) ÷ Total Deposits] × 100", _fmt_pct(k.get("core_ratio_base", 0.0)), _fmt_pct(k.get("core_ratio_scn", 0.0)), "Driven by behavioral `core_deposit_pct` per product."),
                ("Liquidity · 15", "Volatile Deposits Ratio %", "100% − Core Deposits Ratio %", _fmt_pct(k.get("volatile_ratio_base", 0.0)), _fmt_pct(k.get("volatile_ratio_scn", 0.0)), "Identifies run-off sensitive funding pool."),
                ("Liquidity · 16", "FX Wholesale / Liabilities %", "(Other Borrowings `BS_LIAB_BORROW` ÷ Total Liab) × 100", _fmt_pct(k.get("wsf_liab_base", 0.0)), _fmt_pct(k.get("wsf_liab_scn", 0.0)), "Measures reliance on foreign & local wholesale facilities."),
                # Group 3: Capital, Market & IRRBB Risk (8)
                ("Risk · 17", "EVE (Economic Value of Equity)", "EVE = Equity − (DGAP × Assets × Δr)", _fmt_mn(k.get("eve_base_mn", 0.0)), _fmt_mn(k.get("eve_scn_mn", 0.0)), f"+200bp Basel SOT = {k.get('eve_200bp_eq_scn_pct', 0.0):+.2f}% (Limit −15%)."),
                ("Risk · 18", "Repricing Gap (12M)", "Repricing Assets (RSA) − Repricing Liabilities (RSL)", format_large_number(b.get("Repricing Gap", 0.0)), format_large_number(a.get("Repricing Gap", 0.0)), f"±100bp NII Sensitivity = {k.get('nii_sens_100bp', 0.0):+.2f}%."),
                ("Risk · 19", "Interest Rate Risk (IRRBB)", "DGAP = D_A − (L/A)×D_L | DV01 = −DGAP×A×1bp", f"{k.get('dgap_base', 0.0):+.2f} yrs", f"{k.get('dgap_scn', 0.0):+.2f} yrs", f"RSA/RSL: {k.get('rsa_rsl_scn', 0.0):.1f}% | ±200bp EaR: {k.get('ear_200bp_nii_scn_pct', 0.0):+.1f}%."),
                ("Risk · 20", "Value at Risk (VaR 99% 10D)", "√(VaR_FX² + VaR_Gold² + VaR_IR²) × 2.3263 × √(10/252)", _fmt_mn(k.get("var_total_base_mn", 0.0)), _fmt_mn(k.get("var_total_scn_mn", 0.0)), "Uses annual volatilities stored in SQL `market_data.volatility`."),
                ("Risk · 21", "Equity / Assets %", "(Total Equity ÷ Total Assets) × 100", _fmt_pct(k.get("eq_ast_base", 0.0)), _fmt_pct(k.get("eq_ast_scn", 0.0)), "Includes FVOCI reserve MTM and stressed net profit."),
                ("Risk · 22", "Net Open FX Pos / Equity %", "[(FCY Assets − FCY Liabilities) ÷ Total Equity] × 100", f"{k.get('nop_eq_base', 0.0):+.2f}%", f"{k.get('nop_eq_scn', 0.0):+.2f}%", "Aggregates all `Valuation_Basis = 'FX'` positions."),
                ("Risk · 23", "Sovereign Debt / Assets %", "[(FVOCI + Amortised Cost Securities) ÷ Total Assets] × 100", _fmt_pct(k.get("sov_ast_base", 0.0)), _fmt_pct(k.get("sov_ast_scn", 0.0)), "Tracks `BS_AST_FVOCI` + `BS_AST_AMORT` concentration."),
                ("Risk · 24", "Contingent (Off-BS) / Equity %", "(Contingent LGs & LCs ÷ Total Equity) × 100", _fmt_pct(k.get("off_eq_base", 0.0), 1), _fmt_pct(k.get("off_eq_scn", 0.0), 1), "Tracks `BS_OFF_CONTINGENT` exposure to capital base."),
            ]

            show_df(
                pd.DataFrame(
                    kpi_doc_rows,
                    columns=["Dashboard Group", "KPI Metric", "Master Formula", "Live Base", "Live Scenario", "Data-Driven Rule"],
                ),
                height=560,
            )

            st.markdown('<div class="doc-sub-title">Independent Self-Checking Validation Table (Live)</div>', unsafe_allow_html=True)
            if val_df is not None and not val_df.empty:
                show_df(val_df, height=300)

        render_section_collapse_footer("doc_sec_02_kpis", "Collapse KPI Formula Catalog")

    # ========================================================================
    # SECTION 03: Calculation Engine, DB-Driven FTP & 10 Scenario Drivers
    # ========================================================================
    if render_collapsible_section(
        "03",
        "Calculation Engine, DB-Driven FTP & 10 Scenario Drivers",
        "Live parameter registry, repricing mechanics, Funds Transfer Pricing (FTP) NII decomposition & risk thresholds.",
        "Engine & FTP",
        state_key="doc_sec_03_engine",
        default_expanded=False,
    ):
        with st.container(border=True):
            db_col_map = {
                "rate_change_pp": "policy_rate_shock_bps (1 pp = 100 bps)",
                "fx_shock_pct": "fx_shock_pct",
                "gold_shock_pct": "gold_shock_pct",
                "wsf_spread_shock_bps": "wsf_spread_shock_bps",
                "deposit_runoff_pct": "deposit_runoff_pct",
                "loan_growth_pct": "loan_growth_pct",
                "deposit_growth_pct": "deposit_growth_pct",
                "inflation_shock_pct": "inflation_shock_pct",
                "unemployment_shock_pct": "unemployment_shock_pct",
                "gdp_shock_pct": "gdp_shock_pct",
            }
            driver_rows = []
            for idx, (key, (label, unit, lo, hi, default, step, group)) in enumerate(PARAM_SPECS.items(), start=1):
                cur_val = float(p.get(key, default))
                driver_rows.append({
                    "#": idx,
                    "Group": group,
                    "Parameter": label,
                    "Engine Key": key,
                    "MySQL Column": db_col_map.get(key, key),
                    "Unit": unit,
                    "Allowed Range": f"[{lo:g}, {hi:g}]",
                    "Step": step,
                    "Active Session": f"{cur_val:+g} {unit}",
                })
            show_df(pd.DataFrame(driver_rows), height=390)

            st.markdown('<div class="doc-sub-title">Core Deterministic Equations (`calculations.py` &amp; `analytics.py`)</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="doc-formula-box">
                <b>1. Stepped Interest Accrual &amp; Rollover</b> (ROLLOVER_AT_MATURITY={ROLLOVER_AT_MATURITY}, EXCLUDE_MATURED={EXCLUDE_MATURED_POSITIONS}, RATE_FLOOR={RATE_FLOOR:.2f}):<br>
                r_after = max(RATE_FLOOR, r_before + Δr_policy + Δr_wsf_spread_if_BS_LIAB_BORROW)<br>
                r_effective = (r_before × Pre_Repricing_Days + r_after × Post_Repricing_Days) ÷ Accrual_Days<br>
                Interest_After = Balance_After × r_effective × (Accrual_Days ÷ {DAYS_PER_YEAR:.0f})
                </div>
                <div class="doc-formula-box">
                <b>2. Balance Scaling &amp; FX/Gold Valuation Revaluation:</b><br>
                Growth_Factor = (1 + Loan_Growth%) for Loans | (1 + Deposit_Growth%) × (1 − Deposit_Runoff%) for Deposits | 1.0 otherwise<br>
                Shock_Factor = (1 + FX_Shock%) if Valuation_Basis='FX' | (1 + Gold_Shock%) if Valuation_Basis='Gold' | 1.0 otherwise<br>
                Balance_After = Balance_Before × Growth_Factor × Shock_Factor<br>
                Valuation_Effect = Sign × Balance_Before × Growth_Factor × (Shock_Factor − 1)
                </div>
                <div class="doc-formula-box">
                <b>3. 100% Database-Driven Funds Transfer Pricing (FTP — Zero Hardcoded Rates):</b><br>
                FTP_Rate_Base = SQL products.ftp_rate (if &gt; 0) else SQL market_data[products.benchmark_code]<br>
                FTP_Rate_Scn  = 0% for Regulatory Reserve (BS_AST_CASH) | max(0, FTP_Rate_Base + Δr_policy × Repricing_Fraction) otherwise<br>
                Asset Commercial Margin = Interest_Assets − FTP_Charge_Assets &nbsp;|&nbsp; Liability Commercial Margin = FTP_Credit_Liab − Interest_Liab<br>
                Treasury Mismatch (ALCO) = FTP_Charge_Assets − FTP_Credit_Liab &nbsp;(absorbs BS_AST_CASH reserve cost)<br>
                <b>Exact Accounting Identity:</b> Asset Commercial Margin + Liability Commercial Margin + Treasury Mismatch ≡ Total NII
                </div>
                <div class="doc-formula-box">
                <b>4. Fair-Value Investment MTM &amp; Macro Credit Cost (ECL):</b><br>
                Investment_MTM = −Modified_Duration × Δr_policy × Balance_After &nbsp;(strictly for Accounting_Class ∈ {{FVOCI, FVTPL}} excl. Gold)<br>
                Credit_Cost_Rate = ({CREDIT_COST_BPS_PER_UNEMP_PP:.0f} bps × max(ΔUnemp_pp, 0) + {CREDIT_COST_BPS_PER_GDP_DROP_PP:.0f} bps × max(−ΔGDP_pp, 0)) ÷ 10,000<br>
                Credit_Cost = Loan_Balance_After × Credit_Cost_Rate × (Horizon_Days ÷ {DAYS_PER_YEAR:.0f})
                </div>
                <div class="doc-formula-box">
                <b>5. Risk Rating Thresholds (`config.py`):</b><br>
                HIGH Risk: LCR &lt; {LCR_WARNING_THRESHOLD:.0f}% &nbsp;|&nbsp; NII Drop ≤ {RISK_NII_HIGH_DROP_PCT:.0f}%<br>
                MEDIUM Risk: NII Drop ≤ {RISK_NII_MEDIUM_DROP_PCT:.0f}% &nbsp;|&nbsp; CoF Rise ≥ +{RISK_COF_MEDIUM_RISE_BPS:.0f} bps &nbsp;|&nbsp; Relative LCR Drop ≤ {RISK_LCR_MEDIUM_RELATIVE_DROP_PCT:.0f}%
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Live FTP Reconciliation Bridge (computed lazily only when Section 03 is expanded)
            macro = ctx.prep.get("macro") if hasattr(ctx, "prep") and isinstance(ctx.prep, dict) else None
            benchmarks = ctx.prep.get("benchmarks") if hasattr(ctx, "prep") and isinstance(ctx.prep, dict) else None
            _, ftp_bridge = build_product_ftp_profitability(
                res.detail, macro=macro, params=res.params, horizon_days=res.horizon, benchmarks=benchmarks
            )
            if ftp_bridge is not None and not ftp_bridge.empty:
                st.markdown('<div class="doc-sub-title">Live FTP → NII Reconciliation Bridge (Active Scenario)</div>', unsafe_allow_html=True)
                show_df(ftp_bridge, height=185)

        render_section_collapse_footer("doc_sec_03_engine", "Collapse Calculation Engine & FTP")

    # ========================================================================
    # SECTION 04: Financial Statements, Accounting Standards & 5Y Forecasting
    # ========================================================================
    if render_collapsible_section(
        "04",
        "Financial Statements, Accounting Rules & Multi-Year Forecasting",
        "Balance Sheet articulation, IFRS 9/18 & IAS 7 compliance, 12-month breakdown, and 5-year P&I cash flow modeling.",
        "FS Engine",
        state_key="doc_sec_04_fs",
        default_expanded=False,
    ):
        with st.container(border=True):
            fs_cards_html = (
                '<div class="doc-grid-3">'
                '<div class="doc-feature-card">'
                '<div class="doc-feature-title">⚖️ Double-Entry Balance Sheet</div>'
                '<div class="doc-feature-body">Automatically resolves Historical (2–3Y), Base, Scenario, and Forecast (1–5Y) periods from <code>financial_statements_flat</code>. Reconciles net settlement flows through <code>BS_AST_OTHER</code> so <code>Assets − (Liab + Equity) = 0.00</code> across every column.</div>'
                '</div>'
                '<div class="doc-feature-card">'
                '<div class="doc-feature-title">📑 IFRS 9 &amp; IFRS 18 Income Statement</div>'
                '<div class="doc-feature-body"><code>FVOCI</code> rate MTM flows strictly to Equity Fair Value Reserve (<code>BS_EQ_FVOCI</code>); <code>FVTPL</code> (Gold/Trading) flows into P&amp;L; <code>AMORTISED_COST</code> is immune to rate MTM. Supports calendar-day weighted 12-month expansion per forecast year.</div>'
                '</div>'
                '<div class="doc-feature-card">'
                '<div class="doc-feature-title">💧 IAS 7 Cash Flow &amp; 5Y P&amp;I Forecast</div>'
                '<div class="doc-feature-body">Indirect Cash Flow Statement reconciles opening &amp; closing Cash + Due from Banks (<code>CF_CHECK = 0.00</code>). Product-level 5Y Cash Flow Forecast aligns Principal with maturity dates &amp; Core Deposit % and reconciles Interest 100% with Income Statement NII.</div>'
                '</div>'
                '</div>'
            )
            st.markdown(fs_cards_html, unsafe_allow_html=True)

            st.markdown('<div class="doc-sub-title">Multi-Year Forecast Growth Model (`fs_engine.py` &amp; Live Excel Formulas)</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <div class="doc-formula-box">
                Macro_Drift = min(24%, max(4%, 13% + 0.40 × ΔInflation + 0.50 × ΔGDP))<br>
                Historical_CAGR_Capped = min(25%, max(−18%, CAGR_2Y))<br>
                Annual_Growth_Step(t) = (0.55 × Historical_CAGR_Capped + 0.45 × Macro_Drift) × (0.92 ^ t)<br>
                Retained_Earnings(t) = Retained_Earnings(t−1) + Net_Profit(t−1)
                </div>
                """,
                unsafe_allow_html=True,
            )

        render_section_collapse_footer("doc_sec_04_fs", "Collapse Financial Statements Methodology")

    # ========================================================================
    # SECTION 05: Database Schema, NBE Product Taxonomy & Codebase Module Map
    # ========================================================================
    if render_collapsible_section(
        "05",
        "Database Schema, Official NBE Taxonomy & Codebase Module Map",
        "MySQL tables, analytical views, Official NBE Core Banking product mapping, and Python module responsibilities.",
        "SQL & Code",
        state_key="doc_sec_05_schema",
        default_expanded=False,
    ):
        with st.container(border=True):
            st.markdown('<div class="doc-sub-title">MySQL Database Objects (8 Base Tables + 3 Analytical Views)</div>', unsafe_allow_html=True)
            val_codes_str = ", ".join(VALUATION_INSTRUMENTS)
            macro_codes_str = ", ".join(f"{mk}: {mv}" for mk, mv in MACRO_CODES.items())

            schema_rows = [
                (FLAT_POSITIONS_VIEW, "SQL View", f"Master position view using ROW_NUMBER() partitioned by instrument_code ({val_codes_str}), 24K/21K Gold purity join, official NBE Product_Family mapping, BS_Line_Code, Accounting_Class, NSFR weights, Core Deposit %, Benchmark_Code, FTP_Rate & Liquidity_Margin."),
                (FLAT_CASHFLOWS_VIEW, "SQL View", "Scheduled cash-flow view converting contractual principal & interest inflows/outflows into EGP across ALM maturity buckets with synced NBE Product_Family mapping."),
                (UNIFIED_BS_VIEW, "SQL View", "Unified Balance Sheet view reconciling active position-level aggregates against audited `financial_statements_flat` (0.00 variance)."),
                ("products", "Base Table", "Official NBE product catalog storing `product_type` (LEVEL_17_NAME), repricing frequency, `nsfr_asf_weight`, `nsfr_rsf_weight`, `is_liquid_asset`, `benchmark_code`, `core_deposit_pct`, `renewal_rate_pct`, `ftp_rate`, and `liquidity_margin`."),
                ("positions", "Base Table", "Active balance sheet & off-balance sheet positions storing `bs_line_code`, `accounting_class`, `gold_purity`, `rate_type`, start/maturity/repricing dates — 100% reconciled to Audited FY 2025 Balance Sheet."),
                ("cash_flows", "Base Table", "Contractual inflow/outflow schedules and `hqla_flag` per position."),
                ("market_data", "Base Table", f"Time-series store for valuation instruments ({val_codes_str}), benchmark rates (`CBE_BID_CORRIDOR`, `CBE_ASK_CORRIDOR`, `CBE_MID_CORRIDOR`, `BENCH_SOFR`, `BENCH_EURIBOR`, `BENCH_SONIA`, `BENCH_TONA`), macro codes ({macro_codes_str}), and `volatility` for VaR."),
                ("financial_statements_flat", "Base Table", "Multi-year historical and baseline Balance Sheet & Income Statement lines in EGP Millions."),
                ("scenarios / simulation_runs / simulation_results", "Audit Tables", "Persists all 10 scenario drivers, run timestamps, KPI/Risk audit outputs, and cached AI explanations."),
            ]
            show_df(pd.DataFrame(schema_rows, columns=["Database Object", "Type", "Architectural Role"]), height=350)

            st.markdown('<div class="doc-sub-title">Official NBE Core Banking Taxonomy (`products.product_type` → `Product_Family`)</div>', unsafe_allow_html=True)
            tax_rows = [
                ("CA", "CASA (Current & Saving)", "Current Non-Interest Bearing (Retail/Corp) & Current Interest Bearing / Savings."),
                ("CDs / Other deposits", "Term Deposits & CDs", "My Country CD (Balady 3Y/5Y), Platinum 3Y, Corporate CDs 3Y/5Y, New Golden CD, Time Deposits."),
                ("L AND A: OVDs / L AND A: Loans", "Retail & Corp Lending", "Corporate Overdrafts, Direct & Syndicated Loans (EBRD/Arabian Fund), Personal/Auto/Mortgage Loans & MasterCard."),
                ("Financial Investments: FVOCI / AMC", "Sovereign Debt", "Egyptian & USD T-Bills (364d), Treasury Notes, Sovereign Eurobonds, Corporate Bonds (FVOCI) & Gov Bonds (AMC)."),
                ("Financial Investments: FVTPL", "Precious Metals", "NBE Gold Bullion Treasury Reserve (24K) valued via `GOLD_24K_EGP`."),
                ("CBE Reserve / DFB / DTB / Repo / Banks AND FIs loans", "Interbank, CBE & Wholesale", "CBE Cash Reserve, Local/Foreign Bank Placements & Borrowings, T-Bills Under REPO, Local Banks & International FI Facilities."),
                ("OFF: Trade Finance AND Other Commitments", "Off-Balance Sheet (LCs & LGs)", "Contingent Liabilities — Import/Export LCs & Local LGs (`BS_OFF_CONTINGENT`)."),
            ]
            show_df(pd.DataFrame(tax_rows, columns=["Official NBE product_type (LEVEL_17)", "ALM Product_Family", "Representative NBE Products"]), height=285)

            st.markdown('<div class="doc-sub-title">Python Application Module Map</div>', unsafe_allow_html=True)
            module_rows = [
                ("app.py / ui.py", "Entry point, cached MySQL context builder, Sticky Interlocking White-to-Emerald S-Curve Top Bar, Hero FX/Gold Deck, Floating Back-to-Top & 4-page router."),
                ("config.py", "Single source of truth for DB settings, 10 scenario drivers (`PARAM_SPECS`), risk thresholds, AI providers, NBE theme palette & auto-enforced Light Theme."),
                ("database.py", "Pooled SQLAlchemy engine (`pool_pre_ping`), versioned single-connection loader, synced NBE taxonomy fallback views, and transactional simulation persistence."),
                ("calculations.py", "Deterministic position repricing engine, `benchmark_rates()` SQL loader, `FTP_Rate` / `Benchmark_Code` propagation, FX/Gold valuation, MTM, ECL, and 30d LCR Proxy."),
                ("fs_engine.py", "Multi-year Balance Sheet, IFRS 18 Income Statement (Annual & 12-Month Breakdown), IAS 7 Cash Flows, and 24-KPI financial ratio builder."),
                ("analytics.py", "100% DB-driven FTP & Product Profitability engine, risk rating, driver attribution, position sensitivity, 5Y P&I Cash Flow forecast & 8-sheet live-formula Excel exporter."),
                ("scenarios.py", "Scenario templates, saved-row deserialization, and dual AI briefing client (Online Gemini REST API & Offline Ollama/Phi-3)."),
                ("reporting.py", "Board-ready PDF (ReportLab with Arabic BiDi shaping), PowerPoint (python-pptx), and ZIP bundle exporter with Kaleido static Plotly charts (incl. FTP charts)."),
                ("ui_common.py", "Shared CSS design system, interactive clickable KPI cards, full-width clickable collapsible sections, emerald switchers, and single-JOIN cached AI panel."),
                ("page_dashboard.py", "7-Section Lazy-Rendered Executive Dashboard: 24 clickable KPI cards (3 switcher tabs), Multi-Year Statements, Earnings/AI, Portfolio Mix, FTP Profitability, Liquidity, Row-by-Row Audit & Report Builder."),
                ("page_scenarios.py", "`@st.fragment` Split-Screen Scenario Lab (10 drivers + 8-KPI & 4-Statement Live Result Preview), Saved Scenarios inspector, and Multi-Scenario comparator."),
                ("page_documentation.py", "This Documentation-as-Code portal synced dynamically with code constants, FTP bridge, SQL taxonomy, and live session results."),
                ("page_system.py", "Database connection manager and Online/Offline AI provider configuration."),
            ]
            show_df(pd.DataFrame(module_rows, columns=["Module", "Responsibility"]), height=440)

        render_section_collapse_footer("doc_sec_05_schema", "Collapse Schema & Module Map")

    # ========================================================================
    # SECTION 06: Installation, Environment Setup & requirements.txt
    # ========================================================================
    if render_collapsible_section(
        "06",
        "Installation, Environment Setup & requirements.txt",
        "Complete Python package manifest, environment variables, startup commands, and governance notes.",
        "Setup · Ops",
        state_key="doc_sec_06_setup",
        default_expanded=False,
    ):
        with st.container(border=True):
            c_left, c_right = st.columns([1.25, 1.0], gap="medium")

            with c_left:
                st.markdown('<div class="doc-sub-title">📦 requirements.txt (Complete Dependencies)</div>', unsafe_allow_html=True)
                st.code(REQUIREMENTS_CONTENT.strip(), language="text")
                st.download_button(
                    label="⬇️ Download requirements.txt",
                    data=REQUIREMENTS_CONTENT.strip() + "\n",
                    file_name="requirements.txt",
                    mime="text/plain",
                    type="primary",
                    use_container_width=True,
                    key="doc_dl_requirements_txt",
                )

            with c_right:
                st.markdown('<div class="doc-sub-title">🚀 Quick Start &amp; Run Commands</div>', unsafe_allow_html=True)
                st.code(
                    "# 1. Create & activate virtual environment\n"
                    "python -m venv .venv\n"
                    ".venv\\Scripts\\activate        # Windows\n"
                    "# source .venv/bin/activate   # macOS / Linux\n\n"
                    "# 2. Install all dependencies\n"
                    "pip install -r requirements.txt\n\n"
                    "# 3. Launch NBE ALM Simulation Center\n"
                    "streamlit run app.py",
                    language="bash",
                )

                st.markdown('<div class="doc-sub-title">🔐 Environment Variables (.env / OS)</div>', unsafe_allow_html=True)
                env_rows = [
                    ("DB_HOST / DB_PORT", "MySQL server host & port (default: localhost:3306)."),
                    ("DB_NAME", "Target MySQL schema name (default: nbe_alm_simulation)."),
                    ("DB_USER / DB_PASSWORD", "Database credentials (also configurable live in Settings)."),
                    ("AI_PROVIDER", "`online` (Google Gemini API) or `offline` (Local Ollama)."),
                    ("GEMINI_API_KEY / GEMINI_MODEL", f"Cloud AI key and model name (default: `{GEMINI_MODEL}`) when AI_PROVIDER=online."),
                    ("OLLAMA_HOST / OLLAMA_MODEL", f"Local Ollama endpoint & model (default: `{OLLAMA_MODEL}`) when offline."),
                ]
                show_df(pd.DataFrame(env_rows, columns=["Variable", "Purpose"]), height=245)

            st.markdown('<div class="doc-sub-title">⚠️ Model Scope &amp; Known Limitations</div>', unsafe_allow_html=True)
            lim_html = (
                '<div class="doc-principle-list">'
                '<div class="doc-principle-item"><span class="doc-p-num">!</span><div><strong>Parallel Yield-Curve Shifts:</strong> Interest rate shocks apply a parallel shift across repricing tenors; non-parallel curve twists/steepeners are planned for a future release.</div></div>'
                '<div class="doc-principle-item"><span class="doc-p-num">!</span><div><strong>Parametric VaR Assumption:</strong> Market VaR (99%, 10-Day) assumes normal return distributions with zero cross-asset correlation across FX, Gold, and FVOCI interest-rate exposures.</div></div>'
                '<div class="doc-principle-item"><span class="doc-p-num">!</span><div><strong>FTP Commercial vs. Regulatory Treatment:</strong> Mandatory CBE Cash Reserve (<code>BS_AST_CASH</code>) carries 0% contractual yield and is routed to <em>Treasury Mismatch (ALCO)</em> rather than commercial product profitability; servicing/operating costs per account are evaluated outside pure NII-based FTP.</div></div>'
                '<div class="doc-principle-item"><span class="doc-p-num">!</span><div><strong>Proxy Regulatory Ratios:</strong> LCR (30d) and NSFR proxies follow Basel III structural logic using SQL product flags/weights and serve ALCO stress-testing decisions alongside official CBE filings.</div></div>'
                '</div>'
            )
            st.markdown(lim_html, unsafe_allow_html=True)

        render_section_collapse_footer("doc_sec_06_setup", "Collapse Installation & Setup")
