# page_dashboard.py
"""
Executive Dashboard: 4-per-row KPI grid (20 KPIs), Dynamic Financial Statements Impact Bar,
Outlined Multi-Year & ML Forecast Statements, Analytics Tabs, and PDF/PPTX/Excel Exporters.
100% Data-Driven: Zero hardcoded rates, IDs, or reporting dates.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import text

from config import *
from calculations import valuation_rates
from analytics import (
    build_5y_product_cashflow_forecast,
    build_full_row_by_row_scenario_table,
    build_product_ftp_profitability,
    export_row_by_row_with_formulas_xlsx,
    exposure_tables,
    liquidity_ladder,
    management_insights,
    pnl_components,
    position_sensitivity,
)
from ui_common import (
    active_driver_chips,
    attribution,
    current_session_scenario,
    evaluate_saved_scenario,
    format_large_number,
    kpi_card,
    render_ai_scenario_panel,
    render_collapsible_section,
    render_emerald_switcher,
    render_section_banner,
    render_section_collapse_footer,
    show_df,
    style_nbe_figure,
    tone_for,
)
try:
    from ui_common import _items as _param_items, get_cached_ai_run_info
except ImportError:
    def _param_items(params):
        return tuple(sorted((k, round(float(v), 10)) for k, v in (params or {}).items()))
    def get_cached_ai_run_info(engine, scenario_name: str, force_refresh: bool = False):
        return None, None
from reporting import (
    REPORTING_AVAILABLE,
    REPORTING_MISSING_ERROR,
    generate_pdf_report,
    generate_pptx_report,
    generate_zip_bundle,
)


def _fmt_delta(value, unit=""):
    """Format numeric variance with explicit +/- sign and unit."""
    if value is None or pd.isna(value) or abs(value) < 1e-12:
        return None
    sign = "+" if value > 0 else "-"
    return f"{sign}{format_large_number(abs(value))}{unit}" if unit == "" else f"{value:+,.2f}{unit}"


@st.dialog("KPI Audit Breakdown", width="large")
def _open_kpi_audit_dialog(kpi_payload):
    """Render an interactive modal dialog showing the master formula and component breakdown for any clicked KPI."""
    label = kpi_payload.get("label") or kpi_payload.get("title") or "KPI Audit"
    val = kpi_payload.get("value") or ""
    subtitle = kpi_payload.get("subtitle") or ""

    st.markdown(
        f'<div style="font-size:1.35rem; font-weight:800; margin-top:2px;">'
        f'{label} — <span style="color:#F7941D;">{val}</span></div>',
        unsafe_allow_html=True,
    )
    if subtitle:
        st.caption(subtitle)

    st.markdown("#### 1️⃣ Mathematical Formula & Step-by-Step Substitution")
    st.info(f"**∑ Master Formula:** `{kpi_payload.get('formula', '')}`")
    if kpi_payload.get("substitution"):
        st.code(kpi_payload["substitution"], language="text")

    st.markdown("#### 2️⃣ Sub-Component Breakdown (Before vs. After vs. Variance)")
    comp_df = kpi_payload.get("components_df")
    if (comp_df is None or comp_df.empty) and kpi_payload.get("rows"):
        comp_df = pd.DataFrame([
            {
                "Sub-Component": r[0],
                "Before (Base)": f"{r[1]:,.2f}" if isinstance(r[1], (int, float)) else str(r[1]),
                "After (Scenario)": f"{r[2]:,.2f}" if isinstance(r[2], (int, float)) else str(r[2]),
                "Variance (Δ)": f"{r[3]:+,.2f}" if isinstance(r[3], (int, float)) else str(r[3]),
            }
            for r in kpi_payload["rows"]
        ])
    if comp_df is not None and not comp_df.empty:
        show_df(comp_df, height=min(360, 45 + len(comp_df) * 36))


@st.fragment
def _kpi_grid(res):
    """Render the 20 executive KPI cards (5 rows x 4 columns) plus the live Financial Statements Impact summary bar."""
    b, a = res.before, res.after
    horizon = max(int(res.horizon), 1)
    ann_factor = 365.0 / horizon

    k = dict(a) if isinstance(a, dict) else {}
    k_obj = getattr(res, "kpis", None)
    if isinstance(k_obj, dict):
        k.update(k_obj)
    elif hasattr(k_obj, "__dict__"):
        k.update(k_obj.__dict__)

    nii_pct = ((a["NII"] - b["NII"]) / abs(b["NII"]) * 100) if b.get("NII") else np.nan
    delta_nii = float(a.get("NII", 0.0) - b.get("NII", 0.0))
    earning_assets_b = float(b.get("Earning Assets", b.get("Loans", 0.0) + b.get("Investments", 0.0)))
    earning_assets_a = float(a.get("Earning Assets", a.get("Loans", 0.0) + a.get("Investments", 0.0)))

    cof_b = float(k.get("cof_fs_base", b.get("Cost of Funds %", 0.0)))
    cof_a = float(k.get("cof_fs_scn", a.get("Cost of Funds %", 0.0)))

    cards_config = [
        # Row 1: Core Earnings, Yield, Cost of Funds & Spread
        {
            "key": "nii",
            "card": ("NII (HORIZON)", format_large_number(a["NII"]), _fmt_delta(delta_nii), tone_for(delta_nii, True), f"{nii_pct:+.1f}% vs base" if pd.notna(nii_pct) else "", "Interest Income − Interest Expense"),
            "dialog": {
                "title": "Net Interest Income (NII)",
                "formula": "NII = Interest Income (Loans + Investments) − Interest Expense (Deposits + Funding)",
                "substitution": f"Base NII = {format_large_number(b['NII'])}\nScenario NII = {format_large_number(a['NII'])}\nΔNII = {format_large_number(delta_nii)}",
                "rows": [
                    ("Interest Income (EGP)", b.get("Interest Income", 0.0), a.get("Interest Income", 0.0), a.get("Interest Income", 0.0) - b.get("Interest Income", 0.0)),
                    ("Interest Expense (EGP)", b.get("Interest Expense", 0.0), a.get("Interest Expense", 0.0), a.get("Interest Expense", 0.0) - b.get("Interest Expense", 0.0)),
                    ("Net Interest Income (EGP)", b["NII"], a["NII"], delta_nii),
                ],
            },
        },
        {
            "key": "nim",
            "card": ("NIM %", f"{a['NIM %']:.2f}%", _fmt_delta((a["NIM %"] - b["NIM %"]) * 100, " bps"), tone_for(a["NIM %"] - b["NIM %"], True), f"Base: {b['NIM %']:.2f}%", "[NII × (365/Horizon)] ÷ Earning Assets"),
            "dialog": {
                "title": "Net Interest Margin (NIM %)",
                "formula": "NIM % = [Annualized NII ÷ Earning Assets (Excl. Non-Earning Cash)] × 100",
                "substitution": f"Base NIM = {b['NIM %']:.2f}% | Scenario NIM = {a['NIM %']:.2f}%",
                "rows": [
                    ("Annualized NII (EGP)", b["NII"] * ann_factor, a["NII"] * ann_factor, delta_nii * ann_factor),
                    ("Earning Assets (EGP)", earning_assets_b, earning_assets_a, earning_assets_a - earning_assets_b),
                    ("NIM (%)", b["NIM %"], a["NIM %"], a["NIM %"] - b["NIM %"]),
                ],
            },
        },
        {
            "key": "yield_ea",
            "card": ("YIELD ON EARNING ASSETS", f"{k.get('yield_ea_scn', 0.0):.2f}%", f"{(k.get('yield_ea_scn', 0.0) - k.get('yield_ea_base', 0.0)) * 100:+.1f} bps", tone_for(k.get("yield_ea_scn", 0.0) - k.get("yield_ea_base", 0.0), True), f"Base: {k.get('yield_ea_base', 0.0):.2f}%", "Interest Income ÷ Avg Earning Assets"),
            "dialog": {
                "title": "Yield on Earning Assets (%)",
                "formula": "Yield % = (Annualized Interest Income ÷ Average Earning Assets) × 100",
                "substitution": f"Base = {k.get('yield_ea_base', 0.0):.2f}% | Scenario = {k.get('yield_ea_scn', 0.0):.2f}%",
                "rows": [
                    ("Earning Assets (EGP Mn)", k.get("earning_assets_base_mn", 0.0), k.get("earning_assets_scn_mn", 0.0), k.get("earning_assets_scn_mn", 0.0) - k.get("earning_assets_base_mn", 0.0)),
                    ("Yield (%)", k.get("yield_ea_base", 0.0), k.get("yield_ea_scn", 0.0), k.get("yield_ea_scn", 0.0) - k.get("yield_ea_base", 0.0)),
                ],
            },
        },
        {
            "key": "cof",
            "card": ("COST OF FUNDS & SPREAD", f"{cof_a:.2f}%", f"{(cof_a - cof_b) * 100:+.1f} bps", tone_for(cof_a - cof_b, False), f"Spread: {k.get('spread_scn', 0.0):.2f}% (Base CoF: {cof_b:.2f}%)", "Interest Expense ÷ Costed Liabilities"),
            "dialog": {
                "title": "Cost of Funds (COF %) & Net Interest Spread",
                "formula": "COF % = (Annualized Interest Expense ÷ Costed Liabilities [Excl. Non-Int CA]) × 100\nSpread % = Yield on Earning Assets % − Cost of Funds %",
                "substitution": f"Base COF = {cof_b:.2f}% | Scenario COF = {cof_a:.2f}%\nNet Interest Spread = {k.get('spread_scn', 0.0):.2f}%",
                "rows": [
                    ("Cost of Funds (%)", cof_b, cof_a, cof_a - cof_b),
                    ("Yield on Earning Assets (%)", k.get("yield_ea_base", 0.0), k.get("yield_ea_scn", 0.0), k.get("yield_ea_scn", 0.0) - k.get("yield_ea_base", 0.0)),
                    ("Net Interest Spread (%)", k.get("spread_base", 0.0), k.get("spread_scn", 0.0), k.get("spread_scn", 0.0) - k.get("spread_base", 0.0)),
                ],
            },
        },

        # Row 2: Total P&L Impact, Repricing Gap, ΔEVE / Equity, and Cost-to-Income & Net Profit
        {
            "key": "pnl",
            "card": ("TOTAL P&L IMPACT", format_large_number(a["PnL Total Impact"]), _fmt_delta(a["PnL Total Impact"]), tone_for(a["PnL Total Impact"], True), "ΔNII + FX/Gold + MTM − ECL", "Total Scenario P&L & Valuation Impact"),
            "dialog": {
                "title": "Total P&L & Value Impact",
                "formula": "Total Impact = ΔNII + FX/Gold Revaluation + Fair-Value MTM − Macro Credit Cost",
                "substitution": f"ΔNII = {format_large_number(delta_nii)} | Reval = {format_large_number(a.get('PnL FX Gold Revaluation', 0.0))} | MTM = {format_large_number(a.get('PnL Investment MTM', 0.0))} | Credit = {format_large_number(a.get('PnL Credit Cost', 0.0))}",
                "rows": [
                    ("NII Change (EGP)", 0.0, delta_nii, delta_nii),
                    ("FX & Gold Revaluation (EGP)", 0.0, a.get("PnL FX Gold Revaluation", 0.0), a.get("PnL FX Gold Revaluation", 0.0)),
                    ("Fair-Value Investment MTM (EGP)", 0.0, a.get("PnL Investment MTM", 0.0), a.get("PnL Investment MTM", 0.0)),
                    ("Macro Credit Cost (EGP)", 0.0, a.get("PnL Credit Cost", 0.0), a.get("PnL Credit Cost", 0.0)),
                    ("Total P&L Impact (EGP)", 0.0, a["PnL Total Impact"], a["PnL Total Impact"]),
                ],
            },
        },
        {
            "key": "repricing_gap_card",
            "card": ("REPRICING GAP (12M)", format_large_number(a["Repricing Gap"]), _fmt_delta(a["Repricing Gap"] - b["Repricing Gap"]), "neutral", f"±100bp Sens: {k.get('nii_sens_100bp', 0.0):+.2f}% NII", "RSA − RSL Repricing in Horizon"),
            "dialog": {
                "title": "Repricing Gap & NII Sensitivity per 100bp",
                "formula": "Repricing Gap = Repricing Assets (RSA) − Repricing Liabilities (RSL)\nNII Sensitivity % = (Repricing Gap × 1%) ÷ Base NII",
                "substitution": f"Base Gap = {k.get('rep_gap_base_mn', 0.0):,.1f} M EGP | Scenario Gap = {k.get('rep_gap_scn_mn', 0.0):,.1f} M EGP",
                "rows": [
                    ("Repricing Gap (EGP Mn)", k.get("rep_gap_base_mn", 0.0), k.get("rep_gap_scn_mn", 0.0), k.get("rep_gap_scn_mn", 0.0) - k.get("rep_gap_base_mn", 0.0)),
                    ("±100bp NII Sensitivity (%)", k.get("nii_sens_100bp", 0.0), k.get("nii_sens_100bp", 0.0), 0.0),
                ],
            },
        },
        {
            "key": "fvoci_eve",
            "card": (
                "EVE (ECONOMIC VALUE OF EQUITY)",
                f"{k.get('eve_scn_mn', k.get('total_eq_scn_mn', 0.0))/1e3:,.1f} B",
                f"{k.get('delta_eve_scn_mn', 0.0):+,.1f} M ({k.get('eve_full_eq_pct', 0.0):+.2f}%)",
                tone_for(k.get("delta_eve_scn_mn", 0.0), True),
                f"+200bp SOT: {k.get('eve_200bp_eq_scn_pct', 0.0):+.2f}% (Limit -15%)",
                "EVE = Equity − (DGAP × Assets × Δr)",
            ),
            "dialog": {
                "title": "Economic Value of Equity — Full Banking Book (EVE & Basel III IRRBB)",
                "formula": "ΔEVE = −DGAP × Assets × Δr  |  DGAP = D_Assets − (Liab / Assets) × D_Liabilities  |  EVE = Base Equity + ΔEVE",
                "substitution": (
                    f"Base EVE (Equity) = {k.get('eve_base_mn', 0.0):,.1f} M EGP | Scenario EVE = {k.get('eve_scn_mn', 0.0):,.1f} M EGP\n"
                    f"Scenario ΔEVE = {k.get('delta_eve_scn_mn', 0.0):+,.1f} M ({k.get('eve_full_eq_pct', 0.0):+.2f}% of Equity)\n"
                    f"Basel III +200bp SOT ΔEVE = {k.get('eve_200bp_scn_mn', 0.0):+,.1f} M ({k.get('eve_200bp_eq_scn_pct', 0.0):+.2f}% vs -15% Limit)\n"
                    f"FVOCI Fair-Value MTM Component = {k.get('fvoci_mtm_mn', 0.0):+,.1f} M ({k.get('eve_eq_scn', 0.0):+.2f}% of Equity)"
                ),
                "rows": [
                    ("Economic Value of Equity — EVE (EGP Mn)", k.get("eve_base_mn", 0.0), k.get("eve_scn_mn", 0.0), k.get("delta_eve_scn_mn", 0.0)),
                    ("Basel III +200bp SOT ΔEVE (EGP Mn)", k.get("eve_200bp_base_mn", 0.0), k.get("eve_200bp_scn_mn", 0.0), k.get("eve_200bp_scn_mn", 0.0) - k.get("eve_200bp_base_mn", 0.0)),
                    ("FVOCI Securities MTM (EGP Mn)", 0.0, k.get("fvoci_mtm_mn", 0.0), k.get("fvoci_mtm_mn", 0.0)),
                    ("Asset Modified Duration — D_A (Years)", k.get("dur_assets_base", 0.0), k.get("dur_assets_scn", 0.0), k.get("dur_assets_scn", 0.0) - k.get("dur_assets_base", 0.0)),
                    ("Liability Modified Duration — D_L (Years)", k.get("dur_liab_base", 0.0), k.get("dur_liab_scn", 0.0), k.get("dur_liab_scn", 0.0) - k.get("dur_liab_base", 0.0)),
                    ("Duration Gap — DGAP (Years)", k.get("dgap_base", 0.0), k.get("dgap_scn", 0.0), k.get("dgap_scn", 0.0) - k.get("dgap_base", 0.0)),
                ],
            },
        },
        {
            "key": "cost_to_income",
            "card": ("COST-TO-INCOME & PROFIT", f"{k.get('cti_scn', 0.0):.2f}%", f"ΔNet Profit: {k.get('delta_net_profit_mn', 0.0):+,.1f} M", tone_for(k.get("cti_base", 0.0) - k.get("cti_scn", 0.0), True), f"Net Profit: {k.get('scn_net_profit_mn', 0.0)/1e3:,.2f}B EGP", "|G&A| ÷ Operating Income"),
            "dialog": {
                "title": "Cost-to-Income Ratio & Net Profit After Tax",
                "formula": "CTI % = (|G&A Expenses| ÷ Operating Income) × 100\nΔNet Profit = ΔEBT × (1 − Effective Tax Rate)",
                "substitution": f"Base CTI = {k.get('cti_base', 0.0):.2f}% | Scenario CTI = {k.get('cti_scn', 0.0):.2f}%\nNet Profit = {k.get('scn_net_profit_mn', 0.0):,.1f} M EGP",
                "rows": [
                    ("Operating Income (EGP Mn)", k.get("op_inc_base_mn", 0.0), k.get("op_inc_scn_mn", 0.0), k.get("op_inc_scn_mn", 0.0) - k.get("op_inc_base_mn", 0.0)),
                    ("Cost-to-Income (%)", k.get("cti_base", 0.0), k.get("cti_scn", 0.0), k.get("cti_scn", 0.0) - k.get("cti_base", 0.0)),
                    ("Net Profit After Tax (EGP Mn)", k.get("base_net_profit_mn", 0.0), k.get("scn_net_profit_mn", 0.0), k.get("delta_net_profit_mn", 0.0)),
                ],
            },
        },

        # Row 3: Liquidity Ratios (30d LCR Proxy, Liquid Assets/Deposits, CASA, LDR)
        {
            "key": "lcr",
            "card": ("LCR PROXY (30D STRESS)", "N/A" if pd.isna(a["CF LCR %"]) else f"{a['CF LCR %']:,.1f}%", None if pd.isna(a["CF LCR %"]) or pd.isna(b["CF LCR %"]) else _fmt_delta(a["CF LCR %"] - b["CF LCR %"], " pp"), tone_for(a.get("CF LCR %", 0.0) - b.get("CF LCR %", 0.0), True), f"Base: {b.get('CF LCR %', 0.0):,.1f}%", "HQLA ÷ (30d Outflows − 30d Inflows)"),
            "dialog": {
                "title": "Liquidity Coverage Ratio Proxy (LCR % — 30-Day Window)",
                "formula": "LCR Proxy % = HQLA Stock ÷ Max(30d Outflows + Runoff − 30d Inflows, 1) × 100",
                "substitution": f"HQLA = {format_large_number(a.get('CF HQLA', 0.0))} | 30d Net Outflow = {format_large_number(a.get('LCR Net Outflow', 0.0))} | LCR = {a.get('CF LCR %', 0.0):,.2f}%",
                "rows": [
                    ("HQLA Stock (EGP)", b.get("CF HQLA", 0.0), a.get("CF HQLA", 0.0), a.get("CF HQLA", 0.0) - b.get("CF HQLA", 0.0)),
                    ("30d Gross Outflow + Runoff (EGP)", b.get("LCR Outflow", 0.0), a.get("LCR Outflow", 0.0), a.get("LCR Outflow", 0.0) - b.get("LCR Outflow", 0.0)),
                    ("30d Scheduled Inflows (EGP)", b.get("LCR Inflow", 0.0), a.get("LCR Inflow", 0.0), a.get("LCR Inflow", 0.0) - b.get("LCR Inflow", 0.0)),
                    ("30d Stressed Net Outflow (EGP)", b.get("LCR Net Outflow", 0.0), a.get("LCR Net Outflow", 0.0), a.get("LCR Net Outflow", 0.0) - b.get("LCR Net Outflow", 0.0)),
                    ("LCR Proxy (%)", b.get("CF LCR %", 0.0), a.get("CF LCR %", 0.0), a.get("CF LCR %", 0.0) - b.get("CF LCR %", 0.0)),
                ],
            },
        },
        {
            "key": "liq_assets_dep",
            "card": ("LIQUID ASSETS / DEPOSITS", f"{k.get('liq_dep_scn', 0.0):.2f}%", f"{(k.get('liq_dep_scn', 0.0) - k.get('liq_dep_base', 0.0)):+.2f} pp", tone_for(k.get("liq_dep_scn", 0.0) - k.get("liq_dep_base", 0.0), True), f"Base: {k.get('liq_dep_base', 0.0):.2f}%", "(Cash + Banks + T-Bills) ÷ Deposits"),
            "dialog": {
                "title": "Liquid Assets to Customer Deposits Ratio (%)",
                "formula": "Liquid / Deposits % = [Liquid Assets (Is_Liquid_Asset=1) ÷ Customer Deposits] × 100",
                "substitution": f"Base = {k.get('liq_dep_base', 0.0):.2f}% | Scenario = {k.get('liq_dep_scn', 0.0):.2f}%",
                "rows": [
                    ("Liquid Assets (EGP Mn)", k.get("liq_assets_base_mn", 0.0), k.get("liq_assets_scn_mn", 0.0), k.get("liq_assets_scn_mn", 0.0) - k.get("liq_assets_base_mn", 0.0)),
                    ("Customer Deposits (EGP Mn)", k.get("dep_base_mn", 0.0), k.get("dep_scn_mn", 0.0), k.get("dep_scn_mn", 0.0) - k.get("dep_base_mn", 0.0)),
                ],
            },
        },
        {
            "key": "casa_ratio",
            "card": ("CASA RATIO", f"{k.get('casa_ratio_scn', 0.0):.2f}%", f"{(k.get('casa_ratio_scn', 0.0) - k.get('casa_ratio_base', 0.0)):+.2f} pp", "neutral", f"Base: {k.get('casa_ratio_base', 0.0):.2f}%", "(Current + Savings) ÷ Total Deposits"),
            "dialog": {
                "title": "CASA Ratio (Low-Cost Deposits Share %)",
                "formula": "CASA % = [(Current + Savings Accounts) ÷ Total Customer Deposits] × 100",
                "substitution": f"CASA Deposits = {k.get('casa_dep_scn_mn', 0.0):,.1f} M EGP ({k.get('casa_ratio_scn', 0.0):.2f}%)",
                "rows": [
                    ("CASA Deposits (EGP Mn)", k.get("casa_dep_base_mn", 0.0), k.get("casa_dep_scn_mn", 0.0), k.get("casa_dep_scn_mn", 0.0) - k.get("casa_dep_base_mn", 0.0)),
                    ("CASA Ratio (%)", k.get("casa_ratio_base", 0.0), k.get("casa_ratio_scn", 0.0), k.get("casa_ratio_scn", 0.0) - k.get("casa_ratio_base", 0.0)),
                ],
            },
        },
        {
            "key": "ldr",
            "card": ("LOAN / DEPOSIT (LDR)", f"{a['Loan Deposit %']:.1f}%", _fmt_delta(a["Loan Deposit %"] - b["Loan Deposit %"], " pp"), "neutral", f"Base: {b['Loan Deposit %']:.1f}%", "(Total Loans ÷ Total Deposits) × 100"),
            "dialog": {
                "title": "Loan-to-Deposit Ratio (LDR %)",
                "formula": "LDR % = (Stressed Net Loans ÷ Stressed Customer Deposits) × 100",
                "substitution": f"Base LDR = {b['Loan Deposit %']:.2f}% | Scenario LDR = {a['Loan Deposit %']:.2f}%",
                "rows": [
                    ("Total Loans (EGP)", b["Loans"], a["Loans"], a["Loans"] - b["Loans"]),
                    ("Total Deposits (EGP)", b["Deposits"], a["Deposits"], a["Deposits"] - b["Deposits"]),
                ],
            },
        },

        # Row 4: Return on Equity, Return on Assets, Leverage, and Net Open FX Position
        {
            "key": "roe",
            "card": ("RETURN ON EQUITY (ROE)", f"{k.get('roe_scn', 0.0):.2f}%", f"{(k.get('roe_scn', 0.0) - k.get('roe_base', 0.0)):+.2f} pp", tone_for(k.get("roe_scn", 0.0) - k.get("roe_base", 0.0), True), f"Base: {k.get('roe_base', 0.0):.2f}%", "(Annualized Net Profit ÷ Avg Equity) × 100"),
            "dialog": {
                "title": "Return on Equity (ROE %)",
                "formula": "ROE % = (Annualized Net Profit After Tax ÷ Average Total Equity) × 100",
                "substitution": f"Base ROE = {k.get('roe_base', 0.0):.2f}% | Scenario ROE = {k.get('roe_scn', 0.0):.2f}%",
                "rows": [
                    ("Net Profit After Tax (EGP Mn)", k.get("base_net_profit_mn", 0.0), k.get("scn_net_profit_mn", 0.0), k.get("delta_net_profit_mn", 0.0)),
                    ("Total Equity (EGP Mn)", k.get("total_eq_base_mn", 0.0), k.get("total_eq_scn_mn", 0.0), k.get("total_eq_scn_mn", 0.0) - k.get("total_eq_base_mn", 0.0)),
                ],
            },
        },
        {
            "key": "roa",
            "card": ("RETURN ON ASSETS (ROA)", f"{k.get('roa_scn', 0.0):.2f}%", f"{(k.get('roa_scn', 0.0) - k.get('roa_base', 0.0)):+.2f} pp", tone_for(k.get("roa_scn", 0.0) - k.get("roa_base", 0.0), True), f"Base: {k.get('roa_base', 0.0):.2f}%", "(Annualized Net Profit ÷ Avg Assets) × 100"),
            "dialog": {
                "title": "Return on Assets (ROA %)",
                "formula": "ROA % = (Annualized Net Profit After Tax ÷ Average Total Assets) × 100",
                "substitution": f"Base ROA = {k.get('roa_base', 0.0):.2f}% | Scenario ROA = {k.get('roa_scn', 0.0):.2f}%",
                "rows": [
                    ("Net Profit After Tax (EGP Mn)", k.get("base_net_profit_mn", 0.0), k.get("scn_net_profit_mn", 0.0), k.get("delta_net_profit_mn", 0.0)),
                    ("Total Assets (EGP Mn)", k.get("total_assets_base_mn", 0.0), k.get("total_assets_scn_mn", 0.0), k.get("total_assets_scn_mn", 0.0) - k.get("total_assets_base_mn", 0.0)),
                ],
            },
        },
        {
            "key": "eq_assets",
            "card": ("EQUITY / ASSETS", f"{k.get('eq_ast_scn', 0.0):.2f}%", f"{(k.get('eq_ast_scn', 0.0) - k.get('eq_ast_base', 0.0)):+.2f} pp", tone_for(k.get("eq_ast_scn", 0.0) - k.get("eq_ast_base", 0.0), True), f"Base: {k.get('eq_ast_base', 0.0):.2f}%", "(Total Equity ÷ Total Assets) × 100"),
            "dialog": {
                "title": "Capital Leverage Ratio (Equity / Assets %)",
                "formula": "Equity / Assets % = (Total Equity ÷ Total Assets) × 100",
                "substitution": f"Base = {k.get('eq_ast_base', 0.0):.2f}% | Scenario = {k.get('eq_ast_scn', 0.0):.2f}%",
                "rows": [
                    ("Total Equity (EGP Mn)", k.get("total_eq_base_mn", 0.0), k.get("total_eq_scn_mn", 0.0), k.get("total_eq_scn_mn", 0.0) - k.get("total_eq_base_mn", 0.0)),
                    ("Total Assets (EGP Mn)", k.get("total_assets_base_mn", 0.0), k.get("total_assets_scn_mn", 0.0), k.get("total_assets_scn_mn", 0.0) - k.get("total_assets_base_mn", 0.0)),
                ],
            },
        },
        {
            "key": "nop_equity",
            "card": ("NET OPEN FX POS / EQUITY", f"{k.get('nop_eq_scn', 0.0):+.2f}%", f"{(k.get('nop_eq_scn', 0.0) - k.get('nop_eq_base', 0.0)):+.2f} pp", "neutral", f"NOP: {k.get('nop_scn_mn', 0.0):+,.0f} M EGP", "(FCY Assets − FCY Liab) ÷ Equity"),
            "dialog": {
                "title": "Net Open Foreign Currency Position to Equity (%)",
                "formula": "NOP / Equity % = [(Foreign Currency Assets − Foreign Currency Liabilities) ÷ Total Equity] × 100",
                "substitution": f"Base NOP = {k.get('nop_base_mn', 0.0):+,.1f} M EGP | Scenario NOP = {k.get('nop_scn_mn', 0.0):+,.1f} M EGP",
                "rows": [
                    ("Net Open FX Position (EGP Mn)", k.get("nop_base_mn", 0.0), k.get("nop_scn_mn", 0.0), k.get("nop_scn_mn", 0.0) - k.get("nop_base_mn", 0.0)),
                    ("NOP / Equity (%)", k.get("nop_eq_base", 0.0), k.get("nop_eq_scn", 0.0), k.get("nop_eq_scn", 0.0) - k.get("nop_eq_base", 0.0)),
                ],
            },
        },

        # Row 5: Structural & Regulatory Ratios (NSFR Proxy, Sovereign Concentration, FX Wholesale, Contingent/Equity)
        {
            "key": "nsfr_proxy",
            "card": ("NSFR PROXY (BASEL III)", f"{k.get('nsfr_scn', 0.0):.1f}%", f"{k.get('nsfr_scn', 0.0) - k.get('nsfr_base', 0.0):+.2f} pp", tone_for(k.get("nsfr_scn", 0.0) - 100.0, True), f"Base: {k.get('nsfr_base', 0.0):.1f}% (Min 100%)", "Available Stable Funding ÷ Required Stable Funding"),
            "dialog": {
                "title": "Net Stable Funding Ratio Proxy (NSFR %)",
                "formula": "NSFR % = [ASF (Equity + ∑ Balance × NSFR_ASF_Weight) ÷ RSF (∑ Balance × NSFR_RSF_Weight)] × 100",
                "substitution": f"ASF = {k.get('asf_scn_mn', 0.0):,.0f} M EGP | RSF = {k.get('rsf_scn_mn', 0.0):,.0f} M EGP | NSFR = {k.get('nsfr_scn', 0.0):.2f}%",
                "rows": [
                    ("Available Stable Funding - ASF (EGP Mn)", k.get("asf_base_mn", 0.0), k.get("asf_scn_mn", 0.0), k.get("asf_scn_mn", 0.0) - k.get("asf_base_mn", 0.0)),
                    ("Required Stable Funding - RSF (EGP Mn)", k.get("rsf_base_mn", 0.0), k.get("rsf_scn_mn", 0.0), k.get("rsf_scn_mn", 0.0) - k.get("rsf_base_mn", 0.0)),
                    ("NSFR Proxy (%)", k.get("nsfr_base", 0.0), k.get("nsfr_scn", 0.0), k.get("nsfr_scn", 0.0) - k.get("nsfr_base", 0.0)),
                ],
            },
        },
        {
            "key": "sov_assets",
            "card": ("SOVEREIGN DEBT / ASSETS", f"{k.get('sov_ast_scn', 0.0):.2f}%", f"{k.get('sov_ast_scn', 0.0) - k.get('sov_ast_base', 0.0):+.2f} pp", "neutral", f"Base: {k.get('sov_ast_base', 0.0):.2f}%", "(FVOCI + Amortised Cost Securities) ÷ Total Assets"),
            "dialog": {
                "title": "Sovereign Debt Concentration to Total Assets (%)",
                "formula": "Sovereign / Assets % = [(FVOCI + Amortised Cost Securities) ÷ Total Assets] × 100",
                "substitution": f"Base = {k.get('sov_ast_base', 0.0):.2f}% | Scenario = {k.get('sov_ast_scn', 0.0):.2f}%",
                "rows": [
                    ("Sovereign / Assets (%)", k.get("sov_ast_base", 0.0), k.get("sov_ast_scn", 0.0), k.get("sov_ast_scn", 0.0) - k.get("sov_ast_base", 0.0)),
                ],
            },
        },
        {
            "key": "fx_wsf_liab",
            "card": ("FX WHOLESALE / LIAB", f"{k.get('wsf_liab_scn', 0.0):.2f}%", f"{k.get('wsf_liab_scn', 0.0) - k.get('wsf_liab_base', 0.0):+.2f} pp", tone_for(k.get("wsf_liab_base", 0.0) - k.get("wsf_liab_scn", 0.0), True), f"Base: {k.get('wsf_liab_base', 0.0):.2f}%", "Other Borrowings ÷ Total Liabilities"),
            "dialog": {
                "title": "FX Wholesale Funding to Total Liabilities (%)",
                "formula": "FX Wholesale / Liabilities % = (Other Borrowings ÷ Total Liabilities) × 100",
                "substitution": f"Base = {k.get('wsf_liab_base', 0.0):.2f}% | Scenario = {k.get('wsf_liab_scn', 0.0):.2f}%",
                "rows": [
                    ("Other Borrowings (EGP Mn)", k.get("borrow_base_mn", 0.0), k.get("borrow_scn_mn", 0.0), k.get("borrow_scn_mn", 0.0) - k.get("borrow_base_mn", 0.0)),
                    ("Total Liabilities (EGP Mn)", k.get("total_liab_base_mn", 0.0), k.get("total_liab_scn_mn", 0.0), k.get("total_liab_scn_mn", 0.0) - k.get("total_liab_base_mn", 0.0)),
                ],
            },
        },
        {
            "key": "off_bs_eq",
            "card": ("CONTINGENT (OFF-BS) / EQUITY", f"{k.get('off_eq_scn', 0.0):.1f}%", f"{k.get('off_eq_scn', 0.0) - k.get('off_eq_base', 0.0):+.1f} pp", "neutral", f"Credit Cost: {a.get('Credit Cost Rate (%)', 0.0)*100:.0f} bps", "Contingent LGs & LCs ÷ Total Equity"),
            "dialog": {
                "title": "Off-Balance Sheet Exposure to Equity (%) & Macro Credit Cost",
                "formula": "Off-BS / Equity % = (Contingent Liabilities ÷ Total Equity) × 100",
                "substitution": f"Base = {k.get('off_eq_base', 0.0):.1f}% | Scenario = {k.get('off_eq_scn', 0.0):.1f}%",
                "rows": [
                    ("Off-BS / Equity (%)", k.get("off_eq_base", 0.0), k.get("off_eq_scn", 0.0), k.get("off_eq_scn", 0.0) - k.get("off_eq_base", 0.0)),
                ],
            },
        },

        # Row 6: Market & Structural Risk Suite (VaR, Core Ratio, Volatile Ratio, Interest Rate Risk IRRBB)
        {
            "key": "var_99_10d",
            "card": (
                "VALUE AT RISK (VaR 99% 10D)",
                f"{k.get('var_total_scn_mn', 0.0):,.0f} M",
                f"{k.get('var_total_scn_mn', 0.0) - k.get('var_total_base_mn', 0.0):+,.0f} M EGP",
                tone_for(k.get("var_total_base_mn", 0.0) - k.get("var_total_scn_mn", 0.0), True),
                f"{k.get('var_eq_scn', 0.0):.2f}% of Equity (Base: {k.get('var_eq_base', 0.0):.2f}%)",
                "√(VaR_FX² + VaR_Gold² + VaR_IR²) at 99%, 10d",
            ),
            "dialog": {
                "title": "Value at Risk — Parametric Market VaR (99% Confidence, 10-Day Basel Horizon)",
                "formula": "VaR_Total = √(VaR_FX² + VaR_Gold² + VaR_IR²)  |  VaR_i = |Exposure_i| × σ_i × 2.3263 × √(10/252)",
                "substitution": (
                    f"SQL Annual Volatilities: FX σ={k.get('vol_fx_used', 0.08)*100:.1f}% | Gold σ={k.get('vol_gold_used', 0.18)*100:.1f}% | IR σ={k.get('vol_ir_used', 0.03)*100:.1f}%\n"
                    f"Base VaR = {k.get('var_total_base_mn', 0.0):,.1f} M ({k.get('var_eq_base', 0.0):.2f}% Equity) | Scenario VaR = {k.get('var_total_scn_mn', 0.0):,.1f} M ({k.get('var_eq_scn', 0.0):.2f}% Equity)"
                ),
                "rows": [
                    ("FX VaR — 99% 10D (EGP Mn)", k.get("var_fx_base_mn", 0.0), k.get("var_fx_scn_mn", 0.0), k.get("var_fx_scn_mn", 0.0) - k.get("var_fx_base_mn", 0.0)),
                    ("Gold VaR — 99% 10D (EGP Mn)", k.get("var_gold_base_mn", 0.0), k.get("var_gold_scn_mn", 0.0), k.get("var_gold_scn_mn", 0.0) - k.get("var_gold_base_mn", 0.0)),
                    ("Interest Rate (FVOCI) VaR — 99% 10D (EGP Mn)", k.get("var_ir_base_mn", 0.0), k.get("var_ir_scn_mn", 0.0), k.get("var_ir_scn_mn", 0.0) - k.get("var_ir_base_mn", 0.0)),
                    ("Total Diversified VaR (EGP Mn)", k.get("var_total_base_mn", 0.0), k.get("var_total_scn_mn", 0.0), k.get("var_total_scn_mn", 0.0) - k.get("var_total_base_mn", 0.0)),
                    ("VaR % of Total Equity (%)", k.get("var_eq_base", 0.0), k.get("var_eq_scn", 0.0), k.get("var_eq_scn", 0.0) - k.get("var_eq_base", 0.0)),
                ],
            },
        },
        {
            "key": "core_ratio",
            "card": (
                "CORE DEPOSITS RATIO",
                f"{k.get('core_ratio_scn', 0.0):.2f}%",
                f"{k.get('core_ratio_scn', 0.0) - k.get('core_ratio_base', 0.0):+.2f} pp",
                tone_for(k.get("core_ratio_scn", 0.0) - k.get("core_ratio_base", 0.0), True),
                f"Core Funding: {k.get('core_funding_ratio_scn', 0.0):.1f}% ({k.get('core_dep_scn_mn', 0.0)/1e3:,.1f}B)",
                "∑(Deposit × Core_Deposit_Pct) ÷ Total Deposits",
            ),
            "dialog": {
                "title": "Core Deposits & Core Funding Stability Ratios (%)",
                "formula": "Core Deposits Ratio % = [∑(Deposit Balance × SQL core_deposit_pct) ÷ Total Customer Deposits] × 100",
                "substitution": (
                    f"Core Deposits = {k.get('core_dep_scn_mn', 0.0):,.1f} M EGP ({k.get('core_ratio_scn', 0.0):.2f}% of Deposits)\n"
                    f"Core Funding (Incl. Wholesale & Interbank) = {k.get('core_funding_ratio_scn', 0.0):.2f}%"
                ),
                "rows": [
                    ("Core Deposits (EGP Mn)", k.get("core_dep_base_mn", 0.0), k.get("core_dep_scn_mn", 0.0), k.get("core_dep_scn_mn", 0.0) - k.get("core_dep_base_mn", 0.0)),
                    ("Core Deposits Ratio (%)", k.get("core_ratio_base", 0.0), k.get("core_ratio_scn", 0.0), k.get("core_ratio_scn", 0.0) - k.get("core_ratio_base", 0.0)),
                    ("Core Funding / Total Funding (%)", k.get("core_funding_ratio_base", 0.0), k.get("core_funding_ratio_scn", 0.0), k.get("core_funding_ratio_scn", 0.0) - k.get("core_funding_ratio_base", 0.0)),
                ],
            },
        },
        {
            "key": "volatile_ratio",
            "card": (
                "VOLATILE DEPOSITS RATIO",
                f"{k.get('volatile_ratio_scn', 0.0):.2f}%",
                f"{k.get('volatile_ratio_scn', 0.0) - k.get('volatile_ratio_base', 0.0):+.2f} pp",
                tone_for(k.get("volatile_ratio_base", 0.0) - k.get("volatile_ratio_scn", 0.0), True),
                f"Volatile Funding: {k.get('volatile_funding_ratio_scn', 0.0):.1f}% ({k.get('volatile_dep_scn_mn', 0.0)/1e3:,.1f}B)",
                "100% − Core Deposits Ratio (Run-off Sensitive)",
            ),
            "dialog": {
                "title": "Volatile Deposits & Funding Dependency Ratios (%)",
                "formula": "Volatile Deposits Ratio % = [∑(Deposit Balance × (1 − core_deposit_pct)) ÷ Total Deposits] × 100",
                "substitution": (
                    f"Volatile Deposits = {k.get('volatile_dep_scn_mn', 0.0):,.1f} M EGP ({k.get('volatile_ratio_scn', 0.0):.2f}% of Deposits)\n"
                    f"Total Volatile Funding (Incl. Interbank, Repo & WSF) = {k.get('volatile_funding_ratio_scn', 0.0):.2f}%"
                ),
                "rows": [
                    ("Volatile Deposits (EGP Mn)", k.get("volatile_dep_base_mn", 0.0), k.get("volatile_dep_scn_mn", 0.0), k.get("volatile_dep_scn_mn", 0.0) - k.get("volatile_dep_base_mn", 0.0)),
                    ("Volatile Deposits Ratio (%)", k.get("volatile_ratio_base", 0.0), k.get("volatile_ratio_scn", 0.0), k.get("volatile_ratio_scn", 0.0) - k.get("volatile_ratio_base", 0.0)),
                    ("Volatile Funding / Total Funding (%)", k.get("volatile_funding_ratio_base", 0.0), k.get("volatile_funding_ratio_scn", 0.0), k.get("volatile_funding_ratio_scn", 0.0) - k.get("volatile_funding_ratio_base", 0.0)),
                ],
            },
        },
        {
            "key": "irrbb_risk",
            "card": (
                "INTEREST RATE RISK (IRRBB)",
                f"{k.get('dgap_scn', 0.0):+.2f} yrs",
                f"DV01: {k.get('dv01_scn_mn', 0.0):+,.1f} M/bp",
                "neutral",
                f"RSA/RSL: {k.get('rsa_rsl_scn', 0.0):.1f}% | ±200bp EaR: {k.get('ear_200bp_nii_scn_pct', 0.0):+.1f}%",
                "DGAP, DV01, RSA/RSL & ±200bp Earnings at Risk",
            ),
            "dialog": {
                "title": "Interest Rate Risk in the Banking Book (IRRBB — Comprehensive Suite)",
                "formula": "DGAP = D_A − (L/A)×D_L  |  DV01 = −DGAP × A × 1bp  |  RSA/RSL = RSA_12M ÷ RSL_12M  |  EaR_200bp = Gap_12M × 2%",
                "substitution": (
                    f"Duration Gap (DGAP) = {k.get('dgap_scn', 0.0):+.3f} yrs (Base: {k.get('dgap_base', 0.0):+.3f} yrs)\n"
                    f"DV01 / PV01 = {k.get('dv01_scn_mn', 0.0):+,.2f} M EGP per +1 bp parallel shift\n"
                    f"RSA / RSL Ratio = {k.get('rsa_rsl_scn', 0.0):.2f}% ({'Asset-Sensitive' if k.get('rsa_rsl_scn', 0.0) >= 100 else 'Liability-Sensitive'})\n"
                    f"±200 bp Earnings at Risk (EaR) = {k.get('ear_200bp_scn_mn', 0.0):+,.1f} M EGP ({k.get('ear_200bp_nii_scn_pct', 0.0):+.2f}% of NII)"
                ),
                "rows": [
                    ("Duration Gap — DGAP (Years)", k.get("dgap_base", 0.0), k.get("dgap_scn", 0.0), k.get("dgap_scn", 0.0) - k.get("dgap_base", 0.0)),
                    ("DV01 / PV01 (EGP Mn per +1bp)", k.get("dv01_base_mn", 0.0), k.get("dv01_scn_mn", 0.0), k.get("dv01_scn_mn", 0.0) - k.get("dv01_base_mn", 0.0)),
                    ("Rate-Sensitive Assets — RSA (EGP Mn)", k.get("rsa_base_mn", 0.0), k.get("rsa_scn_mn", 0.0), k.get("rsa_scn_mn", 0.0) - k.get("rsa_base_mn", 0.0)),
                    ("Rate-Sensitive Liabilities — RSL (EGP Mn)", k.get("rsl_base_mn", 0.0), k.get("rsl_scn_mn", 0.0), k.get("rsl_scn_mn", 0.0) - k.get("rsl_base_mn", 0.0)),
                    ("RSA / RSL Ratio (%)", k.get("rsa_rsl_base", 0.0), k.get("rsa_rsl_scn", 0.0), k.get("rsa_rsl_scn", 0.0) - k.get("rsa_rsl_base", 0.0)),
                    ("±200bp Earnings at Risk — EaR (EGP Mn)", k.get("ear_200bp_base_mn", 0.0), k.get("ear_200bp_scn_mn", 0.0), k.get("ear_200bp_scn_mn", 0.0) - k.get("ear_200bp_base_mn", 0.0)),
                ],
            },
        },
    ]

    kpi_groups = {
        "Profitability & Earnings (8)": {"nii", "nim", "yield_ea", "cof", "pnl", "cost_to_income", "roe", "roa"},
        "Liquidity & Funding (8)": {"lcr", "nsfr_proxy", "liq_assets_dep", "casa_ratio", "ldr", "core_ratio", "volatile_ratio", "fx_wsf_liab"},
        "Capital, Market & IRRBB Risk (8)": {"fvoci_eve", "repricing_gap_card", "irrbb_risk", "var_99_10d", "eq_assets", "nop_equity", "sov_assets", "off_bs_eq"},
    }
    active_kpi_grp = render_emerald_switcher(
        list(kpi_groups.keys()),
        state_key="dash_active_kpi_group",
        container_key="nbe_em_switch_kpi",
    )
    allowed_keys = kpi_groups[active_kpi_grp]
    visible_cards = [c for c in cards_config if c["key"] in allowed_keys]

    for offset in range(0, len(visible_cards), 4):
        cols = st.columns(4)
        for col, item in zip(cols, visible_cards[offset:offset + 4]):
            with col:
                kpi_card(*item["card"])
                if st.button(" ", key=f"btn_audit_{item['key']}", use_container_width=True):
                    d = dict(item.get("dialog", {}))
                    d.setdefault("label", item["card"][0])
                    d.setdefault("value", item["card"][1])
                    d.setdefault("delta", item["card"][2] if len(item["card"]) > 2 else "")
                    _open_kpi_audit_dialog(d)

    # Dynamic Financial Statements Impact Summary Bar (zero hardcoded fallbacks)
    ast_b, ast_s = float(k.get("total_assets_base_mn", 0.0)), float(k.get("total_assets_scn_mn", 0.0))
    liab_b, liab_s = float(k.get("total_liab_base_mn", 0.0)), float(k.get("total_liab_scn_mn", 0.0))
    eq_b, eq_s = float(k.get("total_eq_base_mn", 0.0)), float(k.get("total_eq_scn_mn", 0.0))
    np_b, np_s = float(k.get("base_net_profit_mn", 0.0)), float(k.get("scn_net_profit_mn", 0.0))

    with st.container(border=True):
        st.markdown("**🏛️ ملخص تأثير السيناريو المباشر على القوائم المالية (Financial Statements Impact Summary — EGP Mn)**")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("إجمالي الأصول (Total Assets)", f"{ast_s:,.0f} M", f"{ast_s - ast_b:+,.0f} M EGP")
        s2.metric("إجمالي الالتزامات (Total Liabilities)", f"{liab_s:,.0f} M", f"{liab_s - liab_b:+,.0f} M EGP", delta_color="inverse")
        s3.metric("إجمالي حقوق الملكية (Total Equity)", f"{eq_s:,.0f} M", f"{eq_s - eq_b:+,.0f} M EGP")
        s4.metric("صافي الربح السنوي بعد الضريبة", f"{np_s:,.0f} M", f"{np_s - np_b:+,.0f} M EGP")


def _extract_year_tag(col_str: str, suffix: str) -> str:
    """Dynamically format any period string into institutional financial notation (e.g., 2023A, 2025E, 2026F)."""
    import re
    m = re.search(r"(20\d{2})", str(col_str))
    yr = m.group(1) if m else str(col_str)
    return f"{yr}{suffix}"


def _render_outlined_statement(
    df: pd.DataFrame,
    hist_cols: list,
    base_col: str,
    scn_col: str,
    delta_col: str,
    base_label: str,
    fcst_cols: list,
    show_ml: bool = True,
    expanded_monthly_years: list = None,
    monthly_by_year: dict = None,
    month_cols_by_year: dict = None,
):
    """
    Render responsive, aligned Outlined financial statements using a scrollable HTML table.
    Supports inline 12-month Expand/Collapse columns per forecast year on the Income Statement.
    """
    def _fmt(v):
        return "—" if (v is None or pd.isna(v)) else f"{float(v):,.2f}"

    def _fmtd(v):
        return "—" if (v is None or pd.isna(v)) else f"{float(v):+,.2f}"

    expanded_set = set(expanded_monthly_years or [])
    monthly_by_year = monthly_by_year or {}
    month_cols_by_year = month_cols_by_year or {}

    # Pre-index monthly DataFrames by line code for O(1) lookup
    monthly_lookup = {}
    for fc in fcst_cols:
        if show_ml and fc in expanded_set and fc in monthly_by_year:
            monthly_lookup[fc] = monthly_by_year[fc].set_index("code")

    # Calculate total numeric columns to size horizontal scroll container accurately
    n_expanded_m_cols = sum(
        len(month_cols_by_year.get(fc, []))
        for fc in fcst_cols
        if show_ml and fc in monthly_lookup
    )
    n_num_cols = len(hist_cols) + 3 + (len(fcst_cols) if show_ml else 0) + n_expanded_m_cols
    table_min_w = 220 + (n_num_cols * 108)

    th_num_style = (
        "text-align:right; font-size:0.81rem; font-family:monospace; "
        "padding:9px 10px; white-space:nowrap; min-width:104px;"
    )
    th_month_style = (
        "text-align:right; font-size:0.75rem; font-family:monospace; "
        "padding:8px 8px; white-space:nowrap; min-width:92px; "
        "background:#0E6F3C; color:#D1FAE5; border-left:1px solid rgba(255,255,255,0.12);"
    )
    td_num_style = (
        "text-align:right; font-family:monospace; font-size:0.83rem; "
        "padding:7px 10px; white-space:nowrap;"
    )
    td_month_style = (
        "text-align:right; font-family:monospace; font-size:0.78rem; "
        "padding:6px 8px; white-space:nowrap; color:#1E4D36; "
        "background:rgba(0,122,61,0.03); border-left:1px dashed #D8E8DF;"
    )

    hist_hdr_html = "".join(
        f'<th style="{th_num_style}">{_extract_year_tag(hc, "A")}</th>'
        for hc in hist_cols
    )

    fcst_hdr_parts = []
    if show_ml:
        for fc in fcst_cols:
            if fc in monthly_lookup:
                for m_lbl in month_cols_by_year.get(fc, []):
                    fcst_hdr_parts.append(f'<th style="{th_month_style}">{m_lbl}</th>')
                fcst_hdr_parts.append(
                    f'<th style="{th_num_style} color:#86EFAC; background:#004622; border-left:2px solid #86EFAC;">'
                    f'▾ {_extract_year_tag(fc, "F")} Total</th>'
                )
            else:
                icon_hint = "▸ " if fc in monthly_by_year else ""
                fcst_hdr_parts.append(
                    f'<th style="{th_num_style} color:#86EFAC;">{icon_hint}{_extract_year_tag(fc, "F")}</th>'
                )
    ml_hdr_html = "".join(fcst_hdr_parts)

    for sec in df["section"].unique():
        sec_df = df[df["section"] == sec]
        with st.container(border=True):
            thead_html = (
                '<thead><tr style="background:#005B2D; color:#FFFFFF;">'
                f'<th style="text-align:left; padding:9px 12px; min-width:220px; font-size:0.86rem; border-top-left-radius:8px;">📂 {sec}</th>'
                f'{hist_hdr_html}'
                f'<th style="{th_num_style} color:#FDE68A;">{base_label}</th>'
                f'<th style="{th_num_style} color:#F7941D;">Scenario</th>'
                f'<th style="{th_num_style}">Delta (Δ)</th>'
                f'{ml_hdr_html}'
                '</tr></thead>'
            )

            rows_html = []
            for _, r in sec_df.iterrows():
                code = str(r.get("code", ""))
                src = str(r.get("source", ""))
                is_tot = (
                    any(t in code for t in (
                        "TOT", "CHECK", "NII", "EBT", "NET_PROFIT",
                        "OP_PROFIT", "PBFIT", "NET_INVESTING", "NET_FINANCING",
                        "CF_NET_", "CF_CLOSE_CASH",
                    ))
                    or src in ("TOTAL", "SUBTOTAL", "CHECK")
                )
                d_val = float(r.get(delta_col, 0.0) or 0.0)
                d_col = "#007A3D" if d_val > 1e-4 else ("#C0392B" if d_val < -1e-4 else "#64748B")

                tr_style = (
                    "background:#EAF5EF; font-weight:800; color:#005B2D; border-top:1.5px solid #BFE0CC; border-bottom:1.5px solid #BFE0CC;"
                    if is_tot
                    else "border-bottom:1px solid #EDF2EF;"
                )
                lbl_border = "border-left:4px solid #007A3D;" if is_tot else ""

                hist_cells = "".join(
                    f'<td style="{td_num_style}">{_fmt(r.get(hc))}</td>'
                    for hc in hist_cols
                )

                ml_cell_parts = []
                if show_ml:
                    for fc in fcst_cols:
                        if fc in monthly_lookup and code in monthly_lookup[fc].index:
                            m_row = monthly_lookup[fc].loc[code]
                            for m_lbl in month_cols_by_year.get(fc, []):
                                ml_cell_parts.append(
                                    f'<td style="{td_month_style}">{_fmt(m_row.get(m_lbl))}</td>'
                                )
                            ml_cell_parts.append(
                                f'<td style="{td_num_style} font-weight:750; color:#005B2D; background:rgba(0,122,61,0.09); border-left:2px solid #86EFAC;">'
                                f'{_fmt(r.get(fc))}</td>'
                            )
                        else:
                            ml_cell_parts.append(
                                f'<td style="{td_num_style} color:#0F5132; background:rgba(0,122,61,0.04);">{_fmt(r.get(fc))}</td>'
                            )
                ml_cells = "".join(ml_cell_parts)

                row_str = (
                    f'<tr style="{tr_style}">'
                    f'<td style="text-align:left; padding:7px 12px; min-width:220px; {lbl_border}">'
                    f'<div style="font-size:0.86rem; line-height:1.35;">{r["name_ar"]}</div>'
                    f'<div style="font-size:0.72rem; opacity:0.72; font-weight:400;">{r["name_en"]}</div>'
                    f'</td>'
                    f'{hist_cells}'
                    f'<td style="{td_num_style} font-weight:600;">{_fmt(r.get(base_col))}</td>'
                    f'<td style="{td_num_style} font-weight:700; color:#005B2D;">{_fmt(r.get(scn_col))}</td>'
                    f'<td style="{td_num_style} font-weight:700; color:{d_col};">{_fmtd(d_val)}</td>'
                    f'{ml_cells}'
                    '</tr>'
                )
                rows_html.append(row_str)

            table_html = (
                '<div style="width:100%; max-width:100%; overflow-x:auto; -webkit-overflow-scrolling:touch; padding-bottom:4px;">'
                f'<table style="width:100%; min-width:{table_min_w}px; max-width:none !important; border-collapse:collapse; table-layout:auto;">'
                f'{thead_html}'
                f'<tbody>{"".join(rows_html)}</tbody>'
                '</table>'
                '</div>'
            )
            st.markdown(table_html, unsafe_allow_html=True)


@st.fragment
def _render_fs_tab(res):
    """
    Render Financial Statements (Balance Sheet, IFRS 18 Income Statement with Monthly Expand/Collapse,
    and IAS 7 Cash Flow Statement) with flexible Historical (2-3Y) & Forecast (1-5Y) selectors.
    """
    df_bs = getattr(res, "balance_sheet_df", None)
    df_is = getattr(res, "income_statement_df", None)
    df_cf = getattr(res, "cash_flow_df", None)
    is_monthly_by_year = getattr(res, "income_statement_monthly_by_year", {}) or {}

    if df_bs is None or df_is is None:
        st.warning("لم يتم تحميل القوائم المالية بعد.")
        return

    meta = getattr(res, "fs_meta", None) or (getattr(res, "kpis", {}) or {}).get("fs_meta", {})
    month_cols_by_year = meta.get("is_month_cols_by_year", {})

    all_hist_cols = [c for c in meta.get("hist_cols", []) if c in df_bs.columns]
    all_fcst_cols = [c for c in meta.get("fcst_cols", []) if c in df_bs.columns]
    bs_base_col = meta.get("bs_base_col", "2025A")

    if not all_hist_cols or not all_fcst_cols:
        meta_fixed = {"order", "section", "code", "name_ar", "name_en", "Scenario (After)", "Delta (Impact)", bs_base_col}
        dyn_c = [c for c in df_bs.columns if c not in meta_fixed]
        all_hist_cols = [c for c in dyn_c if str(c).endswith("A")]
        all_fcst_cols = [c for c in dyn_c if str(c).endswith("F")]

    base_pt = str(meta.get("is_base_pt", "FY")).upper()
    base_suffix = "A" if base_pt == "FY" and not meta.get("is_interim_base", False) else "E"
    base_lbl = _extract_year_tag(bs_base_col, base_suffix)

    # Smart Controls: Historical Years (2-3Y) | Forecast Horizon (1-5Y) | Show Forecast Toggle
    c_hist, c_fcst, c_tog = st.columns([1.15, 1.55, 0.9], vertical_alignment="center")
    with c_hist:
        hist_opts = [2, 3] if len(all_hist_cols) >= 3 else [len(all_hist_cols) or 2]
        n_hist = st.selectbox(
            "Historical Years",
            options=hist_opts,
            index=len(hist_opts) - 1,
            format_func=lambda n: f"Historical: {n} Years",
            label_visibility="collapsed",
            key="fs_hist_years_n",
        )
    with c_fcst:
        max_f = max(len(all_fcst_cols), 1)
        fcst_opts = list(range(1, min(max_f, 5) + 1))
        n_fcst = st.selectbox(
            "Forecast Horizon",
            options=fcst_opts,
            index=len(fcst_opts) - 1,
            format_func=lambda n: f"Forecast Horizon: {n} Year{'s' if n > 1 else ''}",
            label_visibility="collapsed",
            key="fs_fcst_years_n",
        )

    active_hist_cols = all_hist_cols[-int(n_hist):] if len(all_hist_cols) >= int(n_hist) else all_hist_cols
    active_fcst_cols = all_fcst_cols[:int(n_fcst)] if len(all_fcst_cols) >= int(n_fcst) else all_fcst_cols

    # Sync legacy session key for PDF/PPTX/Excel exporters
    st.session_state["fs_sym_window_n"] = int(n_hist)
    st.session_state["fs_active_window_years"] = int(n_hist)
    st.session_state["fs_active_fcst_years"] = int(n_fcst)

    with c_tog:
        f_start = _extract_year_tag(active_fcst_cols[0], "F") if active_fcst_cols else "F1"
        f_end = _extract_year_tag(active_fcst_cols[-1], "F") if active_fcst_cols else "F5"
        tog_lbl = f"{f_start}–{f_end}" if f_start != f_end else f_start
        show_ml = st.toggle(tog_lbl, value=True, key="toggle_ml_fs")

    # Timeline Visual Pills Bar
    h_pills = '<span style="color:#94A3B8;">—</span>'.join(
        f'<span style="background:#E2E8F0; color:#1E293B; padding:3px 9px; border-radius:6px; font-weight:700; font-family:monospace; font-size:0.81rem;">{_extract_year_tag(hc, "A")}</span>'
        for hc in active_hist_cols
    )
    f_pills = (
        '<span style="color:#94A3B8;">—</span>'
        + '<span style="color:#94A3B8;">—</span>'.join(
            f'<span style="background:#005B2D; color:#FFFFFF; padding:3px 9px; border-radius:6px; font-weight:700; font-family:monospace; font-size:0.81rem;">{_extract_year_tag(fc, "F")}</span>'
            for fc in active_fcst_cols
        )
        if show_ml and active_fcst_cols else ""
    )
    bar_html = (
        '<div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; background:#F8FAFC; border:1px solid #E2E8F0; padding:7px 14px; border-radius:10px; margin-bottom:10px;">'
        '<div style="display:flex; align-items:center; gap:5px; direction:ltr; flex-wrap:wrap;">'
        f'{h_pills}'
        '<span style="color:#94A3B8;">—</span>'
        f'<span style="background:#FEF3C7; color:#92400E; border:1px solid #FDE68A; padding:3px 9px; border-radius:6px; font-weight:700; font-family:monospace; font-size:0.81rem;">{base_lbl}</span>'
        f'{f_pills}'
        '</div>'
        '<div style="font-size:0.74rem; color:#64748B; font-weight:600; direction:ltr;">'
        '<b>A</b> Actual &nbsp;|&nbsp; <b>E</b> Estimated &nbsp;|&nbsp; <b>F</b> Forecasted'
        '</div>'
        '</div>'
    )
    st.markdown(bar_html, unsafe_allow_html=True)

    fs_opts = [
        "الميزانية العمومية (Balance Sheet)",
        "قائمة الدخل (Income Statement)",
        "قائمة التدفقات النقدية (Cash Flow Statement)",
    ]
    active_fs = render_emerald_switcher(fs_opts, state_key="dash_active_fs_card", container_key="nbe_em_switch_fs")

    if active_fs == fs_opts[0]:
        _render_outlined_statement(
            df_bs, active_hist_cols, bs_base_col, "Scenario (After)", "Delta (Impact)",
            base_lbl, active_fcst_cols, show_ml=show_ml,
        )
    elif active_fs == fs_opts[1]:
        expanded_years = []
        if show_ml and active_fcst_cols and is_monthly_by_year:
            st.session_state.setdefault("is_expanded_months_set", [])
            with st.container(border=True):
                m_hdr, m_b1, m_b2 = st.columns([3.0, 0.9, 0.9], vertical_alignment="center")
                m_hdr.markdown("**🗓️ العرض الشهري لقائمة الدخل (Monthly Expand / Collapse — Jan to Dec)**")
                if m_b1.button("➕ Expand All", key="btn_is_exp_all", use_container_width=True):
                    for fc in active_fcst_cols:
                        st.session_state[f"chk_is_m_{fc}"] = True
                if m_b2.button("➖ Collapse All", key="btn_is_col_all", use_container_width=True):
                    for fc in active_fcst_cols:
                        st.session_state[f"chk_is_m_{fc}"] = False

                chk_cols = st.columns(len(active_fcst_cols))
                for c_col, fc in zip(chk_cols, active_fcst_cols):
                    if c_col.checkbox(f"📂 {fc} (12M)", key=f"chk_is_m_{fc}"):
                        expanded_years.append(fc)

        _render_outlined_statement(
            df_is, active_hist_cols, "base_mn", "scn_mn", "delta_mn",
            base_lbl, active_fcst_cols, show_ml=show_ml,
            expanded_monthly_years=expanded_years,
            monthly_by_year=is_monthly_by_year,
            month_cols_by_year=month_cols_by_year,
        )
    else:
        if df_cf is not None and not df_cf.empty:
            _render_outlined_statement(
                df_cf, active_hist_cols, "base_mn", "scn_mn", "delta_mn",
                base_lbl, active_fcst_cols, show_ml=show_ml,
            )
        else:
            st.info("Cash Flow Statement will appear once Financial Statements are loaded.")


def _render_excel_export_section(ctx, res, full_row_table):
    """Build the 7-sheet live-formula OpenPyXL workbook ONLY when the user clicks Generate."""
    n_hist = int(st.session_state.get("fs_hist_years_n", st.session_state.get("fs_sym_window_n", 3)))
    n_fcst = int(st.session_state.get("fs_fcst_years_n", 5))
    cache_sig = f"{res.name}_{res.sim_date:%Y%m%d}_{res.horizon}_{n_hist}_{n_fcst}"

    if st.button(
        "📊 Generate Executive Excel Workbook (.xlsx)",
        type="primary",
        key="btn_gen_xlsx_v5",
        use_container_width=True,
    ):
        with st.spinner("Building 8-sheet NBE Executive Excel workbook with 100% live formulas..."):
            st.session_state["xlsx_bytes_v5"] = export_row_by_row_with_formulas_xlsx(
                full_row_table,
                horizon_days=res.horizon,
                df_bs=getattr(res, "balance_sheet_df", None),
                df_is=getattr(res, "income_statement_df", None),
                df_cf=getattr(res, "cash_flow_df", None),
                res=res,
                window_years=n_hist,
                fcst_years=n_fcst,
                cashflows=ctx.cashflows,
            )
            st.session_state["xlsx_sig_v5"] = cache_sig

    if st.session_state.get("xlsx_sig_v5") == cache_sig and st.session_state.get("xlsx_bytes_v5"):
        st.download_button(
            label="⬇️ Download Full NBE ALM & 5-Year Financial Statements Workbook (.xlsx)",
            data=st.session_state["xlsx_bytes_v5"],
            file_name="NBE_ALM_Full_Model_and_5Y_Statements_Formulas.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="dl_row_tab_xlsx_formulas",
            use_container_width=True,
        )


def _before_after_bar(df, x, before_col, after_col, title, height=360):
    """Create a grouped NBE-styled bar chart comparing Before vs. After values."""
    long = df.melt(id_vars=x, value_vars=[before_col, after_col], var_name="Stage", value_name="Value")
    long["Stage"] = long["Stage"].str.replace(r" ?(Balance|Interest)", "", regex=True).replace({"": "Value"})
    long["Label"] = long["Value"].apply(format_large_number)
    fig = px.bar(long, x=x, y="Value", color="Stage", barmode="group", text="Label", title=title,
                 color_discrete_sequence=[NBE_GREEN, NBE_ORANGE])
    fig.update_traces(textposition="outside", cliponaxis=False)
    max_v = float(long["Value"].max()) if not long.empty else 0.0
    if max_v > 0:
        fig.update_yaxes(range=[0, max_v * 1.22])
    return style_nbe_figure(fig, height or 400)


def _waterfall(labels, values, title, total_label):
    """Create an NBE-styled Plotly Waterfall chart for NII bridge and P&L attribution."""
    measure = ["relative"] * len(values) + ["total"]
    fig = go.Figure(go.Waterfall(
        x=labels + [total_label], measure=measure, y=list(values) + [sum(values)],
        text=[format_large_number(v) for v in list(values) + [sum(values)]],
        increasing=dict(marker=dict(color=NBE_GREEN)), decreasing=dict(marker=dict(color="#C0392B")),
        totals=dict(marker=dict(color=NBE_DARK_GREEN)),
    ))
    fig.update_layout(title=title)
    return style_nbe_figure(fig)


def _build_ratio_comparison_chart(res):
    """Grouped bar chart comparing core executive ratios (Before vs After), replacing the raw KPI Comparison Table."""
    b, a = res.before, res.after
    k = getattr(res, "kpis", {}) or {}
    ratios = [
        ("NIM %", float(b.get("NIM %", 0.0)), float(a.get("NIM %", 0.0))),
        ("Yield %", float(k.get("yield_ea_base", 0.0)), float(k.get("yield_ea_scn", 0.0))),
        ("Cost of Funds %", float(k.get("cof_fs_base", b.get("Cost of Funds %", 0.0))), float(k.get("cof_fs_scn", a.get("Cost of Funds %", 0.0)))),
        ("ROE %", float(k.get("roe_base", 0.0)), float(k.get("roe_scn", 0.0))),
        ("ROA %", float(k.get("roa_base", 0.0)), float(k.get("roa_scn", 0.0))),
        ("Cost-to-Income %", float(k.get("cti_base", 0.0)), float(k.get("cti_scn", 0.0))),
    ]
    df_r = pd.DataFrame(ratios, columns=["Ratio", "Base (Before)", "Scenario (After)"])
    long_r = df_r.melt(id_vars="Ratio", var_name="Stage", value_name="Value")
    long_r["Label"] = long_r["Value"].apply(lambda v: f"{v:.2f}%")
    fig = px.bar(
        long_r, x="Ratio", y="Value", color="Stage", barmode="group", text="Label",
        title="Executive Profitability & Efficiency Ratios — Before vs. After (%)",
        color_discrete_sequence=["#007A3D", "#F7941D"],
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    max_r = float(long_r["Value"].max()) if not long_r.empty else 0.0
    fig.update_yaxes(ticksuffix="%", range=[0, max(max_r * 1.24, 1.0)])
    return style_nbe_figure(fig, 400)


def _build_driver_attribution_chart(attr_df: pd.DataFrame):
    """Horizontal diverging bar chart (Tornado style) replacing the raw Driver Attribution table."""
    if attr_df is None or attr_df.empty:
        return None
    sub = attr_df[~attr_df["Driver"].astype(str).str.upper().str.contains("COMBINED")].copy()
    if sub.empty:
        return None
    sub = sub.sort_values("Total P&L & Value Impact", ascending=True)
    colors = ["#007A3D" if v >= 0 else "#C0392B" for v in sub["Total P&L & Value Impact"]]
    fig = go.Figure(go.Bar(
        y=sub["Driver"],
        x=sub["Total P&L & Value Impact"],
        orientation="h",
        marker_color=colors,
        text=[format_large_number(v) for v in sub["Total P&L & Value Impact"]],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Total P&L Impact: %{text} EGP<extra></extra>",
    ))
    fig.update_layout(
        title="Stress Driver Attribution — Standalone P&L & Value Impact (EGP)",
        xaxis_title="Impact (EGP)",
        yaxis_title="",
        showlegend=False,
    )
    fig.add_vline(x=0, line_width=1.5, line_color="#64748B")
    return style_nbe_figure(fig, max(300, 56 * len(sub) + 90))


def _build_top_positions_chart(top_pos_df: pd.DataFrame):
    """Horizontal diverging bar chart for Top 10 Positions by Total Financial Impact."""
    if top_pos_df is None or top_pos_df.empty:
        return None
    sub = top_pos_df.sort_values("Total Impact", ascending=True).copy()
    colors = ["#007A3D" if v >= 0 else "#C0392B" for v in sub["Total Impact"]]
    fig = go.Figure(go.Bar(
        y=sub["Position"],
        x=sub["Total Impact"],
        orientation="h",
        marker_color=colors,
        text=[format_large_number(v) for v in sub["Total Impact"]],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Total Impact: %{text} EGP<extra></extra>",
    ))
    fig.update_layout(
        title="Top 10 Most Sensitive Positions — Total Financial Impact (EGP)",
        xaxis_title="Total Impact (EGP)",
        yaxis_title="",
        showlegend=False,
    )
    fig.add_vline(x=0, line_width=1.5, line_color="#64748B")
    return style_nbe_figure(fig, 400)


def _build_product_family_donut(detail_df: pd.DataFrame):
    """Clean NBE donut chart showing Stressed Balance distribution by Product Family."""
    if detail_df is None or detail_df.empty or "Product Family" not in detail_df.columns:
        return None
    grp = detail_df.groupby("Product Family", as_index=False)["After Balance"].sum()
    grp = grp[grp["After Balance"] > 0].sort_values("After Balance", ascending=False)
    if grp.empty:
        return None
    fig = px.pie(
        grp, names="Product Family", values="After Balance", hole=0.56,
        title="Stressed Balance Composition by Product Family (EGP)",
        color_discrete_sequence=["#007A3D", "#F7941D", "#022B1A", "#10B981", "#D97706", "#34D399", "#64748B"],
    )
    fig.update_traces(textposition="inside", textinfo="percent", hovertemplate="<b>%{label}</b><br>%{value:,.0f} EGP (%{percent})<extra></extra>")
    return style_nbe_figure(fig, 360)


def _build_5y_cashflow_chart(cf5_sum_df: pd.DataFrame, fcst_cols: list):
    """5-Year Forecasted Cash Flows visual chart: Inflows vs Outflows bars + Net Cash Flow line."""
    if cf5_sum_df is None or cf5_sum_df.empty or not fcst_cols:
        return None
    idx_df = cf5_sum_df.set_index("Metric")
    if "Total Inflows (P + I, EGP)" not in idx_df.index or "Total Outflows (P + I, EGP)" not in idx_df.index:
        return None
    inflows = [float(idx_df.loc["Total Inflows (P + I, EGP)", c] or 0.0) for c in fcst_cols]
    outflows = [float(idx_df.loc["Total Outflows (P + I, EGP)", c] or 0.0) for c in fcst_cols]
    net_cf = [i - o for i, o in zip(inflows, outflows)]
    fig = go.Figure()
    fig.add_bar(x=fcst_cols, y=inflows, name="Total Inflows (P+I)", marker_color="#007A3D", text=[format_large_number(v) for v in inflows], textposition="outside")
    fig.add_bar(x=fcst_cols, y=outflows, name="Total Outflows (P+I)", marker_color="#F7941D", text=[format_large_number(v) for v in outflows], textposition="outside")
    fig.add_trace(go.Scatter(x=fcst_cols, y=net_cf, name="Net Cash Flow", mode="lines+markers", line=dict(color="#022B1A", width=3)))
    max_cf = max(inflows + outflows + [1.0])
    min_cf = min(net_cf + [0.0])
    fig.update_layout(title="Multi-Year Forecasted Cash Flows — Inflows vs. Outflows (EGP)", barmode="group")
    fig.update_yaxes(range=[min_cf * 1.15 if min_cf < 0 else 0, max_cf * 1.24])
    return style_nbe_figure(fig, 410)


def _build_ftp_decomposition_chart(bridge_df: pd.DataFrame):
    """Grouped bar chart decomposing Total NII into Asset Margin, Liability Margin & Treasury Mismatch."""
    if bridge_df is None or bridge_df.empty:
        return None
    sub = bridge_df[bridge_df["Component"] != "Total NII (Reconciled)"].copy()
    long_f = sub.melt(id_vars="Component", value_vars=["Base (EGP)", "Scenario (EGP)"], var_name="Stage", value_name="Value")
    long_f["Label"] = long_f["Value"].apply(format_large_number)
    fig = px.bar(
        long_f, x="Component", y="Value", color="Stage", barmode="group", text="Label",
        title="NII Decomposition via FTP — Base vs. Scenario (EGP)",
        color_discrete_sequence=["#007A3D", "#F7941D"],
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    return style_nbe_figure(fig, 390)


def _build_ftp_product_ranking_chart(prod_df: pd.DataFrame):
    """Horizontal bar chart ranking top & bottom products by Risk-Adjusted FTP Net Contribution."""
    if prod_df is None or prod_df.empty:
        return None
    if len(prod_df) > 12:
        top6 = prod_df.head(6)
        bot6 = prod_df.tail(6)
        sub = pd.concat([top6, bot6]).drop_duplicates(subset=["Product", "Currency"]).sort_values("Net Contribution (EGP)", ascending=True)
    else:
        sub = prod_df.sort_values("Net Contribution (EGP)", ascending=True).copy()
    sub["Label_Y"] = [
        str(p)[:30] if f"({c})" in str(p) else f"{str(p)[:28]} ({c})"
        for p, c in zip(sub["Product"], sub["Currency"])
    ]
    colors = ["#007A3D" if v >= 0 else "#C0392B" for v in sub["Net Contribution (EGP)"]]
    fig = go.Figure(go.Bar(
        y=sub["Label_Y"],
        x=sub["Net Contribution (EGP)"],
        orientation="h",
        marker_color=colors,
        text=[format_large_number(v) for v in sub["Net Contribution (EGP)"]],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Net Contribution: %{text} EGP<extra></extra>",
    ))
    fig.update_layout(
        title="Product Profitability Ranking — Risk-Adjusted FTP Net Contribution (EGP)",
        xaxis_title="Net Contribution (EGP)",
        yaxis_title="",
        showlegend=False,
    )
    fig.add_vline(x=0, line_width=1.5, line_color="#64748B")
    return style_nbe_figure(fig, 390)


@st.fragment
def _render_sec04_ftp(ctx, res):
    """Section 04: Collapsible Product Profitability & Funds Transfer Pricing (FTP)."""
    if not render_collapsible_section(
        "04",
        "Product Profitability & Funds Transfer Pricing (FTP)",
        "Decompose NII into Asset Margin, Liability Margin & Treasury Mismatch, and rank risk-adjusted product profitability.",
        "FTP · ALCO",
        state_key="dash_sec_04_ftp",
        default_expanded=False,
    ):
        return

    macro = ctx.prep.get("macro") if hasattr(ctx, "prep") and isinstance(ctx.prep, dict) else None
    benchmarks = ctx.prep.get("benchmarks") if hasattr(ctx, "prep") and isinstance(ctx.prep, dict) else None
    prod_df, bridge_df = build_product_ftp_profitability(
        res.detail, macro=macro, params=res.params, horizon_days=res.horizon, benchmarks=benchmarks
    )
    if prod_df.empty:
        st.info("No active balance sheet positions available for FTP analysis.")
        return

    b_map = bridge_df.set_index("Component")
    m1, m2, m3, m4 = st.columns(4)
    for col, comp_lbl in [
        (m1, "Asset Commercial Margin"),
        (m2, "Liability Commercial Margin"),
        (m3, "Treasury Mismatch (ALCO)"),
        (m4, "Total NII (Reconciled)"),
    ]:
        val_s = float(b_map.loc[comp_lbl, "Scenario (EGP)"])
        val_d = float(b_map.loc[comp_lbl, "Delta (EGP)"])
        col.metric(comp_lbl, format_large_number(val_s), _fmt_delta(val_d))

    c1, c2 = st.columns(2)
    with c1:
        fig_f1 = _build_ftp_decomposition_chart(bridge_df)
        if fig_f1 is not None:
            with st.container(border=True):
                st.plotly_chart(fig_f1, use_container_width=True, key="dash_fig_ftp_decomp", config={"displayModeBar": False})
    with c2:
        fig_f2 = _build_ftp_product_ranking_chart(prod_df)
        if fig_f2 is not None:
            with st.container(border=True):
                st.plotly_chart(fig_f2, use_container_width=True, key="dash_fig_ftp_rank", config={"displayModeBar": False})

    with st.container(border=True):
        st.markdown("**📋 Product-Level FTP Profitability & Spread Audit**")
        show_df(prod_df, height=360)

    render_section_collapse_footer("dash_sec_04_ftp", "Collapse FTP & Profitability")


@st.fragment
def _render_report_export_section(ctx, res):
    """Section 07: Collapsible Executive Report Builder (PDF, PowerPoint & ZIP) — Lazy chart generation."""
    if not render_collapsible_section(
        "07",
        "Executive Report Builder (PDF & PowerPoint)",
        "Export selected KPIs, charts, financial statements & AI insights to PDF or PowerPoint.",
        "PDF · PPTX",
        state_key="dash_sec_06_reports",
        default_expanded=False,
    ):
        return

    b, a = res.before, res.after
    art = _get_dashboard_artifacts(ctx, res)
    insights = art["insights"]
    fig_nii_bridge = art["fig_nii_bridge"]
    fig_pnl_comp = art["fig_pnl_comp"]
    fig_portfolio = art["fig_portfolio"]
    fig_currency = art["fig_currency"]

    with st.container(border=True):
        if not REPORTING_AVAILABLE:
            st.warning(f"To enable PDF and PPTX export, install the required packages:\n`pip install reportlab python-pptx kaleido`\n({REPORTING_MISSING_ERROR})")
            return

        k = dict(a) if isinstance(a, dict) else {}
        k_obj = getattr(res, "kpis", None)
        if isinstance(k_obj, dict):
            k.update(k_obj)

        cof_b = float(k.get("cof_fs_base", b.get("Cost of Funds %", 0.0)))
        cof_a = float(k.get("cof_fs_scn", a.get("Cost of Funds %", 0.0)))

        kpi_items = [
            {"label": "NII (Horizon)", "before": format_large_number(b["NII"]), "after": format_large_number(a["NII"]), "delta": _fmt_delta(a["NII"] - b["NII"])},
            {"label": "Net Interest Margin (NIM %)", "before": f"{b['NIM %']:.2f}%", "after": f"{a['NIM %']:.2f}%", "delta": _fmt_delta((a["NIM %"] - b["NIM %"]) * 100, " bps")},
            {"label": "Yield on Earning Assets %", "before": f"{k.get('yield_ea_base', 0.0):.2f}%", "after": f"{k.get('yield_ea_scn', 0.0):.2f}%", "delta": f"{(k.get('yield_ea_scn', 0.0) - k.get('yield_ea_base', 0.0)) * 100:+.1f} bps"},
            {"label": "Cost of Funds %", "before": f"{cof_b:.2f}%", "after": f"{cof_a:.2f}%", "delta": f"{(cof_a - cof_b) * 100:+.1f} bps"},
            {"label": "Net Interest Spread %", "before": f"{k.get('spread_base', 0.0):.2f}%", "after": f"{k.get('spread_scn', 0.0):.2f}%", "delta": f"{(k.get('spread_scn', 0.0) - k.get('spread_base', 0.0)) * 100:+.1f} bps"},
            {"label": "Total P&L & Value Impact", "before": "0.00", "after": format_large_number(a["PnL Total Impact"]), "delta": format_large_number(a["PnL Total Impact"])},
            {"label": "LCR Proxy % (30d Stress)", "before": f"{b.get('CF LCR %', 0.0):,.1f}%", "after": f"{a.get('CF LCR %', 0.0):,.1f}%", "delta": _fmt_delta(a.get("CF LCR %", 0.0) - b.get("CF LCR %", 0.0), " pp")},
            {"label": "NSFR Proxy % (Basel III)", "before": f"{k.get('nsfr_base', 0.0):.1f}%", "after": f"{k.get('nsfr_scn', 0.0):.1f}%", "delta": f"{k.get('nsfr_scn', 0.0) - k.get('nsfr_base', 0.0):+.2f} pp"},
            {"label": "Liquid Assets / Deposits %", "before": f"{k.get('liq_dep_base', 0.0):.2f}%", "after": f"{k.get('liq_dep_scn', 0.0):.2f}%", "delta": f"{k.get('liq_dep_scn', 0.0) - k.get('liq_dep_base', 0.0):+.2f} pp"},
            {"label": "CASA Ratio %", "before": f"{k.get('casa_ratio_base', 0.0):.2f}%", "after": f"{k.get('casa_ratio_scn', 0.0):.2f}%", "delta": f"{k.get('casa_ratio_scn', 0.0) - k.get('casa_ratio_base', 0.0):+.2f} pp"},
            {"label": "Loan-to-Deposit Ratio (LDR %)", "before": f"{b['Loan Deposit %']:.1f}%", "after": f"{a['Loan Deposit %']:.1f}%", "delta": _fmt_delta(a["Loan Deposit %"] - b["Loan Deposit %"], " pp")},
            {"label": "Return on Equity (ROE %)", "before": f"{k.get('roe_base', 0.0):.2f}%", "after": f"{k.get('roe_scn', 0.0):.2f}%", "delta": f"{k.get('roe_scn', 0.0) - k.get('roe_base', 0.0):+.2f} pp"},
            {"label": "Return on Assets (ROA %)", "before": f"{k.get('roa_base', 0.0):.2f}%", "after": f"{k.get('roa_scn', 0.0):.2f}%", "delta": f"{k.get('roa_scn', 0.0) - k.get('roa_base', 0.0):+.2f} pp"},
            {"label": "Equity / Assets %", "before": f"{k.get('eq_ast_base', 0.0):.2f}%", "after": f"{k.get('eq_ast_scn', 0.0):.2f}%", "delta": f"{k.get('eq_ast_scn', 0.0) - k.get('eq_ast_base', 0.0):+.2f} pp"},
            {"label": "Sovereign Debt / Assets %", "before": f"{k.get('sov_ast_base', 0.0):.2f}%", "after": f"{k.get('sov_ast_scn', 0.0):.2f}%", "delta": f"{k.get('sov_ast_scn', 0.0) - k.get('sov_ast_base', 0.0):+.2f} pp"},
            {"label": "Cost-to-Income Ratio %", "before": f"{k.get('cti_base', 0.0):.2f}%", "after": f"{k.get('cti_scn', 0.0):.2f}%", "delta": f"{k.get('cti_scn', 0.0) - k.get('cti_base', 0.0):+.2f} pp"},
            {"label": "Total Assets (EGP Mn)", "before": f"{k.get('total_assets_base_mn', 0.0):,.0f} M", "after": f"{k.get('total_assets_scn_mn', 0.0):,.0f} M", "delta": f"{k.get('total_assets_scn_mn', 0.0) - k.get('total_assets_base_mn', 0.0):+,.0f} M"},
            {"label": "Annualized Net Profit (EGP Mn)", "before": f"{k.get('base_net_profit_mn', 0.0):,.0f} M", "after": f"{k.get('scn_net_profit_mn', 0.0):,.0f} M", "delta": f"{k.get('delta_net_profit_mn', 0.0):+,.0f} M"},
            {"label": "Value at Risk — VaR 99% 10D (EGP Mn)", "before": f"{k.get('var_total_base_mn', 0.0):,.0f} M", "after": f"{k.get('var_total_scn_mn', 0.0):,.0f} M", "delta": f"{k.get('var_total_scn_mn', 0.0) - k.get('var_total_base_mn', 0.0):+,.0f} M"},
            {"label": "Economic Value of Equity — EVE (EGP Mn)", "before": f"{k.get('eve_base_mn', 0.0):,.0f} M", "after": f"{k.get('eve_scn_mn', 0.0):,.0f} M", "delta": f"{k.get('delta_eve_scn_mn', 0.0):+,.0f} M ({k.get('eve_full_eq_pct', 0.0):+.2f}%)"},
            {"label": "Core Deposits Ratio %", "before": f"{k.get('core_ratio_base', 0.0):.2f}%", "after": f"{k.get('core_ratio_scn', 0.0):.2f}%", "delta": f"{k.get('core_ratio_scn', 0.0) - k.get('core_ratio_base', 0.0):+.2f} pp"},
            {"label": "Volatile Deposits Ratio %", "before": f"{k.get('volatile_ratio_base', 0.0):.2f}%", "after": f"{k.get('volatile_ratio_scn', 0.0):.2f}%", "delta": f"{k.get('volatile_ratio_scn', 0.0) - k.get('volatile_ratio_base', 0.0):+.2f} pp"},
            {"label": "Interest Rate Risk — Duration Gap (Years)", "before": f"{k.get('dgap_base', 0.0):+.2f} yrs", "after": f"{k.get('dgap_scn', 0.0):+.2f} yrs", "delta": f"DV01: {k.get('dv01_scn_mn', 0.0):+,.1f} M/bp"},
            {"label": "Interest Rate Risk — RSA / RSL Ratio %", "before": f"{k.get('rsa_rsl_base', 0.0):.1f}%", "after": f"{k.get('rsa_rsl_scn', 0.0):.1f}%", "delta": f"{k.get('rsa_rsl_scn', 0.0) - k.get('rsa_rsl_base', 0.0):+.1f} pp"},
        ]
        all_kpi_names = [item["label"] for item in kpi_items]

        # Assemble ALL Dashboard charts dynamically (only built when Section 06 is expanded)
        available_charts = {
            "NII Bridge (Base vs Scenario)": fig_nii_bridge,
            "P&L and Value Impact Components": fig_pnl_comp,
            "Executive Profitability & Efficiency Ratios (%)": _build_ratio_comparison_chart(res),
        }

        has_active_shocks = any(
            abs(float(res.params.get(pk, 0.0)) - float(SCENARIO_DEFAULTS.get(pk, 0.0))) > 1e-12
            for pk in SCENARIO_DEFAULTS
        )
        if has_active_shocks:
            fig_attr_rep = _build_driver_attribution_chart(attribution(ctx, res))
            if fig_attr_rep is not None:
                available_charts["Stress Driver Attribution (Tornado)"] = fig_attr_rep

        available_charts["Portfolio Before vs After (EGP)"] = fig_portfolio
        if fig_currency is not None:
            available_charts["Balance by Currency (EGP)"] = fig_currency

        fig_donut_rep = _build_product_family_donut(res.detail)
        if fig_donut_rep is not None:
            available_charts["Stressed Balance by Product Family"] = fig_donut_rep

        top_pos_rep = position_sensitivity(res.detail, top=10)
        fig_top_rep = _build_top_positions_chart(top_pos_rep)
        if fig_top_rep is not None:
            available_charts["Top 10 Most Sensitive Positions"] = fig_top_rep

        cached_t4_rep, active_fc_rep = _get_tab4_data(ctx, res)
        if cached_t4_rep.get("fig_lad") is not None:
            available_charts["Maturity Ladder by Bucket (EGP)"] = cached_t4_rep["fig_lad"]
        fig_cf5_rep = _build_5y_cashflow_chart(cached_t4_rep.get("cf5_sum_df"), active_fc_rep)
        if fig_cf5_rep is not None:
            available_charts["Multi-Year Forecasted Cash Flows (Inflows vs. Outflows)"] = fig_cf5_rep

        macro_rep = ctx.prep.get("macro") if hasattr(ctx, "prep") and isinstance(ctx.prep, dict) else None
        bench_rep = ctx.prep.get("benchmarks") if hasattr(ctx, "prep") and isinstance(ctx.prep, dict) else None
        ftp_prod_rep, ftp_br_rep = build_product_ftp_profitability(
            res.detail, macro=macro_rep, params=res.params, horizon_days=res.horizon, benchmarks=bench_rep
        )
        fig_ftp1_rep = _build_ftp_decomposition_chart(ftp_br_rep)
        if fig_ftp1_rep is not None:
            available_charts["NII Decomposition via FTP (Asset / Liability / Treasury)"] = fig_ftp1_rep
        fig_ftp2_rep = _build_ftp_product_ranking_chart(ftp_prod_rep)
        if fig_ftp2_rep is not None:
            available_charts["Product Profitability Ranking (FTP Net Contribution)"] = fig_ftp2_rep

        all_chart_names = list(available_charts.keys())

        with st.form(key="report_builder_form", border=False):
            col1, col2 = st.columns(2, gap="medium")
            with col1:
                chosen_kpis = st.multiselect(
                    "KPIs to Include",
                    options=all_kpi_names,
                    default=[],
                    placeholder="Select specific KPIs (or check Include All below)...",
                    key="rep_kpis",
                )
                sel_all_kpis = st.checkbox("Select All KPIs", value=False, key="rep_all_kpis")
            with col2:
                chosen_charts = st.multiselect(
                    "Charts to Include",
                    options=all_chart_names,
                    default=[],
                    placeholder="Select specific charts (or check Include All below)...",
                    key="rep_charts",
                )
                sel_all_charts = st.checkbox("Select All Charts", value=False, key="rep_all_charts")

            st.markdown(
                '<hr style="border:none; border-top:1px solid #E6EFEA; margin:12px 0 14px 0;">',
                unsafe_allow_html=True,
            )

            o1, o2, o3 = st.columns([1.15, 1.15, 1.35], vertical_alignment="center")
            inc_comp = o1.checkbox("Include Financial Statements & Tables", value=True, key="rep_inc_comp")
            inc_ai = o2.checkbox("Include AI Executive Briefing", value=True, key="rep_inc_ai")
            rep_format = o3.radio(
                "Output Format",
                options=["PDF", "PPTX", "Both (PDF & PPTX)"],
                horizontal=True,
                key="rep_fmt",
            )

            st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button(
                "📄 Generate Executive Report",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            with st.spinner("Generating executive report file(s)..."):
                final_kpis_list = all_kpi_names if sel_all_kpis else chosen_kpis
                final_charts_list = all_chart_names if sel_all_charts else chosen_charts
                selected_kpis_payload = [item for item in kpi_items if item["label"] in final_kpis_list]
                selected_charts_payload = {name: available_charts[name] for name in final_charts_list if name in available_charts}

                ai_text = st.session_state.get("ai_insight_dashboard_current")
                run_id = st.session_state.get("last_run_id")

                if not ai_text and ctx.engine is not None:
                    cached_rid, cached_exp = get_cached_ai_run_info(ctx.engine, str(res.name))
                    if not run_id and cached_rid is not None:
                        run_id = cached_rid
                    if cached_exp:
                        ai_text = cached_exp

                if not ai_text:
                    ai_text = "\n".join(insights)

                ai_payload = ai_text if inc_ai else None
                bs_payload = getattr(res, "balance_sheet_df", None) if inc_comp else None
                is_payload = getattr(res, "income_statement_df", None) if inc_comp else None
                cf_payload = getattr(res, "cash_flow_df", None) if inc_comp else None
                meta_payload = getattr(res, "fs_meta", {}) or {}

                safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(res.name))
                base_filename = f"NBE_ALM_Report_{safe_name}_{res.sim_date:%Y%m%d}"

                active_hist_years = int(st.session_state.get("fs_hist_years_n", st.session_state.get("fs_active_window_years", 3)))
                active_fcst_years = int(st.session_state.get("fs_fcst_years_n", st.session_state.get("fs_active_fcst_years", 5)))
                active_show_fcst = bool(st.session_state.get("toggle_ml_fs", True))
                st.session_state["fs_active_window_years"] = active_hist_years
                st.session_state["fs_active_fcst_years"] = active_fcst_years

                pdf_b, pptx_b = None, None
                if rep_format in ("PDF", "Both (PDF & PPTX)"):
                    pdf_b = generate_pdf_report(
                        res.name, res.type, res.sim_date.strftime("%Y-%m-%d"), res.horizon,
                        selected_kpis_payload, selected_charts_payload, res.comparison, res.risk, ai_payload,
                        params=res.params, engine=ctx.engine, run_id=run_id,
                        balance_sheet_df=bs_payload, income_statement_df=is_payload,
                        cash_flow_df=cf_payload, fs_meta=meta_payload,
                        window_years=active_hist_years, fcst_years=active_fcst_years,
                        show_forecast=active_show_fcst,
                    )
                if rep_format in ("PPTX", "Both (PDF & PPTX)"):
                    pptx_b = generate_pptx_report(
                        res.name, res.type, res.sim_date.strftime("%Y-%m-%d"), res.horizon,
                        selected_kpis_payload, selected_charts_payload, res.comparison, ai_payload,
                        params=res.params, engine=ctx.engine, run_id=run_id,
                        balance_sheet_df=bs_payload, income_statement_df=is_payload,
                        cash_flow_df=cf_payload, fs_meta=meta_payload,
                        window_years=active_hist_years, fcst_years=active_fcst_years,
                        show_forecast=active_show_fcst,
                    )

                st.session_state["rep_pdf_bytes"] = pdf_b
                st.session_state["rep_pptx_bytes"] = pptx_b
                st.session_state["rep_ready_mode"] = rep_format
                st.session_state["rep_ready_name"] = base_filename
            st.success("Report ready for download!")

        r_mode = st.session_state.get("rep_ready_mode")
        r_name = st.session_state.get("rep_ready_name", "NBE_ALM_Report")
        r_pdf = st.session_state.get("rep_pdf_bytes")
        r_pptx = st.session_state.get("rep_pptx_bytes")

        if r_mode == "PDF" and r_pdf:
            st.download_button("⬇️ Download PDF Report (.pdf)", data=r_pdf, file_name=f"{r_name}.pdf", mime="application/pdf", use_container_width=True, key="dl_pdf_single")
        elif r_mode == "PPTX" and r_pptx:
            st.download_button("⬇️ Download PowerPoint (.pptx)", data=r_pptx, file_name=f"{r_name}.pptx", mime="application/vnd.openxmlformats-officedocument.presentationml.presentation", use_container_width=True, key="dl_pptx_single")
        elif r_mode == "Both (PDF & PPTX)" and r_pdf and r_pptx:
            zip_b = generate_zip_bundle(r_pdf, r_pptx, r_name)
            d1, d2, d3 = st.columns(3)
            d1.download_button("📦 Download Both (ZIP)", data=zip_b, file_name=f"{r_name}_Bundle.zip", mime="application/zip", use_container_width=True, key="dl_zip_bundle")
            d2.download_button("⬇️ Download PDF Only", data=r_pdf, file_name=f"{r_name}.pdf", mime="application/pdf", use_container_width=True, key="dl_pdf_part")
            d3.download_button("⬇️ Download PPTX Only", data=r_pptx, file_name=f"{r_name}.pptx", mime="application/vnd.openxmlformats-officedocument.presentationml.presentation", use_container_width=True, key="dl_pptx_part")
    render_section_collapse_footer("dash_sec_06_reports", "Collapse Report Builder")


def _scenario_cache_sig(ctx, res) -> tuple:
    """Stable hashable signature for caching derived dashboard charts & audit tables."""
    return (
        str(getattr(ctx, "stamp", "")),
        str(getattr(res, "name", "")),
        str(res.sim_date.date()),
        int(res.horizon),
        _param_items(res.params),
    )


def _get_sec02_artifacts(ctx, res) -> dict:
    """Build and memoize ONLY Section 02 charts (NII Bridge, P&L Waterfall, Ratio Chart, Insights)."""
    cache = st.session_state.setdefault("_dash_sec02_cache", {})
    sig = _scenario_cache_sig(ctx, res)
    if sig in cache:
        return cache[sig]

    b, a = res.before, res.after
    insights = management_insights(b, a)
    fig_nii_bridge = _waterfall(
        ["Base NII", "Rate effect", "Volume / FX effect"],
        [b["NII"], a["NII Rate Effect"], a["NII Volume Effect"]],
        "NII bridge: base -> scenario (EGP)", "Scenario NII",
    )
    comp = pnl_components(b, a)
    fig_pnl_comp = _waterfall(
        comp["Component"].tolist(),
        comp["Impact"].tolist(),
        "P&L and value impact (EGP)",
        "Total impact",
    )
    fig_ratio = _build_ratio_comparison_chart(res)

    bundle = {
        "insights": insights,
        "fig_nii_bridge": fig_nii_bridge,
        "fig_pnl_comp": fig_pnl_comp,
        "fig_ratio": fig_ratio,
    }
    if len(cache) >= 16:
        try:
            cache.pop(next(iter(cache)))
        except StopIteration:
            pass
    cache[sig] = bundle
    return bundle


def _get_sec03_artifacts(ctx, res) -> dict:
    """Build and memoize ONLY Section 03 charts (Portfolio, Currency, Product Family Donut, Top 10 Positions)."""
    cache = st.session_state.setdefault("_dash_sec03_cache", {})
    sig = _scenario_cache_sig(ctx, res)
    if sig in cache:
        return cache[sig]

    b, a = res.before, res.after
    port = pd.DataFrame({
        "Portfolio": ["Loans", "Deposits", "Funding", "Investments"],
        "Before": [b["Loans"], b["Deposits"], b["Funding"], b["Investments"]],
        "After": [a["Loans"], a["Deposits"], a["Funding"], a["Investments"]],
    })
    fig_portfolio = _before_after_bar(port, "Portfolio", "Before", "After", "Portfolio before vs after (EGP)")
    expo = exposure_tables(res.detail)
    fig_currency = (
        _before_after_bar(expo["currency"], "Model Currency", "Before Balance", "After Balance", "Balance by currency (EGP)")
        if "currency" in expo else None
    )
    fig_donut = _build_product_family_donut(res.detail)
    top_pos_df = position_sensitivity(res.detail, top=10)
    fig_top = _build_top_positions_chart(top_pos_df)

    bundle = {
        "fig_portfolio": fig_portfolio,
        "fig_currency": fig_currency,
        "fig_donut": fig_donut,
        "top_pos_df": top_pos_df,
        "fig_top": fig_top,
    }
    if len(cache) >= 16:
        try:
            cache.pop(next(iter(cache)))
        except StopIteration:
            pass
    cache[sig] = bundle
    return bundle


def _get_dashboard_artifacts(ctx, res) -> dict:
    """Combined accessor for Section 07 Report Builder (merges Section 02 & Section 03 caches)."""
    out = {}
    out.update(_get_sec02_artifacts(ctx, res))
    out.update(_get_sec03_artifacts(ctx, res))
    return out


@st.fragment
def _render_tab2_overview(ctx, res):
    """Section 02: Collapsible Earnings Bridges, Ratio Shifts, Direct Driver Attribution Chart, and AI Briefing (Lazy)."""
    if not render_collapsible_section(
        "02",
        "Earnings, Profitability & Stress Drivers",
        "Decomposition of NII, P&L valuation impact, key executive ratios, and standalone stress drivers.",
        "Analytics & AI",
        state_key="dash_sec_02_earnings",
        default_expanded=False,
    ):
        return

    art = _get_sec02_artifacts(ctx, res)
    fig_nii_bridge = art["fig_nii_bridge"]
    fig_pnl_comp = art["fig_pnl_comp"]
    fig_ratio = art["fig_ratio"]
    insights = art["insights"]

    c1, c2, c3 = st.columns([1.0, 1.0, 1.25], gap="small")
    with c1:
        with st.container(border=True):
            st.plotly_chart(fig_nii_bridge, use_container_width=True, key="dash_fig_nii_bridge", config={"displayModeBar": False})
    with c2:
        with st.container(border=True):
            st.plotly_chart(fig_pnl_comp, use_container_width=True, key="dash_fig_pnl_comp", config={"displayModeBar": False})
    with c3:
        with st.container(border=True):
            st.plotly_chart(fig_ratio, use_container_width=True, key="dash_fig_ratio_comp", config={"displayModeBar": False})

    # Render Stress Driver Attribution Tornado Chart directly (cached via @st.cache_data)
    has_active_shocks = any(
        abs(float(res.params.get(k, 0.0)) - float(SCENARIO_DEFAULTS.get(k, 0.0))) > 1e-12
        for k in SCENARIO_DEFAULTS
    )
    if has_active_shocks:
        attr_df = attribution(ctx, res)
        fig_attr = _build_driver_attribution_chart(attr_df)
        if fig_attr is not None:
            with st.container(border=True):
                st.plotly_chart(fig_attr, use_container_width=True, key="dash_fig_attr_direct", config={"displayModeBar": False})

    render_ai_scenario_panel(ctx, res, res.name, res.type, panel_key="dashboard_current", insights=insights)
    render_section_collapse_footer("dash_sec_02_earnings", "Collapse Earnings & Drivers")


def _get_tab4_data(ctx, res):
    """Memoized Liquidity Ladder, Row-by-Row table, and 5Y Cash Flow data."""
    _meta_t4 = getattr(res, "fs_meta", {}) or {}
    _all_fc_t4 = _meta_t4.get("fcst_cols", [])
    _n_fc_t4 = int(st.session_state.get("fs_fcst_years_n", st.session_state.get("fs_active_fcst_years", 5)))
    _active_fc_t4 = _all_fc_t4[:_n_fc_t4] if _all_fc_t4 else []

    t4_cache = st.session_state.setdefault("_dashboard_tab4_cache", {})
    t4_sig = (_scenario_cache_sig(ctx, res), int(_n_fc_t4))

    if t4_sig in t4_cache:
        return t4_cache[t4_sig], _active_fc_t4

    lad = liquidity_ladder(ctx.cashflows, res.params, res.sim_date, res.horizon, stressed=True)
    fig_lad = None
    if not lad.empty:
        fig_lad = go.Figure()
        fig_lad.add_bar(x=lad["Bucket"], y=lad["Inflow"], name="Inflow", marker_color=NBE_GREEN)
        fig_lad.add_bar(x=lad["Bucket"], y=-lad["Outflow"], name="Outflow", marker_color=NBE_ORANGE)
        fig_lad.add_trace(go.Scatter(x=lad["Bucket"], y=lad["Cumulative Net"], name="Cumulative net", mode="lines+markers", line=dict(color=NBE_DARK_GREEN, width=3)))
        fig_lad.update_layout(title="Maturity Ladder by Bucket (EGP)", barmode="relative")
        fig_lad = style_nbe_figure(fig_lad, 410)

    full_row_table = build_full_row_by_row_scenario_table(res.detail, res.params, res.horizon, sim_date=res.sim_date)
    if _active_fc_t4:
        cf5_prod_df, cf5_sum_df = build_5y_product_cashflow_forecast(
            full_row_table,
            getattr(res, "balance_sheet_df", None),
            getattr(res, "income_statement_df", None),
            _active_fc_t4,
        )
    else:
        cf5_prod_df, cf5_sum_df = pd.DataFrame(), pd.DataFrame()

    if len(t4_cache) >= 16:
        try:
            t4_cache.pop(next(iter(t4_cache)))
        except StopIteration:
            pass
    bundle = {
        "fig_lad": fig_lad,
        "full_row_table": full_row_table,
        "cf5_prod_df": cf5_prod_df,
        "cf5_sum_df": cf5_sum_df,
    }
    t4_cache[t4_sig] = bundle
    return bundle, _active_fc_t4


@st.fragment
def _render_sec04_liquidity(ctx, res):
    """Section 04: Collapsible Liquidity Maturity Ladder & Multi-Year Cash Flow Chart."""
    if not render_collapsible_section(
        "05",
        "Liquidity Horizon & Cash Flow Forecast",
        "Maturity bucket cash flows and multi-year forecasted principal & interest inflows vs. outflows.",
        "Liquidity",
        state_key="dash_sec_04_liquidity",
        default_expanded=False,
    ):
        return

    cached_t4, _active_fc_t4 = _get_tab4_data(ctx, res)
    fig_lad = cached_t4["fig_lad"]
    cf5_sum_df = cached_t4["cf5_sum_df"]

    c_l1, c_l2 = st.columns(2)
    with c_l1:
        if fig_lad is not None:
            with st.container(border=True):
                st.plotly_chart(fig_lad, use_container_width=True, key="dash_fig_liquidity_ladder", config={"displayModeBar": False})
    with c_l2:
        fig_cf5 = _build_5y_cashflow_chart(cf5_sum_df, _active_fc_t4)
        if fig_cf5 is not None:
            with st.container(border=True):
                st.plotly_chart(fig_cf5, use_container_width=True, key="dash_fig_cf5_forecast", config={"displayModeBar": False})
    render_section_collapse_footer("dash_sec_04_liquidity", "Collapse Liquidity Forecast")


@st.fragment
def _render_sec05_row_by_row(ctx, res):
    """Section 05: Collapsible Detailed Row-by-Row Scenario Impact Audit & Live-Formula Excel Export."""
    if not render_collapsible_section(
        "06",
        "Detailed Row-by-Row Scenario Impact Audit",
        "Position-level repricing, accrual, valuation & MTM audit table with live-formula Excel export.",
        "Audit & Excel",
        state_key="dash_sec_05_rowbyrow",
        default_expanded=False,
    ):
        return

    cached_t4, _ = _get_tab4_data(ctx, res)
    full_row_table = cached_t4["full_row_table"]

    with st.container(border=True):
        show_df(full_row_table, height=440)
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        _render_excel_export_section(ctx, res, full_row_table)
    render_section_collapse_footer("dash_sec_05_rowbyrow", "Collapse Row-by-Row Audit")


def page_dashboard(ctx, history):
    """Main entry point for rendering the Executive Dashboard page."""
    if ctx.positions.empty:
        st.warning("No positions loaded. Connect to the database in Data & Settings.")
        return

    res = None
    if not history.empty and not ctx.scenarios.empty:
        # 1. التحقق هل لدى المستخدم سيناريو حي مؤقت (غير صفري) من صفحة Scenarios
        cur_p = st.session_state.get("current_params") or {}
        has_live_draft = any(
            abs(float(cur_p.get(k, 0.0)) - float(SCENARIO_DEFAULTS.get(k, 0.0))) > 1e-9
            for k in SCENARIO_DEFAULTS
        )

        options = {}
        if has_live_draft:
            draft_name = st.session_state.get("current_scenario_name", "Custom Scenario")
            options[f"⚡ Live Session (Unsaved): {draft_name}"] = 0

        # 2. ترتيب السيناريوهات المحفوظة:
        # ascending=False -> يبدأ بأحدث سيناريو محفوظ (مثلاً آخر سيناريو أضفته)
        # ascending=True  -> يبدأ بأول سيناريو رسمي (NBE-SCN-01)
        for _, r in history.sort_values("scenario_id", ascending=True).iterrows():
            sid = int(r["scenario_id"])
            scode = str(r.get("scenario_code") or f"ID-{sid}").strip()
            sname = str(r.get("scenario_name") or "Scenario").strip()
            options[f"{sname}"] = sid

        # 3. إتاحة الوضع الأساسي بدون صدمات في نهاية القائمة باسم مصرفي واضح
        if not has_live_draft:
            options["Baseline (No Market Shocks)"] = 0

        option_labels = list(options.keys())
        # إذا كانت القيمة المحفوظة سابقاً في الجلسة لم تعد موجودة في القائمة نعيدها لأول خيار ذكي
        if st.session_state.get("dashboard_scenario_selector") not in option_labels:
            st.session_state["dashboard_scenario_selector"] = option_labels[2]

        choice = st.selectbox(
            "Scenario shown on the dashboard",
            option_labels,
            key="dashboard_scenario_selector",
        )
        if options[choice] != 0:
            row = ctx.scenarios[pd.to_numeric(ctx.scenarios["scenario_id"]) == options[choice]].iloc[0]
            res = evaluate_saved_scenario(ctx, row)

    if res is None:
        res = current_session_scenario(ctx)

    # Full-width (100%) Clean Scenario Summary Card
    scn_banner_html = (
        '<div class="scn-banner">'
        '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap: 12px;">'
        '<div>'
        f'<div class="scn-title">{res.name}</div>'
        f'<div class="scn-meta">Simulation date {res.sim_date:%Y-%m-%d} &nbsp;|&nbsp; Horizon {res.horizon} days '
        f'(to {(res.sim_date + pd.Timedelta(days=res.horizon)):%Y-%m-%d}) &nbsp;|&nbsp; EGP-equivalent</div>'
        '</div>'
        f'<div style="display:flex; align-items:center; gap: 6px; flex-wrap:wrap;">{active_driver_chips(res.params)}</div>'
        '</div>'
        '</div>'
    )
    st.markdown(scn_banner_html, unsafe_allow_html=True)

    _kpi_grid(res)

    # 01. Multi-Year Financial Statements (Collapsible — Expanded by default)
    if render_collapsible_section(
        "01",
        "Multi-Year Financial Statements",
        "Balance Sheet, Income Statement (Annual & Monthly), and Cash Flow Statement.",
        "BS · IS · CF",
        state_key="dash_sec_01_fs",
        default_expanded=True,
    ):
        _render_fs_tab(res)
        render_section_collapse_footer("dash_sec_01_fs", "Collapse Financial Statements")

    # 02. Earnings, Profitability & Stress Drivers + AI Briefing (Collapsible — Lazy)
    _render_tab2_overview(ctx, res)

    # 03. Portfolio Structure & Exposure Analytics (Collapsible — Lazy)
    if render_collapsible_section(
        "03",
        "Portfolio Structure & Exposure Analytics",
        "Balance shifts across portfolios, currency exposures, product families, and top sensitive positions.",
        "Balance Sheet Mix",
        state_key="dash_sec_03_portfolio",
        default_expanded=False,
    ):
        art_p = _get_sec03_artifacts(ctx, res)
        fig_portfolio = art_p["fig_portfolio"]
        fig_currency = art_p["fig_currency"]
        fig_donut = art_p["fig_donut"]
        fig_top = art_p["fig_top"]

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.plotly_chart(fig_portfolio, use_container_width=True, key="dash_fig_portfolio", config={"displayModeBar": False})
        with c2:
            if fig_currency is not None:
                with st.container(border=True):
                    st.plotly_chart(fig_currency, use_container_width=True, key="dash_fig_currency", config={"displayModeBar": False})

        c3, c4 = st.columns([1.0, 1.35])
        with c3:
            if fig_donut is not None:
                with st.container(border=True):
                    st.plotly_chart(fig_donut, use_container_width=True, key="dash_fig_family_donut", config={"displayModeBar": False})
        with c4:
            if fig_top is not None:
                with st.container(border=True):
                    st.plotly_chart(fig_top, use_container_width=True, key="dash_fig_top10_impact", config={"displayModeBar": False})
        render_section_collapse_footer("dash_sec_03_portfolio", "Collapse Portfolio Analytics")

    # 04. Product Profitability & Funds Transfer Pricing — FTP (Collapsible — Lazy)
    _render_sec04_ftp(ctx, res)

    # 05. Liquidity Horizon & Cash Flow Forecast (Collapsible — Lazy)
    _render_sec04_liquidity(ctx, res)

    # 06. Detailed Row-by-Row Scenario Impact Audit & Excel Export (Collapsible — Lazy)
    _render_sec05_row_by_row(ctx, res)

    # 07. Executive Report Builder — PDF & PowerPoint (Collapsible — Lazy)
    _render_report_export_section(ctx, res)