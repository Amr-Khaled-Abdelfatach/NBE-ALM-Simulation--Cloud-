# page_scenarios.py
"""Scenarios page: create & run scenarios across all 10 database drivers, view saved scenarios, and compare results."""
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import *
from calculations import latest_market_date
from database import persist_simulation
from scenarios import (
    build_saved_template_values,
    build_scenario_parameters,
    individual_driver_to_params,
    parse_free_type_scenario_with_ollama,
    resolve_saved_template,
    scenario_params_from_row,
    template_values,
)
from ui_common import (
    evaluate_saved_scenario,
    format_large_number,
    kpi_card,
    render_emerald_switcher,
    render_section_banner,
    run_scenario,
    show_df,
    style_nbe_figure,
    tone_for,
)

_BUILDER_PREFIXES = (
    "builder_param_",
    "builder_individual",
    "builder_free_type_text",
    "builder_scenario_",
)


# ----------------------------------------------------------------------------
# Session state & template synchronization helpers
# ----------------------------------------------------------------------------
def apply_template(template_name: str):
    """Reset the scenario builder state to match the chosen template defaults."""
    st.session_state["active_template"] = template_name
    st.session_state["builder_values"] = template_values(template_name)
    st.session_state["scenario_action"] = "new"
    st.session_state.pop("ai_insight_dashboard_current", None)
    st.session_state.pop("ai_insight_dashboard_dashboard_current", None)
    for key in list(st.session_state.keys()):
        if str(key).startswith(_BUILDER_PREFIXES):
            del st.session_state[key]
    for key in ["free_type_text", "free_type_parsed", "free_type_parsed_source"]:
        st.session_state.pop(key, None)


def _on_template_change():
    """Callback triggered when the user selects a different scenario template."""
    apply_template(st.session_state["workspace_template_selector"])


def _load_saved_into_builder():
    """Populate the scenario builder widgets from a selected saved scenario row."""
    scen = st.session_state.get("_scenarios_raw")
    sname = st.session_state.get("builder_old_scenario")
    if scen is None or sname is None or scen.empty:
        return
    match = scen[scen["scenario_name"].astype(str) == str(sname)]
    if match.empty:
        return
    row = match.iloc[0]
    params = scenario_params_from_row(row)
    template = resolve_saved_template(str(row.get("scenario_type", "")))
    apply_template(template)
    st.session_state["scenario_action"] = "old"
    st.session_state["workspace_template_selector"] = template
    values = build_saved_template_values(template, params)
    st.session_state["builder_values"] = values
    for k in PARAM_SPECS:
        st.session_state[f"builder_param_{k}"] = float(values.get(k, SCENARIO_DEFAULTS[k]))
    if template == "Individual Parameter Scenario":
        label = values["individual_parameter"]
        st.session_state["builder_individual_parameter"] = label
        st.session_state[f"builder_individual_value_{INDIVIDUAL_DRIVERS[label]}"] = float(values["individual_value"])
    st.session_state["builder_scenario_name"] = str(row.get("scenario_name", ""))
    st.session_state["builder_scenario_description"] = str(row.get("description") or "")


def _on_run_mode_change():
    """Switch between creating a new scenario and rerunning an existing saved scenario."""
    if st.session_state.get("builder_run_mode") == "Rerun Saved Scenario":
        scen = st.session_state.get("_scenarios_raw")
        if scen is not None and not scen.empty and st.session_state.get("builder_old_scenario") is None:
            st.session_state["builder_old_scenario"] = str(scen["scenario_name"].dropna().iloc[0])
        _load_saved_into_builder()


def _set_horizon(days: int):
    """Update the simulation horizon in days when a preset button is clicked."""
    st.session_state["builder_horizon"] = int(days)


def _ensure_state(key: str, initial):
    """Initialize a session_state key only if it does not already exist."""
    if key not in st.session_state:
        st.session_state[key] = initial


def _number_param(container, key: str, values: dict) -> float:
    """Render a numeric input widget for a single scenario parameter from PARAM_SPECS."""
    label, unit, lo, hi, default, step, _group = PARAM_SPECS[key]
    wkey = f"builder_param_{key}"
    _ensure_state(wkey, float(min(max(float(values.get(key, default)), lo), hi)))
    return container.number_input(
        f"{label} ({unit})",
        min_value=float(lo),
        max_value=float(hi),
        step=float(step),
        key=wkey,
    )


def _param_grid(keys: list, values: dict, per_row: int = 3) -> dict:
    """Render a multi-column grid of numeric parameter inputs."""
    out = {}
    for i in range(0, len(keys), per_row):
        chunk = keys[i:i + per_row]
        for col, k in zip(st.columns(per_row), chunk):
            out[k] = _number_param(col, k, values)
    return out


# ----------------------------------------------------------------------------
# Tab 1: Create & Run Scenario
# ----------------------------------------------------------------------------
def _card_header(step_num: str, title: str, subtitle: str = "", badge: str = ""):
    """Render a clean institutional card header with emerald step badge."""
    sub_h = f'<div class="nbe-card-sub">{subtitle}</div>' if subtitle else ""
    bdg_h = f'<span class="nbe-pill-tag">{badge}</span>' if badge else ""
    st.markdown(
        '<div class="nbe-card-hdr">'
        '<div class="nbe-card-hdr-left">'
        f'<span class="nbe-step-badge">{step_num}</span>'
        f'<div><div class="nbe-card-title">{title}</div>{sub_h}</div>'
        '</div>'
        f'{bdg_h}'
        '</div>',
        unsafe_allow_html=True,
    )


@st.fragment
def _tab_create(ctx, history):
    """Render the [65% | 35%] Split-Screen Scenario Lab with instant side-by-side Live Result Preview."""
    st.session_state["_scenarios_raw"] = ctx.scenarios
    names = list(PREDEFINED_TEMPLATE_NAMES)
    _ensure_state("workspace_template_selector", st.session_state.get("active_template", "Combined Stress Scenario"))

    col_lab_left, col_lab_right = st.columns([1.85, 1.0], gap="medium", vertical_alignment="top")

    with col_lab_left:
        # Card 1 & 2 Side-by-Side: Template Selection + Simulation Window
        col_t, col_w = st.columns([1.0, 1.35], gap="small")

        with col_t:
            with st.container(border=True):
                _card_header("1", "Scenario Template", "Baseline, single-driver, or multi-factor", "Setup")
                st.selectbox("Scenario template", names, key="workspace_template_selector", on_change=_on_template_change, label_visibility="collapsed")
                active = st.session_state["workspace_template_selector"]
                if st.session_state.get("active_template") != active:
                    apply_template(active)
                template = SCENARIO_TEMPLATES[active]
                values = st.session_state["builder_values"]
                st.info(f"**{active}** — {template['description']}")

        with col_w:
            with st.container(border=True):
                _card_header("2", "Simulation Window", "Valuation date, horizon & run mode", "Horizon")
                m1, m2, m3 = st.columns(3)
                simulation_date = m1.date_input("Simulation date", value=date.today(), key="builder_simulation_date")
                _ensure_state("builder_horizon", DEFAULT_HORIZON_DAYS)
                horizon_days = m2.number_input("Horizon (days)", 1, 3650, step=1, key="builder_horizon")
                _ensure_state("builder_run_mode", "New Scenario")
                run_mode = m3.selectbox(
                    "Run mode",
                    ["New Scenario", "Rerun Saved Scenario"],
                    key="builder_run_mode",
                    on_change=_on_run_mode_change,
                )

                preset_cols = st.columns(len(HORIZON_PRESETS))
                for col, (label, days) in zip(preset_cols, HORIZON_PRESETS.items()):
                    col.button(label, key=f"horizon_preset_{days}", use_container_width=True, on_click=_set_horizon, args=(days,))

                existing_id = None
                if run_mode == "Rerun Saved Scenario":
                    if not history.empty:
                        saved_names = history["scenario_name"].astype(str).tolist()
                        _ensure_state("builder_old_scenario", saved_names[0] if saved_names else "")
                        selected_name = st.selectbox(
                            "Saved scenario",
                            saved_names,
                            key="builder_old_scenario",
                            on_change=_load_saved_into_builder,
                        )
                        match_row = history[history["scenario_name"].astype(str) == str(selected_name)]
                        if not match_row.empty:
                            existing_id = int(match_row["scenario_id"].values[0])
                    else:
                        st.warning("No saved scenarios are available.")

        # Card 3: Scenario Assumptions (10 Database Drivers)
        with st.container(border=True):
            _card_header("3", "Scenario Assumptions", "Adjust market, liquidity & macroeconomic stress shocks", f"{len(PARAM_SPECS)} Drivers")
            params = dict(SCENARIO_DEFAULTS)
            if active == "Base Case":
                st.caption("The base case has no stress assumptions.")
            elif active == "Individual Parameter Scenario":
                drivers = list(INDIVIDUAL_DRIVERS.keys())
                _ensure_state("builder_individual_parameter", values.get("individual_parameter", drivers[0]))
                c_d1, c_d2 = st.columns(2)
                driver = c_d1.selectbox("Driver to stress", drivers, key="builder_individual_parameter")
                key = INDIVIDUAL_DRIVERS[driver]
                label, unit, lo, hi, default, step, _g = PARAM_SPECS[key]
                vkey = f"builder_individual_value_{key}"
                _ensure_state(
                    vkey,
                    float(min(max(values.get("individual_value", 0.0) if values.get("individual_parameter") == driver else 0.0, lo), hi)),
                )
                value = c_d2.number_input(f"{label} ({unit})", min_value=float(lo), max_value=float(hi), step=float(step), key=vkey)
                params = individual_driver_to_params(driver, value)
            else:
                group_titles = {
                    "Market": "Market Shocks (Policy Rate, FX, Gold, Wholesale Funding Spread)",
                    "Balance sheet & liquidity": "Balance Sheet & Deposit Run-Off",
                    "Macro": "Macroeconomic Shocks (Inflation, Unemployment, GDP)",
                }
                for group, title in group_titles.items():
                    keys = [k for k in template["visible"] if k in PARAM_SPECS and PARAM_SPECS[k][6] == group]
                    if keys:
                        st.markdown(f"**{title}**")
                        params.update(_param_grid(keys, values, min(len(keys), 4)))

        params = build_scenario_parameters(params)

        # Card 4: Name, Run & Save
        with st.container(border=True):
            _card_header("4", "Name, Run & Persist to MySQL", "Save this scenario run for ALCO reporting & comparison", "Execute")
            n_col1, n_col2 = st.columns([1.1, 1.4])
            _ensure_state("builder_scenario_name", f"{active} - {simulation_date}")
            scenario_name = n_col1.text_input("Scenario name", key="builder_scenario_name")
            scenario_description = n_col2.text_input(
                "Description (optional)",
                placeholder="Optional business context or ALCO committee note...",
                key="builder_scenario_description",
            )

            st.session_state.update({
                "current_params": params,
                "current_simulation_date": simulation_date,
                "current_horizon_days": int(horizon_days),
                "current_scenario_name": scenario_name,
                "current_scenario_description": scenario_description,
            })
            res = run_scenario(ctx, params, simulation_date, int(horizon_days))

            c1, c2 = st.columns([2.2, 1.0])
            run_clicked = c1.button(
                "▶ Run & Save Simulation",
                type="primary",
                use_container_width=True,
                disabled=ctx.engine is None,
            )
            if c2.button("↺ Reset Parameters", use_container_width=True):
                apply_template(active)
                st.rerun()

            if run_clicked:
                run_id, scenario_id, msgs = persist_simulation(
                    ctx.engine,
                    scenario_name,
                    template["scenario_type"],
                    simulation_date,
                    int(horizon_days),
                    params,
                    res.comparison,
                    res.risk,
                    scenario_description=scenario_description,
                    base_as_of_datetime=latest_market_date(ctx.market_data),
                    existing_scenario_id=existing_id,
                    ai_explanation=None,
                )
                st.session_state.update({
                    "last_run_id": run_id,
                    "last_scenario_id": scenario_id,
                    "last_save_messages": msgs,
                })
                if run_id:
                    st.session_state.pop("_alm_ctx_bundle", None)
                    st.session_state.pop("_scenario_result_cache", None)
                    st.session_state.pop("_ai_run_lookup_cache", None)
            for ok, msg in st.session_state.get("last_save_messages", []):
                (st.success if ok else st.warning)(msg)

    # Right Column (35%): Instant Split-Screen Live Result Preview
    with col_lab_right:
        with st.container(border=True):
            _card_header("✓", "Live Result Preview", "Real-time impact as you adjust shocks")
            b, a = res.before, res.after
            k = getattr(res, "kpis", {}) or {}

            cof_b = float(k.get("cof_fs_base", b.get("Cost of Funds %", 0.0)))
            cof_a = float(k.get("cof_fs_scn", a.get("Cost of Funds %", 0.0)))
            d_cof_bps = (cof_a - cof_b) * 100.0
            nsfr_b = float(k.get("nsfr_base", 0.0))
            nsfr_a = float(k.get("nsfr_scn", 0.0))
            d_nsfr = nsfr_a - nsfr_b
            roe_b = float(k.get("roe_base", 0.0))
            roe_a = float(k.get("roe_scn", 0.0))
            d_roe = roe_a - roe_b
            ldr_b = float(b.get("Loan Deposit %", 0.0))
            ldr_a = float(a.get("Loan Deposit %", 0.0))
            d_ldr = ldr_a - ldr_b

            # Row 1: NII & NIM %
            r1_c1, r1_c2 = st.columns(2, gap="small")
            with r1_c1:
                kpi_card(
                    "NII (HORIZON)",
                    format_large_number(a["NII"]),
                    f"{a['NII'] - b['NII']:+,.0f} EGP" if abs(a["NII"] - b["NII"]) > 1e-6 else None,
                    tone_for(a["NII"] - b["NII"], True),
                    f"Base: {format_large_number(b['NII'])}",
                )
            with r1_c2:
                d_nim = (a["NIM %"] - b["NIM %"]) * 100.0
                kpi_card(
                    "NIM %",
                    f"{a['NIM %']:.2f}%",
                    f"{d_nim:+.1f} bps" if abs(d_nim) > 1e-4 else None,
                    tone_for(d_nim, True),
                    f"Base: {b['NIM %']:.2f}%",
                )

            # Row 2: Cost of Funds & Total P&L Impact
            r2_c1, r2_c2 = st.columns(2, gap="small")
            with r2_c1:
                kpi_card(
                    "COST OF FUNDS %",
                    f"{cof_a:.2f}%",
                    f"{d_cof_bps:+.1f} bps" if abs(d_cof_bps) > 1e-4 else None,
                    tone_for(d_cof_bps, False),
                    f"Spread: {k.get('spread_scn', 0.0):.2f}%",
                )
            with r2_c2:
                kpi_card(
                    "TOTAL P&L IMPACT",
                    format_large_number(a["PnL Total Impact"]),
                    None,
                    tone_for(a["PnL Total Impact"], True),
                    f"Net Profit Δ: {k.get('delta_net_profit_mn', 0.0):+,.0f} M",
                )

            # Row 3: LCR Proxy (30D) & NSFR Proxy (Basel III)
            r3_c1, r3_c2 = st.columns(2, gap="small")
            with r3_c1:
                d_lcr = (a["CF LCR %"] - b["CF LCR %"]) if (pd.notna(a["CF LCR %"]) and pd.notna(b["CF LCR %"])) else 0.0
                kpi_card(
                    "LCR PROXY (30D)",
                    "N/A" if pd.isna(a["CF LCR %"]) else f"{a['CF LCR %']:,.1f}%",
                    f"{d_lcr:+.1f} pp" if abs(d_lcr) > 1e-4 else None,
                    tone_for(d_lcr, True),
                    f"Base: {b['CF LCR %']:,.1f}%" if pd.notna(b["CF LCR %"]) else "",
                )
            with r3_c2:
                kpi_card(
                    "NSFR PROXY",
                    f"{nsfr_a:,.1f}%",
                    f"{d_nsfr:+.2f} pp" if abs(d_nsfr) > 1e-4 else None,
                    tone_for(d_nsfr, True),
                    f"Base: {nsfr_b:,.1f}%",
                )

            # Row 4: ROE % & Loan / Deposit (LDR %)
            r4_c1, r4_c2 = st.columns(2, gap="small")
            with r4_c1:
                kpi_card(
                    "RETURN ON EQUITY",
                    f"{roe_a:.2f}%",
                    f"{d_roe:+.2f} pp" if abs(d_roe) > 1e-4 else None,
                    tone_for(d_roe, True),
                    f"ROA: {k.get('roa_scn', 0.0):.2f}%",
                )
            with r4_c2:
                kpi_card(
                    "LOAN / DEPOSIT (LDR)",
                    f"{ldr_a:.1f}%",
                    f"{d_ldr:+.1f} pp" if abs(d_ldr) > 1e-4 else None,
                    "neutral",
                    f"Base: {ldr_b:.1f}%",
                )

            st.markdown(
                '<hr style="border:none; border-top:1px solid #E6EFEA; margin:10px 0 10px 0;">',
                unsafe_allow_html=True,
            )
            m_b1, m_b2 = st.columns(2, gap="small")
            m_b1.metric("Total Assets (Mn)", f"{k.get('total_assets_scn_mn', 0.0):,.0f}", f"{k.get('total_assets_scn_mn', 0.0) - k.get('total_assets_base_mn', 0.0):+,.0f}")
            m_b2.metric("Total Liabilities (Mn)", f"{k.get('total_liab_scn_mn', 0.0):,.0f}", f"{k.get('total_liab_scn_mn', 0.0) - k.get('total_liab_base_mn', 0.0):+,.0f}", delta_color="inverse")

            m_b3, m_b4 = st.columns(2, gap="small")
            m_b3.metric("Total Equity (Mn)", f"{k.get('total_eq_scn_mn', 0.0):,.0f}", f"{k.get('total_eq_scn_mn', 0.0) - k.get('total_eq_base_mn', 0.0):+,.0f}")
            m_b4.metric("Net Profit (Mn)", f"{k.get('scn_net_profit_mn', 0.0):,.0f}", f"{k.get('delta_net_profit_mn', 0.0):+,.0f}")


# ----------------------------------------------------------------------------
# Tab 2: Saved Scenarios Inspector
# ----------------------------------------------------------------------------
def _tab_saved(ctx, history):
    """Display the table of saved scenarios and inspect any selected scenario's assumptions."""
    if history.empty:
        st.info("No saved scenarios found.")
        return
    show_df(history, height=280)
    names = history["scenario_name"].astype(str).tolist()
    selected_name = st.selectbox("Scenario name", names, key="history_scenario_name")
    row = ctx.scenarios[ctx.scenarios["scenario_name"].astype(str) == str(selected_name)]
    if row.empty:
        return
    params = scenario_params_from_row(row.iloc[0])
    st.markdown("##### Saved Assumptions")
    show_df(
        pd.DataFrame(
            [[PARAM_SPECS[k][0], v, PARAM_SPECS[k][1]] for k, v in params.items() if k in PARAM_SPECS],
            columns=["Parameter", "Value", "Unit"],
        )
    )


# ----------------------------------------------------------------------------
# Tab 3: Multi-Scenario Comparison (Dynamic Evaluation & Charts)
# ----------------------------------------------------------------------------
def _tab_compare(ctx, history):
    """Compare multiple saved scenarios side-by-side using unified engine evaluations."""
    if history.empty or ctx.scenarios.empty:
        st.info("No saved scenarios found.")
        return

    names = history["scenario_name"].astype(str).tolist()
    selected_names = st.multiselect("Scenarios to compare", names, default=[], key="comparison_scenarios")
    if not selected_names:
        return

    # Evaluate each selected saved scenario dynamically through the unified engine for 100% consistency
    comp_records = []
    for sname in selected_names:
        match = ctx.scenarios[ctx.scenarios["scenario_name"].astype(str) == str(sname)]
        if match.empty:
            continue
        s_row = match.iloc[0]
        sid = int(s_row["scenario_id"])
        scn_lbl = f"{sname} (ID {sid})"
        ev = evaluate_saved_scenario(ctx, s_row)
        for _, r in ev.comparison.iterrows():
            comp_records.append({
                "scenario_label": scn_lbl,
                "clean_metric": str(r["KPI"]),
                "scenario_value_num": float(r["After"]) if pd.notna(r["After"]) else np.nan,
                "unit": str(r["Unit"]),
            })
        # Also include key financial statement KPIs (ROE, ROA, NSFR, Cost-to-Income)
        k_ev = getattr(ev, "kpis", {}) or {}
        for extra_lbl, extra_val in [
            ("Return on Equity (ROE %)", k_ev.get("roe_scn")),
            ("Return on Assets (ROA %)", k_ev.get("roa_scn")),
            ("NSFR Proxy %", k_ev.get("nsfr_scn")),
            ("Cost-to-Income %", k_ev.get("cti_scn")),
        ]:
            if extra_val is not None and pd.notna(extra_val):
                comp_records.append({
                    "scenario_label": scn_lbl,
                    "clean_metric": extra_lbl,
                    "scenario_value_num": float(extra_val),
                    "unit": "%",
                })

    res = pd.DataFrame(comp_records).dropna(subset=["scenario_value_num"])
    if res.empty:
        st.info("No KPI results found for the selected scenarios.")
        return

    render_section_banner("02", "Multi-Scenario Visual Comparison", "Compare profitability, liquidity & valuation impacts across saved scenarios.", "Side-by-Side")
    with st.expander("📋 View Executive KPI Comparison Table", expanded=False):
        pivot = (
            res.pivot_table(index="clean_metric", columns="scenario_label", values="scenario_value_num", aggfunc="first")
            .reset_index()
            .rename(columns={"clean_metric": "Metric Name"})
        )
        show_df(pivot)

    is_pct = res["unit"].astype(str).str.contains("%") | res["clean_metric"].str.contains("%|NIM|LCR|NSFR|ROE|ROA", case=False, regex=True)

    # A. Percentage & Ratio Comparisons
    pct_df = res[is_pct].copy()
    if not pct_df.empty:
        st.markdown("---")
        st.markdown("##### Percentage & Ratio Scenario Comparisons")
        pct_kpis = pct_df["clean_metric"].unique()

        for i in range(0, len(pct_kpis), 2):
            cols = st.columns(2)
            for j in range(2):
                if i + j < len(pct_kpis):
                    kpi_name = pct_kpis[i + j]
                    sub_pct = pct_df[pct_df["clean_metric"] == kpi_name].drop_duplicates(subset=["scenario_label"]).copy()
                    sub_pct["Formatted_Pct"] = sub_pct["scenario_value_num"].apply(lambda x: f"{x:.2f}%")

                    with cols[j]:
                        st.markdown(f"**{kpi_name}**")
                        fig_pct = px.bar(
                            sub_pct,
                            x="scenario_label",
                            y="scenario_value_num",
                            color="scenario_label",
                            text="Formatted_Pct",
                            barmode="group",
                            color_discrete_sequence=NBE_PALETTE,
                        )
                        fig_pct = style_nbe_figure(fig_pct, 320)
                        fig_pct.update_traces(
                            textposition="outside",
                            cliponaxis=False,
                            textfont=dict(size=12, color="#111827"),
                        )
                        fig_pct.update_layout(
                            title="",
                            xaxis=dict(title="", showticklabels=True),
                            yaxis=dict(
                                title="Percentage (%)",
                                zeroline=True,
                                zerolinewidth=1.5,
                                zerolinecolor="#374151",
                            ),
                            showlegend=False,
                            margin=dict(l=50, r=20, t=35, b=40),
                            height=320,
                        )
                        st.plotly_chart(fig_pct, use_container_width=True, key=f"compare_pct_chart_{i}_{j}")

    # B. Financial Amount KPI Comparisons (dynamic Billion / Million scaling)
    amt = res[~is_pct].copy()
    amt["Formatted"] = amt["scenario_value_num"].apply(format_large_number)

    if not amt.empty:
        st.markdown("---")
        st.markdown("##### Financial Amount KPI Scenario Comparisons")
        kpis = amt["clean_metric"].unique()

        for i in range(0, len(kpis), 2):
            cols = st.columns(2)
            for j in range(2):
                if i + j < len(kpis):
                    kpi_name = kpis[i + j]
                    sub_df = amt[amt["clean_metric"] == kpi_name].drop_duplicates(subset=["scenario_label"]).copy()
                    if sub_df.empty:
                        continue

                    max_raw = float(sub_df["scenario_value_num"].abs().max())
                    if max_raw >= 1_000_000_000:
                        scale_div, y_title, y_suffix, tick_fmt = 1_000_000_000.0, "Billion EGP", " B", ",.2f"
                    else:
                        scale_div, y_title, y_suffix, tick_fmt = 1_000_000.0, "Million EGP", " M", ",.1f"

                    sub_df["Scaled_Val"] = sub_df["scenario_value_num"] / scale_div
                    max_abs = max(float(sub_df["Scaled_Val"].abs().max()), 1e-6)

                    def boost_val(v):
                        if v == 0 or pd.isna(v):
                            return 0.0
                        sign = 1.0 if v > 0 else -1.0
                        ratio = abs(v) / max_abs
                        boosted_ratio = max(ratio, 0.18) if ratio < 0.18 else ratio
                        return sign * boosted_ratio * max_abs

                    sub_df["Plot_Y"] = sub_df["Scaled_Val"].apply(boost_val) if len(sub_df) > 1 else sub_df["Scaled_Val"]

                    min_y = float(sub_df["Plot_Y"].min())
                    max_y = float(sub_df["Plot_Y"].max())
                    span = max(abs(min_y), abs(max_y), 1e-6)
                    upper_bound = max(max_y, 0.0) + (span * 0.35)
                    lower_bound = (min_y - (span * 0.35)) if min_y < 0 else 0.0

                    with cols[j]:
                        st.markdown(f"**{kpi_name}**")
                        fig = px.bar(
                            sub_df,
                            x="scenario_label",
                            y="Plot_Y",
                            color="scenario_label",
                            text="Formatted",
                            barmode="group",
                            color_discrete_sequence=NBE_PALETTE,
                        )
                        fig = style_nbe_figure(fig, 380)
                        fig.update_traces(
                            textposition="outside",
                            cliponaxis=False,
                            textfont=dict(size=12, color="#111827"),
                            hovertemplate="<b>%{x}</b><br>Value: %{text}<extra></extra>",
                        )
                        fig.update_layout(
                            title="",
                            xaxis=dict(title="", showticklabels=True),
                            yaxis=dict(
                                title=y_title,
                                range=[lower_bound, upper_bound],
                                tickformat=tick_fmt,
                                ticksuffix=y_suffix,
                                zeroline=True,
                                zerolinewidth=2,
                                zerolinecolor="#374151",
                            ),
                            showlegend=False,
                            margin=dict(l=60, r=20, t=40, b=40),
                            height=380,
                        )
                        st.plotly_chart(fig, use_container_width=True, key=f"compare_chart_amt_clean_{i}_{j}")


def page_scenarios(ctx, history):
    """Main entry point for the Scenarios page using Interactive Emerald Navigation Cards."""
    scn_opts = ["Create & Run", "Saved Scenarios", "Compare Scenarios"]
    active_scn = render_emerald_switcher(scn_opts, state_key="scn_active_card", container_key="nbe_em_switch_scn")
    if active_scn == scn_opts[0]:
        _tab_create(ctx, history)
    elif active_scn == scn_opts[1]:
        _tab_saved(ctx, history)
    else:
        _tab_compare(ctx, history)