# ui.py
"""Main Streamlit application router, cached context builder, and NBE Sculpted Fusion Executive Shell."""
from contextlib import nullcontext
from datetime import date
import os
from types import SimpleNamespace

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import *
from calculations import prepare_inputs, valuation_rates
from database import connect_existing_database, load_alm_data
from scenarios import scenario_params_from_row, scenario_summary, template_values
from ui_common import CUSTOM_CSS, render_page_header, render_workspace_strip
from page_dashboard import page_dashboard
from page_scenarios import page_scenarios
from page_documentation import page_documentation
from page_system import page_system

try:
    from database import invalidate_alm_db_cache
except ImportError:
    def invalidate_alm_db_cache() -> None:
        pass

try:
    from ui_common import clear_scenario_result_cache
except ImportError:
    def clear_scenario_result_cache() -> None:
        st.session_state.pop("_scenario_result_cache", None)


_WORKSPACE_META = {
    "Dashboard": (
        "Executive Overview",
        "ALCO Executive Dashboard",
        "Real-time ALM KPIs, multi-year financial statements & AI insights.",
    ),
    "Scenarios": (
        "Stress Testing Lab",
        "Scenario Builder & Comparator",
        "Configure 10 macro & market shocks and compare scenarios side-by-side.",
    ),
    "Documentation": (
        "Documentation as Code",
        "Technical Reference & Methodology",
        "Live-synced architecture, 24-KPI formulas, SQL schema & environment setup.",
    ),
    "Data & Settings": (
        "System Administration",
        "Database & AI Settings",
        "Configure MySQL connectivity and Online/Offline AI engines.",
    ),
}

_DEFAULT_NAV_ICONS = {
    "Dashboard": "◈",
    "Scenarios": "⟁",
    "Documentation": "▤",
    "Data & Settings": "⚙",
}


def _init_state():
    """Initialize required Streamlit session_state keys using dynamic defaults from config.py."""
    defaults = {
        "db_host": DB_HOST,
        "db_port": int(DB_PORT),
        "db_name": DB_NAME,
        "db_user": DB_USER,
        "active_template": "Combined Stress Scenario",
        "builder_values": template_values("Combined Stress Scenario"),
        "current_params": dict(SCENARIO_DEFAULTS),
        "current_simulation_date": date.today(),
        "current_horizon_days": DEFAULT_HORIZON_DAYS,
        "current_scenario_name": "Combined Stress Scenario",
        "current_scenario_description": "",
        "ollama_host": OLLAMA_HOST,
        "ollama_model": OLLAMA_MODEL,
        "selected_page": "Dashboard",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _resolve_active_fx_gold_shocks(ctx, history: pd.DataFrame, selected_page: str):
    """
    Resolve `(fx_shock_pct, gold_shock_pct, base_as_of)` for the currently active scenario
    so the top header USD/EGP & Gold 24K Before -> After strip stays 100% synced with the page.
    """
    cur_p = st.session_state.get("current_params") or {}
    has_live_draft = any(
        abs(float(cur_p.get(k, 0.0)) - float(SCENARIO_DEFAULTS.get(k, 0.0))) > 1e-9
        for k in SCENARIO_DEFAULTS
    )

    # On Scenarios page, reflect live builder inputs immediately
    if selected_page == "Scenarios":
        fx_s = float(st.session_state.get("builder_param_fx_shock_pct", cur_p.get("fx_shock_pct", 0.0)) or 0.0)
        gld_s = float(st.session_state.get("builder_param_gold_shock_pct", cur_p.get("gold_shock_pct", 0.0)) or 0.0)
        if st.session_state.get("workspace_template_selector") == "Base Case":
            return 0.0, 0.0, None
        return fx_s, gld_s, None

    # On Dashboard (and other pages), mirror the exact scenario selected in dashboard_scenario_selector
    if history is not None and not history.empty and ctx.scenarios is not None and not ctx.scenarios.empty:
        options = {}
        if has_live_draft:
            draft_name = st.session_state.get("current_scenario_name", "Custom Scenario")
            options[f"⚡ Live Session (Unsaved): {draft_name}"] = 0
        for _, r in history.sort_values("scenario_id", ascending=True).iterrows():
            sid = int(r["scenario_id"])
            sname = str(r.get("scenario_name") or "Scenario").strip()
            options[sname] = sid
        if not has_live_draft:
            options["Baseline (No Market Shocks)"] = 0

        choice = st.session_state.get("dashboard_scenario_selector")
        if choice not in options and options:
            choice = next(iter(options.keys()))

        chosen_sid = options.get(choice, 0)
        if chosen_sid != 0:
            match = ctx.scenarios[pd.to_numeric(ctx.scenarios["scenario_id"], errors="coerce") == chosen_sid]
            if not match.empty:
                row = match.iloc[0]
                sp = scenario_params_from_row(row)
                return (
                    float(sp.get("fx_shock_pct", 0.0) or 0.0),
                    float(sp.get("gold_shock_pct", 0.0) or 0.0),
                    row.get("base_as_of_datetime"),
                )

    return float(cur_p.get("fx_shock_pct", 0.0) or 0.0), float(cur_p.get("gold_shock_pct", 0.0) or 0.0), None


def _build_fx_gold_before_after_ticker(market_data: pd.DataFrame, fx_shock_pct: float, gold_shock_pct: float, base_as_of=None) -> list:
    """Build USD/EGP and GOLD 24K (Before -> After + Shock %) ticker items (no CBE Rate)."""
    items = []
    if market_data is None or market_data.empty:
        return items
    try:
        vr = valuation_rates(market_data, as_of=base_as_of)
        if not vr.empty:
            imap = dict(zip(vr["instrument_code"].astype(str).str.upper(), vr["market_rate"]))
            usd_b = imap.get("FX_USD_EGP")
            g24_b = imap.get("GOLD_24K_EGP")
            g21_b = imap.get("GOLD_21K_EGP")

            if usd_b is not None and pd.notna(usd_b) and float(usd_b) > 0:
                u0 = float(usd_b)
                u1 = u0 * (1.0 + float(fx_shock_pct) / 100.0)
                items.append({
                    "label": "USD / EGP",
                    "before": f"{u0:,.2f}",
                    "after": f"{u1:,.2f}",
                    "pct": float(fx_shock_pct),
                })
            if g24_b is not None and pd.notna(g24_b) and float(g24_b) > 0:
                g0 = float(g24_b)
                g1 = g0 * (1.0 + float(gold_shock_pct) / 100.0)
                items.append({
                    "label": "GOLD 24K",
                    "before": f"{g0:,.0f}",
                    "after": f"{g1:,.0f}",
                    "pct": float(gold_shock_pct),
                })
            if g21_b is not None and pd.notna(g21_b) and float(g21_b) > 0:
                g21_0 = float(g21_b)
                g21_1 = g21_0 * (1.0 + float(gold_shock_pct) / 100.0)
                items.append({
                    "label": "GOLD 21K",
                    "before": f"{g21_0:,.0f}",
                    "after": f"{g21_1:,.0f}",
                    "pct": float(gold_shock_pct),
                })
    except Exception:
        pass
    return items


@st.cache_data(ttl=max(int(globals().get("DATA_CACHE_TTL_SECONDS", 1800) or 1800), 1800), show_spinner=False, max_entries=8)
def _cached_prepare_context_data(_engine, host: str, port: int, db_name: str, user: str, cache_ver: int) -> dict:
    """Server-wide shared cache for loaded SQL tables, `prepare_inputs`, and `scenario_summary`."""
    data = load_alm_data(_engine)
    positions = data.get("positions_flat", pd.DataFrame())
    cashflows = data.get("cashflows_flat", pd.DataFrame())
    market_data = data.get("market_data_raw", pd.DataFrame())
    fs_flat = data.get("fs_flat_raw", pd.DataFrame())
    scenarios = data.get("scenarios_raw", pd.DataFrame())
    runs = data.get("simulation_runs_raw", pd.DataFrame())
    results = data.get("simulation_results_raw", pd.DataFrame())
    source_notes = data.get("source_notes", {})

    prep = prepare_inputs(positions, cashflows, market_data, fs_flat=fs_flat)
    stamp = f"{len(positions)}_{len(cashflows)}_{len(market_data)}_{len(fs_flat)}_{len(scenarios)}_{cache_ver}"
    history = scenario_summary(scenarios) if not scenarios.empty else pd.DataFrame()

    return {
        "data": data,
        "positions": positions,
        "cashflows": cashflows,
        "market_data": market_data,
        "fs_flat": fs_flat,
        "scenarios": scenarios,
        "runs": runs,
        "results": results,
        "source_notes": source_notes,
        "prep": prep,
        "stamp": stamp,
        "history": history,
    }


def _build_context():
    """
    Connect to MySQL via cached engine and retrieve server-wide cached context (`@st.cache_data`)
    so every new browser tab, Incognito session, or Playwright run loads instantaneously.
    """
    host = st.session_state["db_host"]
    port = int(st.session_state["db_port"])
    db_name = st.session_state["db_name"]
    user = st.session_state["db_user"]
    password = get_secret("DB_PASSWORD", "")
    cache_ver = int(st.session_state.get("_alm_db_cache_ver", 0))

    engine = None
    db_connected = False
    connection_error = ""
    bundle = None

    try:
        engine = connect_existing_database(host, port, db_name, user, password)
        bundle = _cached_prepare_context_data(engine, host, port, db_name, user, cache_ver)
        db_connected = True
    except Exception as exc:
        connection_error = str(exc)

    if bundle is None:
        empty_df = pd.DataFrame()
        prep = prepare_inputs(empty_df, empty_df, empty_df, fs_flat=empty_df)
        ctx = SimpleNamespace(
            engine=engine, data={}, raw={}, positions=empty_df, cashflows=empty_df,
            market_data=empty_df, fs_flat=empty_df, scenarios=empty_df, runs=empty_df,
            results=empty_df, source_notes={}, prep=prep, stamp=f"offline_{cache_ver}",
        )
        return ctx, empty_df, db_connected, connection_error

    ctx = SimpleNamespace(
        engine=engine,
        data=bundle["data"],
        raw=bundle["data"],
        positions=bundle["positions"],
        cashflows=bundle["cashflows"],
        market_data=bundle["market_data"],
        fs_flat=bundle["fs_flat"],
        scenarios=bundle["scenarios"],
        runs=bundle["runs"],
        results=bundle["results"],
        source_notes=bundle["source_notes"],
        prep=bundle["prep"],
        stamp=bundle["stamp"],
    )
    return ctx, bundle["history"], db_connected, connection_error


def _render_unified_executive_header(
    selected: str,
    db_connected: bool,
    ticker_items: list,
):
    """
    Render ONE Interlocking White-to-Emerald S-Curve Executive Card:
      - Left Extended White Zone (60%):
          * Row 1: NBE Logo + Title + ALCO SUITE + Subtitle
          * Row 2: Live FX/Gold (USD, 24K, 21K Before -> After) + MySQL Connected + Docs ↗ + Compact Sync DB Pill
      - Right Raised Curved Emerald Terrace (40%):
          * 4 Clickable Glowing Circular Independent Page Buttons interlocked via smooth concave S-curve
      - Bottom Deep-Emerald Hero Deck (100%):
          * Active Page Title + Description + Frosted-Glass Decorative Column Chart
    """
    page_labels = list(PAGES.keys())
    ws_crumb, ws_title, ws_desc = _WORKSPACE_META.get(
        selected,
        (selected, selected, "National Bank of Egypt — Asset & Liability Management Workspace."),
    )
    short_labels = {
        "Dashboard": "Dashboard",
        "Scenarios": "Scenarios",
        "Documentation": "Documentation",
        "Data & Settings": "Settings",
    }

    status_label = "MySQL Connected" if db_connected else "Disconnected"
    docs_link = None

    st.markdown('<div id="nbe-top" style="position:relative; top:-24px; height:0;"></div>', unsafe_allow_html=True)

    try:
        sticky_ctx = st.container(key="nbe_sticky_topbar")
    except TypeError:
        sticky_ctx = nullcontext()

    with sticky_ctx:
        # Sticky Interlocking Top Row: [60% Extended White Zone] | [40% Raised Curved Emerald Terrace]
        col_white, col_terrace = st.columns([1.50, 1.00], gap="small", vertical_alignment="center")

        with col_white:
            try:
                white_ctx = st.container(key="nbe_white_zone")
            except TypeError:
                white_ctx = nullcontext()
            with white_ctx:
                # Clean Single-Row White Header: Brand left | Attached [MySQL Connected | ↻] pill right
                col_brand, col_db_grp = st.columns([5.35, 2.75], gap="small", vertical_alignment="center")
                with col_brand:
                    render_page_header(
                        APP_NAME,
                        "Deterministic Stress Testing • Financial Statements • AI Insights",
                        edition_label="",
                        mode="brand",
                    )
                with col_db_grp:
                    try:
                        db_grp_ctx = st.container(key="nbe_db_status_group")
                    except TypeError:
                        db_grp_ctx = nullcontext()
                    with db_grp_ctx:
                        if db_connected:
                            c_stat, c_sync = st.columns([4.2, 1.0], gap="small", vertical_alignment="center")
                            with c_stat:
                                render_page_header(
                                    APP_NAME,
                                    status=status_label,
                                    ticker_items=None,
                                    docs_url=docs_link,
                                    mode="telemetry",
                                )
                            with c_sync:
                                try:
                                    sync_ctx = st.container(key="nbe_top_sync_btn")
                                except TypeError:
                                    sync_ctx = nullcontext()
                                with sync_ctx:
                                    if st.button(
                                        "↻",
                                        key="unified_sync_db_btn",
                                        help="Sync DB — Reload latest positions, market rates & scenarios from MySQL",
                                        use_container_width=False,
                                    ):
                                        invalidate_alm_db_cache()
                                        _cached_prepare_context_data.clear()
                                        clear_scenario_result_cache()
                                        st.session_state.pop("_alm_ctx_bundle", None)
                                        st.session_state.pop("_ai_run_lookup_cache", None)
                                        st.rerun()
                        else:
                            render_page_header(
                                APP_NAME,
                                status=status_label,
                                ticker_items=None,
                                docs_url=docs_link,
                                mode="telemetry",
                            )

        with col_terrace:
            try:
                terrace_ctx = st.container(key="nbe_curve_terrace")
            except TypeError:
                terrace_ctx = nullcontext()
            with terrace_ctx:
                nav_cols = st.columns(len(page_labels), gap="small", vertical_alignment="center")
                for idx, page_label in enumerate(page_labels):
                    display_lbl = short_labels.get(page_label, page_label)
                    is_active = selected == page_label
                    with nav_cols[idx]:
                        if st.button(
                            display_lbl,
                            key=f"unified_nav_{page_label}",
                            type="primary" if is_active else "secondary",
                            use_container_width=True,
                        ):
                            if not is_active:
                                st.session_state["selected_page"] = page_label
                                st.rerun()

    # Scrollable Lower Deep-Emerald Hero Deck (Scrolls away naturally while Top Bar stays sticky)
    try:
        hero_ctx = st.container(key="nbe_hero_shell")
    except TypeError:
        hero_ctx = nullcontext()
    with hero_ctx:
        render_workspace_strip(
            workspace_name=ws_crumb,
            title=ws_title,
            description=ws_desc,
            show_decorative_chart=True,
            ticker_items=ticker_items,
        )


def main():
    """Main entry point for the Streamlit application."""
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout=PAGE_LAYOUT,
        initial_sidebar_state=INITIAL_SIDEBAR_STATE,
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"] {
    overflow-x: hidden !important;
}
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
}
@media (max-width: 1200px) {
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.75rem !important;
    }
}
@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem !important;
        padding-left: 0.65rem !important;
        padding-right: 0.65rem !important;
    }
    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 0.6rem !important;
    }
    [data-testid="column"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }
    .scn-banner {
        padding: 12px !important;
    }
    .scn-title {
        font-size: 1.15rem !important;
        line-height: 1.3 !important;
    }
    .scn-meta {
        font-size: 0.78rem !important;
    }
    [data-testid="stTabs"] [role="tablist"] {
        overflow-x: auto !important;
        flex-wrap: nowrap !important;
        -webkit-overflow-scrolling: touch;
        scrollbar-width: none;
    }
    [data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar {
        display: none;
    }
    [data-testid="stTabs"] button {
        white-space: nowrap !important;
        font-size: 0.85rem !important;
        padding: 0.4rem 0.75rem !important;
    }
    .js-plotly-plot, .plot-container {
        max-width: 100% !important;
    }
    .stButton > button, .stDownloadButton > button {
        width: 100% !important;
        min-height: 44px !important;
        font-size: 0.9rem !important;
    }
}
</style>
""", unsafe_allow_html=True)
    _init_state()

    ctx, history, db_connected, connection_error = _build_context()

    page_labels = list(PAGES.keys())
    selected = st.session_state.get("selected_page", "Dashboard")
    if selected not in page_labels:
        selected = page_labels[0]

    # Single source of truth for USD, Gold 24K & Gold 21K (Before -> After) in the top header
    fx_shock, gold_shock, base_as_of = _resolve_active_fx_gold_shocks(ctx, history, selected)
    ticker_items = _build_fx_gold_before_after_ticker(ctx.market_data, fx_shock, gold_shock, base_as_of=base_as_of)

    # Render Single Merged Executive Header (Brand + Market Ticker + Clickable Nav + Hero Deck)
    _render_unified_executive_header(selected, db_connected, ticker_items)

    # Render Active Workspace Page
    if selected == "Dashboard":
        page_dashboard(ctx, history)
    elif selected == "Scenarios":
        page_scenarios(ctx, history)
    elif selected == "Documentation":
        page_documentation(ctx)
    elif selected == "Data & Settings":
        page_system(ctx, db_connected, connection_error)
    else:
        page_dashboard(ctx, history)

    # Floating Back-to-Top button (100% native HTML smooth scroll + auto-clean URL hash)
    st.markdown(
        '<a href="#nbe-top" class="nbe-back-to-top" title="Back to Top" aria-label="Back to Top">↑</a>',
        unsafe_allow_html=True,
    )
    components.html(
        """
        <script>
        (function() {
            try {
                const win = window.parent;
                const cleanHash = () => {
                    if (win.location.hash === "#nbe-top") {
                        win.history.replaceState(null, "", win.location.pathname + win.location.search);
                    }
                };
                cleanHash();
                if (!win._nbeHashCleaner) {
                    win._nbeHashCleaner = true;
                    win.addEventListener("hashchange", () => setTimeout(cleanHash, 120));
                }
            } catch (e) {}
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def run_app():
    """Main application entry point for app.py runners."""
    main()


if __name__ == "__main__":
    run_app()
