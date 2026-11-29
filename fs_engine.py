# fs_engine.py
"""
Dynamic Multi-Year Financial Statements Engine (up to 5 Forecast Years: +1Y..+5Y):
  1. Balance Sheet (Comparative Historical + Base + Scenario + up to 5 Forecast Years)
  2. Income Statement — IFRS 18 (Annual + 12-Month Calendar-Day Breakdown per Forecast Year)
  3. Cash Flow Statement — IAS 7 Indirect Method (100% Articulated with BS & IS, CF_CHECK = 0.00)

100% Data-Driven & Deterministic (Capped Historical CAGR + Macro Drift, zero hardcoded dates/IDs).
"""
import calendar
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sqlalchemy import text

from config import DAYS_PER_YEAR

# Structural metadata for Balance Sheet line ordering and bilingual labels
BS_LINE_SPECS = [
    (1, "1. الأصول (ASSETS)", "BS_AST_CASH", "نقدية وأرصدة لدى البنك المركزي", "Cash & balances with CBE"),
    (2, "1. الأصول (ASSETS)", "BS_AST_BANKS", "أرصدة لدى البنوك (بالصافي)", "Due from banks (net)"),
    (3, "1. الأصول (ASSETS)", "BS_AST_FVTPL", "استثمارات بالقيمة العادلة خلال الأرباح والخسائر", "Investments at FVTPL (Gold)"),
    (4, "1. الأصول (ASSETS)", "BS_AST_LOANS", "قروض وتسهيلات للعملاء والبنوك (بالصافي)", "Loans & advances to customers (net)"),
    (5, "1. الأصول (ASSETS)", "BS_AST_DERIV", "مشتقات مالية", "Derivatives"),
    (6, "1. الأصول (ASSETS)", "BS_AST_FVOCI", "استثمارات بالقيمة العادلة خلال الدخل الشامل (FVOCI)", "Investments at FVOCI"),
    (7, "1. الأصول (ASSETS)", "BS_AST_REV_REPO", "عمليات شراء أذون خزانة مع التعهد بإعادة البيع", "Reverse repo"),
    (8, "1. الأصول (ASSETS)", "BS_AST_AMORT", "أدوات دين بالتكلفة المستهلكة", "Debt instruments at amortised cost"),
    (9, "1. الأصول (ASSETS)", "BS_AST_SUBS", "استثمارات في شركات تابعة وشقيقة", "Subsidiaries & associates"),
    (10, "1. الأصول (ASSETS)", "BS_AST_FIXED", "أصول ثابتة (بالصافي)", "Fixed assets"),
    (11, "1. الأصول (ASSETS)", "BS_AST_OTHER", "أصول أخرى وتسويات السيولة النقدية للسيناريو", "Other assets & scenario cash settlement"),
    (12, "1. الأصول (ASSETS)", "BS_TOT_ASSETS", "إجمالي الأصول (Total Assets)", "Total Assets"),

    (13, "2. الالتزامات (LIABILITIES)", "BS_LIAB_BANKS", "أرصدة مستحقة للبنوك", "Due to banks"),
    (14, "2. الالتزامات (LIABILITIES)", "BS_LIAB_REPO", "عمليات بيع أذون خزانة مع التزام إعادة الشراء (Repo)", "Repo agreements"),
    (15, "2. الالتزامات (LIABILITIES)", "BS_LIAB_DEP", "ودائع العملاء", "Customer deposits"),
    (16, "2. الالتزامات (LIABILITIES)", "BS_LIAB_BORROW", "قروض أخرى (تمويل خارجي بالعملة)", "Other borrowings (Wholesale FX)"),
    (17, "2. الالتزامات (LIABILITIES)", "BS_LIAB_OTHER", "التزامات أخرى", "Other liabilities"),
    (18, "2. الالتزامات (LIABILITIES)", "BS_LIAB_TAX", "التزامات ضرائب الدخل الجارية", "Current tax liabilities"),
    (19, "2. الالتزامات (LIABILITIES)", "BS_LIAB_PROV", "مخصصات أخرى", "Other provisions"),
    (20, "2. الالتزامات (LIABILITIES)", "BS_LIAB_RETIR", "التزامات مزايا التقاعد", "Retirement benefit obligations"),
    (21, "2. الالتزامات (LIABILITIES)", "BS_TOT_LIAB", "إجمالي الالتزامات (Total Liabilities)", "Total Liabilities"),

    (22, "3. حقوق الملكية (EQUITY)", "BS_EQ_CAP", "رأس المال المدفوع", "Paid-up capital"),
    (23, "3. حقوق الملكية (EQUITY)", "BS_EQ_RES", "احتياطيات", "Reserves"),
    (24, "3. حقوق الملكية (EQUITY)", "BS_EQ_SUB_LOAN", "فروق القيمة الاسمية للقرض المساند من البنك المركزي", "CBE subordinated loan PV difference"),
    (25, "3. حقوق الملكية (EQUITY)", "BS_EQ_FVOCI", "احتياطي القيمة العادلة (الدخل الشامل الآخر)", "FVOCI reserve"),
    (26, "3. حقوق الملكية (EQUITY)", "BS_EQ_NET_PROFIT", "صافي أرباح الفترة / العام", "Net profit for the year"),
    (27, "3. حقوق الملكية (EQUITY)", "BS_EQ_RETAINED", "أرباح محتجزة", "Retained earnings"),
    (28, "3. حقوق الملكية (EQUITY)", "BS_TOT_EQ", "إجمالي حقوق الملكية (Total Equity)", "Total Equity"),

    (29, "4. المطابقة والتوازن (RECONCILIATION)", "BS_TOT_LIAB_EQ", "إجمالي الالتزامات وحقوق الملكية", "Total Liabilities & Equity"),
    (30, "4. المطابقة والتوازن (RECONCILIATION)", "BS_CHECK", "فحص التوازن (الأصول − الالتزامات وحقوق الملكية)", "Balance Check (Must = 0.00)"),
    (31, "5. الالتزامات العرضية (OFF-BALANCE SHEET)", "BS_OFF_CONTINGENT", "التزامات عرضية (خطابات ضمان واعتمادات)", "Contingent liabilities (LGs & LCs)"),
]

IS_LINE_SPECS = [
    # 1. Operating Activities (أنشطة التشغيل)
    (1, "1. أنشطة التشغيل (OPERATING ACTIVITIES)", "IS_INT_INC", "عائد القروض والإيرادات المشابهة", "Interest income from loans & similar", "ENGINE"),
    (2, "1. أنشطة التشغيل (OPERATING ACTIVITIES)", "IS_INT_EXP", "تكلفة الودائع والتكاليف المشابهة", "Interest expense on deposits & similar", "ENGINE"),
    (3, "1. أنشطة التشغيل (OPERATING ACTIVITIES)", "IS_NII", "صافي الدخل من العائد (Net Interest Income)", "Net Interest Income (NII)", "SUBTOTAL"),
    (4, "1. أنشطة التشغيل (OPERATING ACTIVITIES)", "IS_NET_FEE", "صافي الدخل من الأتعاب والعمولات", "Net fee & commission income", "SQL"),
    (5, "1. أنشطة التشغيل (OPERATING ACTIVITIES)", "IS_TRADING", "صافي دخل المتاجرة وفروق تقييم العملات والذهب", "Net trading & FX/Gold revaluation", "HYBRID"),
    (6, "1. أنشطة التشغيل (OPERATING ACTIVITIES)", "IS_ECL_CHARGE", "عبء الخسائر الائتمانية المتوقعة (ECL)", "Expected credit loss (ECL) charge", "HYBRID"),
    (7, "1. أنشطة التشغيل (OPERATING ACTIVITIES)", "IS_GA_EXP", "مصروفات عمومية وإدارية", "General & administrative expenses", "SQL"),
    (8, "1. أنشطة التشغيل (OPERATING ACTIVITIES)", "IS_OTHER_OP", "إيرادات (مصروفات) تشغيل أخرى", "Other operating income / (expense)", "SQL"),
    (9, "1. أنشطة التشغيل (OPERATING ACTIVITIES)", "IS_OP_PROFIT", "صافي ربح التشغيل (Operating Profit — IFRS 18)", "Operating Profit", "SUBTOTAL"),

    # 2. Investing Activities (أنشطة الاستثمار)
    (10, "2. أنشطة الاستثمار (INVESTING ACTIVITIES)", "IS_DIVIDENDS", "توزيعات أرباح استثمارات مالية", "Dividend income from investments", "SQL"),
    (11, "2. أنشطة الاستثمار (INVESTING ACTIVITIES)", "IS_INV_GAINS", "أرباح (خسائر) استثمارات مالية", "Gains / (losses) on financial investments", "HYBRID"),
    (12, "2. أنشطة الاستثمار (INVESTING ACTIVITIES)", "IS_NET_INVESTING", "صافي دخل (خسائر) أنشطة الاستثمار", "Net Investing Income / (Loss)", "SUBTOTAL"),
    (13, "2. أنشطة الاستثمار (INVESTING ACTIVITIES)", "IS_PBFIT", "الربح قبل التمويل وضرائب الدخل (IFRS 18)", "Profit Before Financing & Income Taxes", "SUBTOTAL"),

    # 3. Financing Activities (أنشطة التمويل)
    (14, "3. أنشطة التمويل (FINANCING ACTIVITIES)", "IS_FIN_COST", "تكلفة التمويل والقروض المساندة", "Financing & subordinated debt costs", "SQL"),
    (15, "3. أنشطة التمويل (FINANCING ACTIVITIES)", "IS_NET_FINANCING", "صافي دخل / (تكلفة) أنشطة التمويل", "Net Financing Income / (Expense)", "SUBTOTAL"),
    (16, "3. أنشطة التمويل (FINANCING ACTIVITIES)", "IS_EBT", "أرباح العام قبل الضرائب (Profit Before Tax)", "Profit Before Income Tax (EBT)", "SUBTOTAL"),

    # 4. Income Taxes & Net Profit (ضرائب الدخل وصافي ربح العام)
    (17, "4. ضرائب الدخل وصافي ربح العام (TAX & NET PROFIT)", "IS_TAX", "مصروفات ضرائب الدخل", "Income tax expense", "HYBRID"),
    (18, "4. ضرائب الدخل وصافي ربح العام (TAX & NET PROFIT)", "IS_NET_PROFIT", "صافي أرباح العام بعد الضريبة (Net Profit)", "Net Profit After Tax", "TOTAL"),
]

# IAS 7 Statement of Cash Flows (Indirect Method — 100% Articulated with BS & IS)
CF_LINE_SPECS = [
    # 1. Operating Activities
    (1, "1. التدفقات النقدية من أنشطة التشغيل (OPERATING ACTIVITIES)", "CF_NP", "صافي ربح العام بعد الضريبة", "Net profit after tax", "LINK_IS"),
    (2, "1. التدفقات النقدية من أنشطة التشغيل (OPERATING ACTIVITIES)", "CF_ECL", "رد عبء الخسائر الائتمانية المتوقعة (غير نقدي)", "Add-back: Non-cash ECL charge", "LINK_IS"),
    (3, "1. التدفقات النقدية من أنشطة التشغيل (OPERATING ACTIVITIES)", "CF_CHG_LOANS", "صافي التغير في قروض وتسهيلات العملاء والبنوك", "Net change in loans & advances (cash movement)", "LINK_BS"),
    (4, "1. التدفقات النقدية من أنشطة التشغيل (OPERATING ACTIVITIES)", "CF_CHG_DEP", "صافي التغير في ودائع العملاء", "Net change in customer deposits", "LINK_BS"),
    (5, "1. التدفقات النقدية من أنشطة التشغيل (OPERATING ACTIVITIES)", "CF_CHG_DUE_BANKS", "صافي التغير في المستحق للبنوك وعمليات الريبو", "Net change in due to banks & repo agreements", "LINK_BS"),
    (6, "1. التدفقات النقدية من أنشطة التشغيل (OPERATING ACTIVITIES)", "CF_CHG_OP_WC", "صافي التغير في الأصول والالتزامات التشغيلية الأخرى", "Net change in other operating assets & liabilities", "LINK_BS"),
    (7, "1. التدفقات النقدية من أنشطة التشغيل (OPERATING ACTIVITIES)", "CF_NET_OP", "صافي التدفقات النقدية من أنشطة التشغيل (CFO)", "Net Cash Flows from Operating Activities", "SUBTOTAL"),

    # 2. Investing Activities
    (8, "2. التدفقات النقدية من أنشطة الاستثمار (INVESTING ACTIVITIES)", "CF_CHG_INV", "صافي التغير في الاستثمارات المالية (باستبعاد فروق FVOCI غير النقدية)", "Net change in financial investments (ex. non-cash FVOCI)", "LINK_BS"),
    (9, "2. التدفقات النقدية من أنشطة الاستثمار (INVESTING ACTIVITIES)", "CF_CHG_SUBS", "صافي التغير في الاستثمارات في شركات تابعة وشقيقة", "Net change in subsidiaries & associates", "LINK_BS"),
    (10, "2. التدفقات النقدية من أنشطة الاستثمار (INVESTING ACTIVITIES)", "CF_CHG_FIXED", "صافي الإضافات للأصول الثابتة", "Net additions to fixed assets", "LINK_BS"),
    (11, "2. التدفقات النقدية من أنشطة الاستثمار (INVESTING ACTIVITIES)", "CF_NET_INV", "صافي التدفقات النقدية من أنشطة الاستثمار (CFI)", "Net Cash Flows from Investing Activities", "SUBTOTAL"),

    # 3. Financing Activities
    (12, "3. التدفقات النقدية من أنشطة التمويل (FINANCING ACTIVITIES)", "CF_CHG_BORROW", "صافي التغير في القروض الأخرى والتمويل الخارجي", "Net change in other borrowings (Wholesale FX)", "LINK_BS"),
    (13, "3. التدفقات النقدية من أنشطة التمويل (FINANCING ACTIVITIES)", "CF_CHG_EQ_FIN", "التغير في رأس المال والاحتياطيات وتوزيعات الأرباح", "Capital, reserves, subordinated loan & distributions", "LINK_BS"),
    (14, "3. التدفقات النقدية من أنشطة التمويل (FINANCING ACTIVITIES)", "CF_NET_FIN", "صافي التدفقات النقدية من أنشطة التمويل (CFF)", "Net Cash Flows from Financing Activities", "SUBTOTAL"),

    # 4. Cash & Bank Liquidity Reconciliation
    (15, "4. صافي التغير وأرصدة النقدية لدى المركزي والبنوك (CASH RECONCILIATION)", "CF_NET_CHG", "صافي الزيادة / (النقص) في النقدية وأرصدة البنوك", "Net increase / (decrease) in Cash & Due from Banks", "SUBTOTAL"),
    (16, "4. صافي التغير وأرصدة النقدية لدى المركزي والبنوك (CASH RECONCILIATION)", "CF_OPEN_CASH", "النقدية وأرصدة لدى المركزي والبنوك — أول العام", "Opening Cash, CBE & Due from Banks", "LINK_BS"),
    (17, "4. صافي التغير وأرصدة النقدية لدى المركزي والبنوك (CASH RECONCILIATION)", "CF_CLOSE_CASH", "النقدية وأرصدة لدى المركزي والبنوك — آخر العام", "Closing Cash, CBE & Due from Banks", "TOTAL"),
    (18, "4. صافي التغير وأرصدة النقدية لدى المركزي والبنوك (CASH RECONCILIATION)", "CF_CHECK", "فحص مطابقة النقدية مع الميزانية (Must = 0.00)", "Reconciliation Check vs. Balance Sheet (Must = 0.00)", "CHECK"),
]

_MONTH_ABBRS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_fs_flat_from_db(engine) -> pd.DataFrame:
    """Load `financial_statements_flat` directly from MySQL."""
    if engine is None:
        return pd.DataFrame()
    try:
        q = text(
            "SELECT report_date, period_type, statement_type, section_name, line_code, "
            "line_name_ar, line_name_en, amount_egp_mn, display_order "
            "FROM financial_statements_flat ORDER BY display_order, report_date"
        )
        df = pd.read_sql(q, engine)
        if not df.empty:
            df["report_date_str"] = pd.to_datetime(df["report_date"]).dt.strftime("%Y-%m-%d")
        return df
    except Exception:
        return pd.DataFrame()


def _period_annualization_multiplier(period_type: str, report_dt: pd.Timestamp = None) -> Tuple[float, float]:
    """Return `(elapsed_year_fraction, annualization_multiplier)` for any SQL `period_type`."""
    pt_u = str(period_type or "").strip().upper()
    if pt_u == "18M":
        return 1.50, 12.0 / 18.0
    if pt_u in ("FY", "12M", "ANNUAL"):
        return 1.00, 1.0
    if pt_u in ("9M",):
        return 0.75, 12.0 / 9.0
    if pt_u in ("6M", "H1"):
        return 0.50, 2.0
    if pt_u in ("3M", "Q1", "Q2", "Q3", "Q4"):
        return 0.25, 4.0
    if report_dt is not None and pd.notna(report_dt):
        if report_dt.month == 12 and report_dt.day == 31:
            return 1.00, 1.0
        elapsed = max(min(report_dt.month / 12.0, 1.0), 1.0 / 12.0)
        return elapsed, 1.0 / elapsed
    return 1.00, 1.0


def _resolve_dynamic_periods(fs_df: pd.DataFrame, max_hist_window: int = 3, max_fcst_window: int = 5) -> dict:
    """
    Inspect `financial_statements_flat` to dynamically determine:
      - ALL historical Balance Sheet dates (`all_bs_dates`)
      - Up to `max_hist_window` (3) annual historical dates before the latest reporting year (`hist_dates`, `hist_cols`)
      - Latest reporting date (`base_date_str`, `bs_base_col`)
      - Up to `max_fcst_window` (5) forecasted future years after the latest reporting year (`fcst_cols`: +1Y..+5Y)
    """
    if fs_df is not None and not fs_df.empty and "report_date" in fs_df.columns:
        df_tmp = fs_df.copy()
        df_tmp["dt"] = pd.to_datetime(df_tmp["report_date"], errors="coerce")
        bs_dates = sorted(df_tmp[df_tmp["statement_type"] == "BALANCE_SHEET"]["dt"].dropna().unique())
        if not bs_dates:
            bs_dates = sorted(df_tmp["dt"].dropna().unique())
    else:
        bs_dates = []

    if not bs_dates:
        d_base = pd.Timestamp.today().normalize()
        bs_dates = [d_base - pd.DateOffset(years=3), d_base - pd.DateOffset(years=2), d_base - pd.DateOffset(years=1), d_base]

    all_bs_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in bs_dates]

    # Group by calendar year, taking the latest reporting date within each calendar year
    df_yr = pd.DataFrame({"dt": [pd.Timestamp(d) for d in bs_dates]})
    df_yr["date_str"] = df_yr["dt"].dt.strftime("%Y-%m-%d")
    df_yr["year"] = df_yr["dt"].dt.year
    yearly_rep = df_yr.sort_values("dt").groupby("year", as_index=False).last()

    d_base = pd.Timestamp(yearly_rep.iloc[-1]["dt"])
    base_date_str = str(yearly_rep.iloc[-1]["date_str"])
    base_year = int(yearly_rep.iloc[-1]["year"])

    prior_df = yearly_rep.iloc[:-1].tail(max_hist_window)
    hist_dates = prior_df["date_str"].tolist()
    hist_years = [str(int(y)) for y in prior_df["year"].tolist()]

    # Also capture one extra prior date before hist_dates[0] for Cash Flow opening balance on hist_dates[0]
    pre_hist_date = None
    if len(yearly_rep) > len(prior_df) + 1:
        pre_hist_date = str(yearly_rep.iloc[-(len(prior_df) + 2)]["date_str"])

    # Pad if database has fewer than 2 prior years
    while len(hist_dates) < 2:
        fallback_dt = d_base - pd.DateOffset(years=(2 - len(hist_dates)))
        hist_dates.insert(0, fallback_dt.strftime("%Y-%m-%d"))
        hist_years.insert(0, str(fallback_dt.year))

    hist_cols = [f"{yr}A" for yr in hist_years]
    fcst_years = [str(base_year + k) for k in range(1, max_fcst_window + 1)]
    fcst_cols = [f"{yr}F" for yr in fcst_years]

    # Detect primary period_type on the latest date for the Income Statement
    is_base_pt = "6M"
    if fs_df is not None and not fs_df.empty:
        sub_is = fs_df[
            (fs_df["statement_type"] == "INCOME_STMT")
            & (pd.to_datetime(fs_df["report_date"], errors="coerce") == d_base)
        ]
        if not sub_is.empty:
            pts = [str(x).upper() for x in sub_is["period_type"].dropna().unique()]
            for pref in ("FY", "18M", "9M", "6M", "Q3", "Q2", "Q1"):
                if pref in pts:
                    is_base_pt = pref
                    break

    elapsed_frac, is_ann_mult = _period_annualization_multiplier(is_base_pt, d_base)
    is_interim_base = bool(elapsed_frac < 0.99)
    rem_frac = max(0.0, 1.0 - elapsed_frac)

    base_suffix = "E" if is_interim_base else "A"
    base_col_label = f"{base_year}{base_suffix}"

    return {
        "all_bs_dates": all_bs_dates,
        "pre_hist_date": pre_hist_date,
        "hist_dates": hist_dates,
        "hist_years": hist_years,
        "hist_cols": hist_cols,
        "fcst_years": fcst_years,
        "fcst_cols": fcst_cols,
        "max_fcst_years": int(max_fcst_window),
        # Backward-compatible keys
        "hist_date_1": hist_dates[-2],
        "hist_date_2": hist_dates[-1],
        "base_date_str": base_date_str,
        "hist_y1": hist_years[-2],
        "hist_y2": hist_years[-1],
        "base_year": str(base_year),
        "fcst_y1": fcst_years[0],
        "fcst_y2": fcst_years[1],
        "fcst_y3": fcst_years[2] if len(fcst_years) >= 3 else str(base_year + 3),
        "fcst_y4": fcst_years[3] if len(fcst_years) >= 4 else str(base_year + 4),
        "fcst_y5": fcst_years[4] if len(fcst_years) >= 5 else str(base_year + 5),
        "is_base_pt": is_base_pt,
        "is_interim_base": is_interim_base,
        "elapsed_frac": elapsed_frac,
        "rem_frac": rem_frac,
        "is_ann_mult": is_ann_mult,
        "hist_col_1": hist_cols[-2],
        "hist_col_2": hist_cols[-1],
        "bs_base_col": base_col_label,
        "is_base_header": base_col_label,
        "fcst_col_1": fcst_cols[0],
        "fcst_col_2": fcst_cols[1],
        "fcst_col_3": fcst_cols[2] if len(fcst_cols) >= 3 else f"{base_year + 3}F",
        "fcst_col_4": fcst_cols[3] if len(fcst_cols) >= 4 else f"{base_year + 4}F",
        "fcst_col_5": fcst_cols[4] if len(fcst_cols) >= 5 else f"{base_year + 5}F",
    }


def _lookup_sql_val(
    df: pd.DataFrame, line_code: str, report_date: str, period_type: Optional[str] = None
) -> float:
    """Fetch a single line item amount (in EGP Mn) from `financial_statements_flat`."""
    if df is None or df.empty or not report_date:
        return 0.0
    d_col = "report_date_str" if "report_date_str" in df.columns else "report_date"
    m = (df["line_code"] == line_code) & (df[d_col].astype(str).str.slice(0, 10) == str(report_date)[:10])
    if period_type:
        m = m & (df["period_type"] == period_type)
    sub = df.loc[m, "amount_egp_mn"]
    if not sub.empty:
        return float(sub.sum())
    return 0.0


def _compute_capped_cagr(
    y_h1: float,
    y_h2: float,
    y_base: float,
    span_2y: float = 2.0,
    span_1y: float = 1.0,
    min_g: float = -0.18,
    max_g: float = 0.25,
) -> float:
    """Compute a deterministic, sign-safe Capped Historical CAGR from (t-2, t-1, Base)."""
    y1 = float(y_h1 or 0.0)
    y2 = float(y_h2 or 0.0)
    yb = float(y_base or 0.0)

    if (y1 * yb) > 0.0 and abs(y1) > 1e-6:
        raw_g = (yb / y1) ** (1.0 / float(span_2y)) - 1.0
    elif (y2 * yb) > 0.0 and abs(y2) > 1e-6:
        raw_g = (yb / y2) ** (1.0 / float(span_1y)) - 1.0
    else:
        raw_g = 0.0

    return float(np.clip(raw_g, min_g, max_g))


def _project_full_year_balance_sheet_from_interim(
    bs_all_hist: Dict[str, Dict[str, float]],
    hist_dates: List[str],
    base_date_str: str,
    elapsed_frac: float,
    ann_net_profit_mn: float,
    macro_drift: float = 0.13,
) -> Dict[str, float]:
    """Project Full-Year End-of-Year Balance Sheet when latest SQL period is interim."""
    bs_interim = bs_all_hist.get(base_date_str, {})
    if elapsed_frac >= 0.99 or not hist_dates:
        return dict(bs_interim)

    rem_frac = max(0.0, 1.0 - elapsed_frac)
    d_h1 = hist_dates[-2] if len(hist_dates) >= 2 else hist_dates[0]
    d_h2 = hist_dates[-1]

    proj: Dict[str, float] = {}
    settled_equity_codes = {"BS_EQ_CAP", "BS_EQ_RES", "BS_EQ_SUB_LOAN", "BS_EQ_FVOCI", "BS_EQ_RETAINED"}

    for _, _, code, _, _ in BS_LINE_SPECS:
        if "TOT" in code or "CHECK" in code:
            continue
        v_cur = float(bs_interim.get(code, 0.0))

        if code == "BS_EQ_NET_PROFIT":
            proj[code] = float(ann_net_profit_mn)
        elif code in settled_equity_codes:
            proj[code] = v_cur
        else:
            v_h1 = float(bs_all_hist.get(d_h1, {}).get(code, 0.0))
            v_h2 = float(bs_all_hist.get(d_h2, {}).get(code, 0.0))
            implied_annual_g = _compute_capped_cagr(
                v_h1, v_h2, v_cur,
                span_2y=1.0 + float(elapsed_frac),
                span_1y=max(float(elapsed_frac), 0.25),
            )
            blended_annual_g = 0.65 * implied_annual_g + 0.35 * float(macro_drift)
            rem_step_g = np.clip(blended_annual_g * rem_frac, -0.12, 0.16)
            proj[code] = max(0.0, v_cur * (1.0 + rem_step_g))

    ast_1_10 = [c for o, _, c, _, _ in BS_LINE_SPECS if 1 <= o <= 10]
    liab_all = [c for o, _, c, _, _ in BS_LINE_SPECS if 13 <= o <= 20]
    eq_all = [c for o, _, c, _, _ in BS_LINE_SPECS if 22 <= o <= 27]

    tot_liab = sum(proj.get(c, 0.0) for c in liab_all)
    tot_eq = sum(proj.get(c, 0.0) for c in eq_all)
    prelim_ast = sum(proj.get(c, 0.0) for c in ast_1_10)
    proj["BS_AST_OTHER"] = (tot_liab + tot_eq) - prelim_ast

    return proj


def _compute_position_line_scaling(
    pos_detail_df: pd.DataFrame, base_bs_sql: Dict[str, float]
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], float]:
    """Group active positions strictly by SQL `BS Line Code` and scale deltas to the full-year baseline."""
    pos_base_mn: Dict[str, float] = {}
    pos_scn_mn: Dict[str, float] = {}
    scaled_delta_mn: Dict[str, float] = {}

    if pos_detail_df is None or pos_detail_df.empty:
        return pos_base_mn, pos_scn_mn, scaled_delta_mn, 0.0

    df = pos_detail_df.copy()
    if "BS Line Code" in df.columns:
        df["_bs_code"] = df["BS Line Code"].fillna("UNMAPPED").astype(str).str.strip()
    elif "bs_line_code" in df.columns:
        df["_bs_code"] = df["bs_line_code"].fillna("UNMAPPED").astype(str).str.strip()
    else:
        df["_bs_code"] = "UNMAPPED"

    grp = df.groupby("_bs_code")[["Before Balance", "After Balance"]].sum() / 1e6
    for code, row in grp.iterrows():
        b_mn = float(row["Before Balance"])
        a_mn = float(row["After Balance"])
        pos_base_mn[code] = b_mn
        pos_scn_mn[code] = a_mn
        sql_b = float(base_bs_sql.get(code, 0.0))
        if b_mn > 1e-6 and sql_b > 0:
            pct_chg = (a_mn - b_mn) / b_mn
            scaled_delta_mn[code] = sql_b * pct_chg
        else:
            scaled_delta_mn[code] = a_mn - b_mn

    fvoci_mtm_scaled_mn = 0.0
    if "Accounting Class" in df.columns:
        fvoci_mask = df["Accounting Class"].astype(str).str.upper().eq("FVOCI")
    else:
        fvoci_mask = df["_bs_code"].eq("BS_AST_FVOCI")

    fvoci_pos_b_mn = float(df.loc[fvoci_mask, "Before Balance"].sum()) / 1e6
    fvoci_mtm_pos_mn = float(df.loc[fvoci_mask, "Investment MTM"].sum()) / 1e6
    sql_fvoci_b = float(base_bs_sql.get("BS_AST_FVOCI", 0.0))
    if fvoci_pos_b_mn > 1e-6 and sql_fvoci_b > 0:
        fvoci_mtm_scaled_mn = sql_fvoci_b * (fvoci_mtm_pos_mn / fvoci_pos_b_mn)
    else:
        fvoci_mtm_scaled_mn = fvoci_mtm_pos_mn

    return pos_base_mn, pos_scn_mn, scaled_delta_mn, fvoci_mtm_scaled_mn


def _deterministic_cagr_forecast_n_years(
    y_h1: float,
    y_h2: float,
    y_base_full: float,
    y_scn_full: float,
    n_years: int = 5,
    macro_drift: float = 0.13,
    hist_weight: float = 0.55,
    macro_weight: float = 0.45,
    damping: float = 0.92,
) -> List[float]:
    """
    Deterministic multi-year forecast (+1Y..+5Y) anchored on `y_scn_full`:
      g_capped  = clip(CAGR(y_h1 -> y_base) [fallback: y_h2 -> y_base], -18%, +25%)
      g_blended = 0.55 * g_capped + 0.45 * macro_drift
      Y_{t+k}   = Y_{t+k-1} * (1 + g_blended * (0.92 ** (k - 1)))
    Matches the live Excel formulas in `analytics.py` 100% identically.
    """
    if abs(float(y_scn_full or 0.0)) < 1e-3:
        return [0.0] * int(n_years)

    g_capped = _compute_capped_cagr(y_h1, y_h2, y_base_full)
    g_blended = float(hist_weight) * g_capped + float(macro_weight) * float(macro_drift)

    preds: List[float] = []
    cur = float(y_scn_full)
    for step in range(int(n_years)):
        step_g = g_blended * (float(damping) ** step)
        cur = cur * (1.0 + step_g)
        preds.append(float(cur))
    return preds


def _month_col_labels(fcst_col: str) -> Tuple[int, List[str], List[int]]:
    """Return `(year_int, ['Jan 26', ..., 'Dec 26'], [31, 28/29, ..., 31])` for a forecast column like `'2026F'`."""
    yr_digits = "".join(ch for ch in str(fcst_col) if ch.isdigit())
    yr = int(yr_digits) if len(yr_digits) == 4 else 2026
    short_yr = str(yr)[-2:]
    days = [calendar.monthrange(yr, m)[1] for m in range(1, 13)]
    labels = [f"{_MONTH_ABBRS[m - 1]} '{short_yr}" for m in range(1, 13)]
    return yr, labels, days


def _build_monthly_income_statement(
    df_is_multi: pd.DataFrame,
    fcst_cols: List[str],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, List[str]]]:
    """
    Build exact 12-month (Jan..Dec) IFRS 18 Income Statement breakdowns for each forecast year
    using exact calendar-day weights (days_in_month / days_in_year, handling leap years).
    Guarantees BOTH:
      - Sum(Jan..Dec) == Annual Forecast Total (exact to 0.00)
      - Every vertical IFRS 18 subtotal (NII, Operating Profit, PBFIT, EBT, Net Profit) holds inside every month.
    """
    monthly_by_year: Dict[str, pd.DataFrame] = {}
    month_cols_by_year: Dict[str, List[str]] = {}

    for fc in fcst_cols:
        if fc not in df_is_multi.columns:
            continue
        _yr, m_labels, m_days = _month_col_labels(fc)
        tot_days = float(sum(m_days))
        weights = [d / tot_days for d in m_days]
        month_cols_by_year[fc] = m_labels

        m_df = df_is_multi[["order", "section", "code", "name_ar", "name_en", "source"]].copy()
        ann_vals = pd.to_numeric(df_is_multi[fc], errors="coerce").fillna(0.0).values
        for m_lbl, w in zip(m_labels, weights):
            m_df[m_lbl] = ann_vals * w
        m_df[fc] = ann_vals
        monthly_by_year[fc] = m_df

    return monthly_by_year, month_cols_by_year


def _build_cash_flow_statement(
    df_bs_multi: pd.DataFrame,
    df_is_multi: pd.DataFrame,
    hist_cols: List[str],
    bs_base_col: str,
    fcst_cols: List[str],
    pre_hist_bs: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Build the IAS 7 Indirect Statement of Cash Flows articulated 100% with the Balance Sheet
    and Income Statement across Historical, Base, Scenario, and all 5 Forecast Years.
    Reconciles Closing Cash & Due from Banks (`BS_AST_CASH + BS_AST_BANKS`) with `CF_CHECK = 0.00`.
    """
    bs_idx = df_bs_multi.set_index("code")
    is_idx = df_is_multi.set_index("code")

    def _bs_col_dict(col_name: str) -> Dict[str, float]:
        if col_name not in bs_idx.columns:
            return {}
        return {str(k): float(v or 0.0) for k, v in bs_idx[col_name].items()}

    def _is_val(code: str, col_name: str) -> float:
        if code not in is_idx.index or col_name not in is_idx.columns:
            return 0.0
        return float(is_idx.loc[code, col_name] or 0.0)

    def _compute_cf_column(prev_bs: Dict[str, float], curr_bs: Dict[str, float], is_col: str) -> Dict[str, float]:
        if not prev_bs or not curr_bs:
            return {spec[2]: 0.0 for spec in CF_LINE_SPECS}

        def d(code: str) -> float:
            return float(curr_bs.get(code, 0.0)) - float(prev_bs.get(code, 0.0))

        np_val = _is_val("IS_NET_PROFIT", is_col)
        ecl_add = -_is_val("IS_ECL_CHARGE", is_col)  # IS_ECL_CHARGE is negative -> positive non-cash add-back

        # Operating Activities (ECL add-back + cash loan movement = -ΔBS_AST_LOANS)
        chg_loans = -d("BS_AST_LOANS") - ecl_add
        chg_dep = d("BS_LIAB_DEP")
        chg_due_banks = d("BS_LIAB_BANKS") + d("BS_LIAB_REPO")
        chg_op_wc = (
            (d("BS_LIAB_OTHER") + d("BS_LIAB_TAX") + d("BS_LIAB_PROV") + d("BS_LIAB_RETIR"))
            - (d("BS_AST_DERIV") + d("BS_AST_REV_REPO") + d("BS_AST_OTHER"))
        )
        net_op = np_val + ecl_add + chg_loans + chg_dep + chg_due_banks + chg_op_wc

        # Investing Activities (ex. non-cash FVOCI fair value reserve swings)
        chg_inv = -(d("BS_AST_FVTPL") + d("BS_AST_FVOCI") + d("BS_AST_AMORT")) + d("BS_EQ_FVOCI")
        chg_subs = -d("BS_AST_SUBS")
        chg_fixed = -d("BS_AST_FIXED")
        net_inv = chg_inv + chg_subs + chg_fixed

        # Financing Activities (Borrowings + Capital/Reserves/SubLoan + Retained/Distributions net of Net Profit)
        chg_borrow = d("BS_LIAB_BORROW")
        chg_eq_fin = (
            d("BS_EQ_CAP") + d("BS_EQ_RES") + d("BS_EQ_SUB_LOAN")
            + d("BS_EQ_RETAINED") + d("BS_EQ_NET_PROFIT")
            - np_val
        )
        net_fin = chg_borrow + chg_eq_fin

        net_chg = net_op + net_inv + net_fin
        open_cash = float(prev_bs.get("BS_AST_CASH", 0.0)) + float(prev_bs.get("BS_AST_BANKS", 0.0))
        close_cash = open_cash + net_chg
        bs_close_cash = float(curr_bs.get("BS_AST_CASH", 0.0)) + float(curr_bs.get("BS_AST_BANKS", 0.0))
        chk = round(close_cash - bs_close_cash, 2)

        return {
            "CF_NP": np_val,
            "CF_ECL": ecl_add,
            "CF_CHG_LOANS": chg_loans,
            "CF_CHG_DEP": chg_dep,
            "CF_CHG_DUE_BANKS": chg_due_banks,
            "CF_CHG_OP_WC": chg_op_wc,
            "CF_NET_OP": net_op,
            "CF_CHG_INV": chg_inv,
            "CF_CHG_SUBS": chg_subs,
            "CF_CHG_FIXED": chg_fixed,
            "CF_NET_INV": net_inv,
            "CF_CHG_BORROW": chg_borrow,
            "CF_CHG_EQ_FIN": chg_eq_fin,
            "CF_NET_FIN": net_fin,
            "CF_NET_CHG": net_chg,
            "CF_OPEN_CASH": open_cash,
            "CF_CLOSE_CASH": close_cash,
            "CF_CHECK": chk,
        }

    # Build period transition map: (cf_col_name, prev_bs_dict, curr_bs_dict, is_col_name)
    transitions = []
    for idx_h, hc in enumerate(hist_cols):
        prev_d = pre_hist_bs if idx_h == 0 else _bs_col_dict(hist_cols[idx_h - 1])
        transitions.append((hc, prev_d, _bs_col_dict(hc), hc))

    last_hist_d = _bs_col_dict(hist_cols[-1]) if hist_cols else {}
    transitions.append(("base_mn", last_hist_d, _bs_col_dict(bs_base_col), "base_mn"))
    transitions.append(("scn_mn", last_hist_d, _bs_col_dict("Scenario (After)"), "scn_mn"))

    for idx_f, fc in enumerate(fcst_cols):
        prev_col = "Scenario (After)" if idx_f == 0 else fcst_cols[idx_f - 1]
        transitions.append((fc, _bs_col_dict(prev_col), _bs_col_dict(fc), fc))

    col_results = {col_k: _compute_cf_column(p_d, c_d, is_k) for col_k, p_d, c_d, is_k in transitions}

    cf_rows = []
    for order, sec, code, name_ar, name_en, src in CF_LINE_SPECS:
        row = {
            "order": order,
            "section": sec,
            "code": code,
            "name_ar": name_ar,
            "name_en": name_en,
            "source": src,
        }
        for hc in hist_cols:
            row[hc] = col_results[hc].get(code, 0.0)
        vb = col_results["base_mn"].get(code, 0.0)
        vs = col_results["scn_mn"].get(code, 0.0)
        row["base_mn"] = vb
        row["scn_mn"] = vs
        row["delta_mn"] = vs - vb
        for fc in fcst_cols:
            row[fc] = col_results[fc].get(code, 0.0)
        cf_rows.append(row)

    return pd.DataFrame(cf_rows)


def build_financial_statements_and_kpis(
    pos_detail_df: pd.DataFrame,
    params: dict,
    before_dict: dict,
    after_dict: dict,
    horizon_days: int = 365,
    engine=None,
    fs_flat_df: Optional[pd.DataFrame] = None,
    macro_dict: Optional[dict] = None,
    vol_map: Optional[dict] = None,
    sim_date=None,
    max_fcst_years: int = 5,
) -> dict:
    """
    Build the Multi-Year Balance Sheet, IFRS 18 Income Statement (Annual + 12-Month Breakdown),
    IAS 7 Cash Flow Statement (up to 5 Forecast Years), and 22 Executive KPIs.
    """
    if fs_flat_df is None or fs_flat_df.empty:
        fs_flat_df = load_fs_flat_from_db(engine)

    if fs_flat_df is not None and not fs_flat_df.empty and "report_date_str" not in fs_flat_df.columns:
        fs_flat_df = fs_flat_df.copy()
        fs_flat_df["report_date_str"] = pd.to_datetime(fs_flat_df["report_date"]).dt.strftime("%Y-%m-%d")

    periods = _resolve_dynamic_periods(fs_flat_df, max_hist_window=3, max_fcst_window=max_fcst_years)
    all_bs_dates = periods["all_bs_dates"]
    pre_hist_date = periods.get("pre_hist_date")
    hist_dates = periods["hist_dates"]
    hist_cols = periods["hist_cols"]
    fcst_cols = periods["fcst_cols"]
    d_h1 = periods["hist_date_1"]
    d_h2 = periods["hist_date_2"]
    d_base = periods["base_date_str"]
    is_base_pt = periods["is_base_pt"]
    is_ann_mult = periods["is_ann_mult"]
    elapsed_frac = periods["elapsed_frac"]

    col_h2 = periods["hist_col_2"]
    col_bs_base = periods["bs_base_col"]

    # 1. Load historical Balance Sheet dates from SQL
    bs_date_set = set(all_bs_dates + hist_dates + [d_base])
    if pre_hist_date:
        bs_date_set.add(pre_hist_date)
    bs_sql: Dict[str, Dict[str, float]] = {dt: {} for dt in bs_date_set}
    for _, _, code, _, _ in BS_LINE_SPECS:
        if "TOT" in code or "CHECK" in code:
            continue
        for dt in bs_sql:
            bs_sql[dt][code] = _lookup_sql_val(fs_flat_df, code, dt)

    # 2. Helper to build an annualized 12M-equivalent IFRS 18 Income Statement for any historical date in SQL
    def _is_hist_year(dt_str: str, pt_str: Optional[str] = None, ann_multiplier: Optional[float] = None) -> Dict[str, float]:
        if pt_str is None and fs_flat_df is not None and not fs_flat_df.empty:
            d_col = "report_date_str" if "report_date_str" in fs_flat_df.columns else "report_date"
            sub_p = fs_flat_df[
                (fs_flat_df["statement_type"] == "INCOME_STMT")
                & (fs_flat_df[d_col].astype(str).str.slice(0, 10) == str(dt_str)[:10])
            ]
            if not sub_p.empty:
                pts = [str(x).upper() for x in sub_p["period_type"].dropna().unique()]
                for pref in ("FY", "18M", "9M", "6M", "Q3", "Q2", "Q1"):
                    if pref in pts:
                        pt_str = pref
                        break
        pt_use = pt_str or "FY"
        if ann_multiplier is None:
            _, ann_multiplier = _period_annualization_multiplier(pt_use, pd.to_datetime(dt_str, errors="coerce"))

        inc = _lookup_sql_val(fs_flat_df, "IS_INT_INC", dt_str, pt_use) * ann_multiplier
        exp = _lookup_sql_val(fs_flat_df, "IS_INT_EXP", dt_str, pt_use) * ann_multiplier
        fee_in = _lookup_sql_val(fs_flat_df, "IS_FEE_INC", dt_str, pt_use) * ann_multiplier
        fee_out = _lookup_sql_val(fs_flat_df, "IS_FEE_EXP", dt_str, pt_use) * ann_multiplier
        div = _lookup_sql_val(fs_flat_df, "IS_DIVIDENDS", dt_str, pt_use) * ann_multiplier
        trd = _lookup_sql_val(fs_flat_df, "IS_TRADING", dt_str, pt_use) * ann_multiplier
        inv = _lookup_sql_val(fs_flat_df, "IS_INV_GAINS", dt_str, pt_use) * ann_multiplier
        ecl = _lookup_sql_val(fs_flat_df, "IS_ECL_CHARGE", dt_str, pt_use) * ann_multiplier
        ga = _lookup_sql_val(fs_flat_df, "IS_GA_EXP", dt_str, pt_use) * ann_multiplier
        oth = _lookup_sql_val(fs_flat_df, "IS_OTHER_OP", dt_str, pt_use) * ann_multiplier
        fin_cost = _lookup_sql_val(fs_flat_df, "IS_FIN_COST", dt_str, pt_use) * ann_multiplier
        tax = _lookup_sql_val(fs_flat_df, "IS_TAX", dt_str, pt_use) * ann_multiplier

        nii = inc + exp
        op_profit = nii + (fee_in + fee_out) + trd + ecl + ga + oth
        net_inv = div + inv
        pbfit = op_profit + net_inv
        net_fin = fin_cost
        ebt = pbfit + net_fin
        np_val = ebt + tax
        return {
            "IS_INT_INC": inc,
            "IS_INT_EXP": exp,
            "IS_NII": nii,
            "IS_NET_FEE": fee_in + fee_out,
            "IS_TRADING": trd,
            "IS_ECL_CHARGE": ecl,
            "IS_GA_EXP": ga,
            "IS_OTHER_OP": oth,
            "IS_OP_PROFIT": op_profit,
            "IS_DIVIDENDS": div,
            "IS_INV_GAINS": inv,
            "IS_NET_INVESTING": net_inv,
            "IS_PBFIT": pbfit,
            "IS_FIN_COST": fin_cost,
            "IS_NET_FINANCING": net_fin,
            "IS_EBT": ebt,
            "IS_TAX": tax,
            "IS_NET_PROFIT": np_val,
        }

    is_base = _is_hist_year(d_base, is_base_pt, is_ann_mult)

    is_all_hist: Dict[str, Dict[str, float]] = {}
    for dt_s in hist_dates:
        is_all_hist[dt_s] = _is_hist_year(dt_s)
    is_all_hist[d_base] = is_base

    # 3. Dynamically project Full-Year Balance Sheet when base period is interim
    inf_rate = float(params.get("inflation_shock_pct", 0.0)) / 100.0
    gdp_rate = float(params.get("gdp_shock_pct", 0.0)) / 100.0
    macro_drift_bs = float(np.clip(0.13 + 0.40 * inf_rate + 0.50 * gdp_rate, 0.04, 0.24))

    bs_base_full_year = _project_full_year_balance_sheet_from_interim(
        bs_all_hist=bs_sql,
        hist_dates=hist_dates,
        base_date_str=d_base,
        elapsed_frac=elapsed_frac,
        ann_net_profit_mn=is_base["IS_NET_PROFIT"],
        macro_drift=macro_drift_bs,
    )
    periods["forecast_method"] = "Deterministic Capped CAGR + Macro Drift"
    periods["macro_drift"] = macro_drift_bs
    periods["interim_assets_actual_mn"] = sum(
        bs_sql[d_base].get(c, 0.0) for o, _, c, _, _ in BS_LINE_SPECS if 1 <= o <= 11
    )
    periods["interim_net_profit_actual_mn"] = float(bs_sql[d_base].get("BS_EQ_NET_PROFIT", 0.0))
    periods["historical_dates_count"] = len(all_bs_dates)

    # 4. Scale position-level scenario shocks to the Full-Year Base (`2025A` or `2025E`)
    pos_base_mn, pos_scn_mn, scaled_delta_mn, fvoci_mtm_scaled_mn = _compute_position_line_scaling(
        pos_detail_df, bs_base_full_year
    )

    # 5. Compute Scenario Income Statement impacts (in EGP Mn)
    hz = max(int(horizon_days or 365), 1)
    ann_factor = DAYS_PER_YEAR / hz

    pos_int_inc_b = float(before_dict.get("Interest Income", 0.0)) / 1e6 * ann_factor
    pos_int_inc_s = float(after_dict.get("Interest Income", 0.0)) / 1e6 * ann_factor
    pos_int_exp_b = float(before_dict.get("Interest Expense", 0.0)) / 1e6 * ann_factor
    pos_int_exp_s = float(after_dict.get("Interest Expense", 0.0)) / 1e6 * ann_factor

    scale_inc = (is_base["IS_INT_INC"] / pos_int_inc_b) if pos_int_inc_b > 1e-6 else 1.0
    scale_exp = (abs(is_base["IS_INT_EXP"]) / pos_int_exp_b) if pos_int_exp_b > 1e-6 else 1.0

    d_int_inc = (pos_int_inc_s - pos_int_inc_b) * scale_inc
    d_int_exp = -(pos_int_exp_s - pos_int_exp_b) * scale_exp

    d_gold_fvtpl = scaled_delta_mn.get("BS_AST_FVTPL", 0.0)
    fx_reval_pos_mn = float(after_dict.get("PnL FX Gold Revaluation", 0.0)) / 1e6
    d_trading = fx_reval_pos_mn - (
        pos_scn_mn.get("BS_AST_FVTPL", 0.0) - pos_base_mn.get("BS_AST_FVTPL", 0.0)
    )
    d_inv_gains = d_gold_fvtpl

    credit_cost_rate = float(after_dict.get("Credit Cost Rate (%)", 0.0)) / 100.0
    stressed_loans_bs_mn = bs_base_full_year["BS_AST_LOANS"] + scaled_delta_mn.get("BS_AST_LOANS", 0.0)
    d_ecl = -(stressed_loans_bs_mn * credit_cost_rate)

    eff_tax_rate = None
    if macro_dict and isinstance(macro_dict, dict):
        raw_t = macro_dict.get("effective_tax_rate")
        if raw_t is not None and pd.notna(raw_t) and float(raw_t) > 0:
            eff_tax_rate = float(raw_t)
    if eff_tax_rate is None and pos_detail_df is not None and "Effective Tax Rate" in pos_detail_df.columns:
        s_t = pd.to_numeric(pos_detail_df["Effective Tax Rate"], errors="coerce").dropna()
        if not s_t.empty and float(s_t.iloc[0]) > 0:
            eff_tax_rate = float(s_t.iloc[0])
            if eff_tax_rate > 1.0:
                eff_tax_rate /= 100.0
    if eff_tax_rate is None:
        eff_tax_rate = (
            abs(is_base["IS_TAX"]) / is_base["IS_EBT"]
            if is_base["IS_EBT"] > 0
            else 0.40
        )

    is_scn = dict(is_base)
    is_scn["IS_INT_INC"] = is_base["IS_INT_INC"] + d_int_inc
    is_scn["IS_INT_EXP"] = is_base["IS_INT_EXP"] + d_int_exp
    is_scn["IS_NII"] = is_scn["IS_INT_INC"] + is_scn["IS_INT_EXP"]
    is_scn["IS_TRADING"] = is_base["IS_TRADING"] + d_trading
    is_scn["IS_ECL_CHARGE"] = is_base["IS_ECL_CHARGE"] + d_ecl
    is_scn["IS_OP_PROFIT"] = (
        is_scn["IS_NII"]
        + is_scn["IS_NET_FEE"]
        + is_scn["IS_TRADING"]
        + is_scn["IS_ECL_CHARGE"]
        + is_scn["IS_GA_EXP"]
        + is_scn["IS_OTHER_OP"]
    )
    is_scn["IS_INV_GAINS"] = is_base["IS_INV_GAINS"] + d_inv_gains
    is_scn["IS_NET_INVESTING"] = is_scn["IS_DIVIDENDS"] + is_scn["IS_INV_GAINS"]
    is_scn["IS_PBFIT"] = is_scn["IS_OP_PROFIT"] + is_scn["IS_NET_INVESTING"]
    is_scn["IS_NET_FINANCING"] = is_scn["IS_FIN_COST"]
    is_scn["IS_EBT"] = is_scn["IS_PBFIT"] + is_scn["IS_NET_FINANCING"]

    d_ebt = is_scn["IS_EBT"] - is_base["IS_EBT"]
    d_tax = -d_ebt * eff_tax_rate
    is_scn["IS_TAX"] = is_base["IS_TAX"] + d_tax
    is_scn["IS_NET_PROFIT"] = is_scn["IS_EBT"] + is_scn["IS_TAX"]
    d_net_profit = is_scn["IS_NET_PROFIT"] - is_base["IS_NET_PROFIT"]

    # 6. Build Scenario Balance Sheet (`bs_scn`) with Double-Entry Clearing
    bs_scn = dict(bs_base_full_year)
    for code in [
        "BS_AST_CASH", "BS_AST_BANKS", "BS_AST_FVTPL", "BS_AST_LOANS",
        "BS_AST_FVOCI", "BS_AST_AMORT", "BS_LIAB_BANKS", "BS_LIAB_REPO",
        "BS_LIAB_DEP", "BS_LIAB_BORROW", "BS_OFF_CONTINGENT",
    ]:
        bs_scn[code] = max(0.0, bs_base_full_year.get(code, 0.0) + scaled_delta_mn.get(code, 0.0))

    bs_scn["BS_AST_FVOCI"] = max(0.0, bs_scn["BS_AST_FVOCI"] + fvoci_mtm_scaled_mn)
    bs_scn["BS_EQ_FVOCI"] = bs_base_full_year["BS_EQ_FVOCI"] + fvoci_mtm_scaled_mn
    bs_scn["BS_AST_LOANS"] = max(0.0, bs_scn["BS_AST_LOANS"] + d_ecl)
    bs_scn["BS_LIAB_TAX"] = max(0.0, bs_base_full_year["BS_LIAB_TAX"] - d_tax)
    bs_scn["BS_EQ_NET_PROFIT"] = bs_base_full_year["BS_EQ_NET_PROFIT"] + d_net_profit

    ast_codes_1_10 = [c for o, _, c, _, _ in BS_LINE_SPECS if 1 <= o <= 10]
    liab_codes = [c for o, _, c, _, _ in BS_LINE_SPECS if 13 <= o <= 20]
    eq_codes = [c for o, _, c, _, _ in BS_LINE_SPECS if 22 <= o <= 27]

    tot_liab_scn = sum(bs_scn[c] for c in liab_codes)
    tot_eq_scn = sum(bs_scn[c] for c in eq_codes)
    prelim_ast_scn = sum(bs_scn[c] for c in ast_codes_1_10)
    bs_scn["BS_AST_OTHER"] = (tot_liab_scn + tot_eq_scn) - prelim_ast_scn

    # 7. Assemble Multi-Year & 5-Year Forecast Income Statement DataFrame FIRST
    n_fcst = len(fcst_cols)
    is_rows = []
    for order, sec, code, name_ar, name_en, src in IS_LINE_SPECS:
        row_dict = {
            "order": order, "section": sec, "code": code,
            "name_ar": name_ar, "name_en": name_en, "source": src,
        }
        for h_dt, hc in zip(hist_dates, hist_cols):
            row_dict[hc] = is_all_hist.get(h_dt, {}).get(code, 0.0)

        vb = is_base.get(code, 0.0)
        vs = is_scn.get(code, 0.0)
        d_mn = vs - vb
        d_pct = (d_mn / abs(vb) * 100.0) if abs(vb) > 1e-4 else 0.0
        row_dict["base_mn"] = vb
        row_dict["scn_mn"] = vs
        row_dict["delta_mn"] = d_mn
        row_dict["delta_pct"] = d_pct

        y_is_h1 = is_all_hist.get(d_h1, {}).get(code, 0.0)
        y_is_h2 = is_all_hist.get(d_h2, {}).get(code, 0.0)
        f_vals = _deterministic_cagr_forecast_n_years(
            y_is_h1, y_is_h2, vb, vs, n_years=n_fcst, macro_drift=macro_drift_bs
        )
        for fc, fv in zip(fcst_cols, f_vals):
            row_dict[fc] = fv
        is_rows.append(row_dict)

    df_is_multi = pd.DataFrame(is_rows)
    for yr_col in fcst_cols:
        def _set_is_f(c_code: str, val: float):
            df_is_multi.loc[df_is_multi["code"] == c_code, yr_col] = val

        def _get_is_f(c_code: str) -> float:
            return float(df_is_multi.loc[df_is_multi["code"] == c_code, yr_col].values[0])

        nii_f = _get_is_f("IS_INT_INC") + _get_is_f("IS_INT_EXP")
        _set_is_f("IS_NII", nii_f)

        op_prof_f = (
            nii_f
            + _get_is_f("IS_NET_FEE")
            + _get_is_f("IS_TRADING")
            + _get_is_f("IS_ECL_CHARGE")
            + _get_is_f("IS_GA_EXP")
            + _get_is_f("IS_OTHER_OP")
        )
        _set_is_f("IS_OP_PROFIT", op_prof_f)

        net_inv_f = _get_is_f("IS_DIVIDENDS") + _get_is_f("IS_INV_GAINS")
        _set_is_f("IS_NET_INVESTING", net_inv_f)

        pbfit_f = op_prof_f + net_inv_f
        _set_is_f("IS_PBFIT", pbfit_f)

        net_fin_f = _get_is_f("IS_FIN_COST")
        _set_is_f("IS_NET_FINANCING", net_fin_f)

        ebt_f = pbfit_f + net_fin_f
        _set_is_f("IS_EBT", ebt_f)

        tax_f = -abs(ebt_f) * eff_tax_rate if ebt_f > 0 else 0.0
        _set_is_f("IS_TAX", tax_f)
        _set_is_f("IS_NET_PROFIT", ebt_f + tax_f)

    # 7B. Build 12-Month Calendar-Day Income Statement Breakdown per Forecast Year
    is_monthly_by_year, is_month_cols_by_year = _build_monthly_income_statement(df_is_multi, fcst_cols)
    periods["is_month_cols_by_year"] = is_month_cols_by_year

    # 8. Assemble Multi-Year & 5-Year Forecast Balance Sheet DataFrame (Articulated with IS Net Profit)
    bs_rows = []
    for order, sec, code, name_ar, name_en in BS_LINE_SPECS:
        row_dict = {
            "order": order, "section": sec, "code": code,
            "name_ar": name_ar, "name_en": name_en,
        }
        if "TOT" in code or "CHECK" in code:
            for hc in hist_cols:
                row_dict[hc] = 0.0
            row_dict[col_bs_base] = 0.0
            row_dict["Scenario (After)"] = 0.0
            row_dict["Delta (Impact)"] = 0.0
            for fc in fcst_cols:
                row_dict[fc] = 0.0
        else:
            for h_dt, hc in zip(hist_dates, hist_cols):
                row_dict[hc] = bs_sql[h_dt].get(code, 0.0)
            v25_b = bs_base_full_year.get(code, 0.0)
            v25_s = bs_scn.get(code, 0.0)
            row_dict[col_bs_base] = v25_b
            row_dict["Scenario (After)"] = v25_s
            row_dict["Delta (Impact)"] = v25_s - v25_b

            y_bs_h1 = bs_sql[d_h1].get(code, 0.0)
            y_bs_h2 = bs_sql[d_h2].get(code, 0.0)
            f_vals = _deterministic_cagr_forecast_n_years(
                y_bs_h1, y_bs_h2, v25_b, v25_s, n_years=n_fcst, macro_drift=macro_drift_bs
            )
            for fc, fv in zip(fcst_cols, f_vals):
                row_dict[fc] = fv
        bs_rows.append(row_dict)

    df_bs_multi = pd.DataFrame(bs_rows)

    # Link Forecasted Net Profit & Roll-Forward Retained Earnings strictly from Income Statement
    for idx_f, yr_col in enumerate(fcst_cols):
        is_np_val = float(df_is_multi.loc[df_is_multi["code"] == "IS_NET_PROFIT", yr_col].values[0])
        df_bs_multi.loc[df_bs_multi["code"] == "BS_EQ_NET_PROFIT", yr_col] = is_np_val

        prev_col = "Scenario (After)" if idx_f == 0 else fcst_cols[idx_f - 1]
        prev_ret = float(df_bs_multi.loc[df_bs_multi["code"] == "BS_EQ_RETAINED", prev_col].values[0])
        prev_np = float(df_bs_multi.loc[df_bs_multi["code"] == "BS_EQ_NET_PROFIT", prev_col].values[0])
        df_bs_multi.loc[df_bs_multi["code"] == "BS_EQ_RETAINED", yr_col] = prev_ret + prev_np

    for yr_col in hist_cols + [col_bs_base, "Scenario (After)"] + fcst_cols:
        liab_s = df_bs_multi.loc[df_bs_multi["order"].between(13, 20), yr_col].sum()
        eq_s = df_bs_multi.loc[df_bs_multi["order"].between(22, 27), yr_col].sum()
        if yr_col in fcst_cols:
            prelim_ast = df_bs_multi.loc[df_bs_multi["order"].between(1, 10), yr_col].sum()
            df_bs_multi.loc[df_bs_multi["code"] == "BS_AST_OTHER", yr_col] = (liab_s + eq_s) - prelim_ast
        ast_s = df_bs_multi.loc[df_bs_multi["order"].between(1, 11), yr_col].sum()
        df_bs_multi.loc[df_bs_multi["code"] == "BS_TOT_ASSETS", yr_col] = ast_s
        df_bs_multi.loc[df_bs_multi["code"] == "BS_TOT_LIAB", yr_col] = liab_s
        df_bs_multi.loc[df_bs_multi["code"] == "BS_TOT_EQ", yr_col] = eq_s
        df_bs_multi.loc[df_bs_multi["code"] == "BS_TOT_LIAB_EQ", yr_col] = liab_s + eq_s
        df_bs_multi.loc[df_bs_multi["code"] == "BS_CHECK", yr_col] = ast_s - (liab_s + eq_s)

    df_bs_multi["Delta (Impact)"] = df_bs_multi["Scenario (After)"] - df_bs_multi[col_bs_base]

    # 8B. Build 5-Year Articulated Cash Flow Statement (IAS 7 Indirect Method)
    pre_hist_bs = bs_sql.get(pre_hist_date) if pre_hist_date else None
    df_cf_multi = _build_cash_flow_statement(
        df_bs_multi=df_bs_multi,
        df_is_multi=df_is_multi,
        hist_cols=hist_cols,
        bs_base_col=col_bs_base,
        fcst_cols=fcst_cols,
        pre_hist_bs=pre_hist_bs,
    )

    # 9. Compute the 22 Executive KPIs anchored on the Full-Year Base and Scenario
    def _bs_val(c_code: str, col_name: str) -> float:
        s = df_bs_multi.loc[df_bs_multi["code"] == c_code, col_name]
        return float(s.values[0]) if not s.empty else 0.0

    tot_ast_24 = _bs_val("BS_TOT_ASSETS", col_h2)
    tot_ast_b = _bs_val("BS_TOT_ASSETS", col_bs_base)
    tot_ast_s = _bs_val("BS_TOT_ASSETS", "Scenario (After)")

    tot_liab_b = _bs_val("BS_TOT_LIAB", col_bs_base)
    tot_liab_s = _bs_val("BS_TOT_LIAB", "Scenario (After)")

    tot_eq_24 = _bs_val("BS_TOT_EQ", col_h2)
    tot_eq_b = _bs_val("BS_TOT_EQ", col_bs_base)
    tot_eq_s = _bs_val("BS_TOT_EQ", "Scenario (After)")

    ea_codes = ["BS_AST_BANKS", "BS_AST_FVTPL", "BS_AST_LOANS", "BS_AST_FVOCI", "BS_AST_REV_REPO", "BS_AST_AMORT"]
    ea_24 = sum(_bs_val(c, col_h2) for c in ea_codes)
    ea_b = sum(_bs_val(c, col_bs_base) for c in ea_codes)
    ea_s = sum(_bs_val(c, "Scenario (After)") for c in ea_codes)

    avg_ea_b = (ea_24 + ea_b) / 2.0 if ea_24 > 0 else ea_b
    avg_ea_s = (ea_24 + ea_s) / 2.0 if ea_24 > 0 else ea_s

    yield_ea_base = (is_base["IS_INT_INC"] / avg_ea_b * 100.0) if avg_ea_b > 0 else 0.0
    yield_ea_scn = (is_scn["IS_INT_INC"] / avg_ea_s * 100.0) if avg_ea_s > 0 else 0.0

    if pos_detail_df is not None and not pos_detail_df.empty:
        p_df = pos_detail_df
        liab_m = p_df["Category"].astype(str).str.lower().isin(["deposit", "funding"])
        non_int_m = p_df["Model Rate Type"].astype(str).str.lower().str.contains("non-interest")
        tot_liab_pos_b = float(p_df.loc[liab_m, "Before Balance"].sum())
        non_int_pos_b = float(p_df.loc[liab_m & non_int_m, "Before Balance"].sum())
        non_int_share = (non_int_pos_b / tot_liab_pos_b) if tot_liab_pos_b > 0 else 0.0

        dep_m = p_df["Category"].astype(str).str.lower().eq("deposit")
        casa_m = dep_m & (
            p_df["Product Family"].astype(str).str.upper().str.contains("CASA")
            | p_df["Product Type"].astype(str).str.lower().str.contains("current|saving")
        )
        dep_pos_b = float(p_df.loc[dep_m, "Before Balance"].sum())
        dep_pos_s = float(p_df.loc[dep_m, "After Balance"].sum())
        casa_pos_b = float(p_df.loc[casa_m, "Before Balance"].sum())
        casa_pos_s = float(p_df.loc[casa_m, "After Balance"].sum())
        casa_ratio_base = (casa_pos_b / dep_pos_b * 100.0) if dep_pos_b > 0 else 0.0
        casa_ratio_scn = (casa_pos_s / dep_pos_s * 100.0) if dep_pos_s > 0 else 0.0

        if "Is Liquid Asset" in p_df.columns:
            liq_m = p_df["Is Liquid Asset"].astype(bool)
        else:
            liq_m = p_df["HQLA Flag"].astype(bool)
        liq_pos_b = float(p_df.loc[liq_m, "Before Balance"].sum()) / 1e6
        liq_pos_s = float(p_df.loc[liq_m, "After Balance"].sum()) / 1e6
        tot_ast_pos_b = float(p_df.loc[p_df["Category"].isin(["Loan", "Investment"]), "Before Balance"].sum()) / 1e6
        liq_scale = (tot_ast_b / tot_ast_pos_b) if tot_ast_pos_b > 0 else 1.0
        liq_assets_base_mn = liq_pos_b * liq_scale
        liq_assets_scn_mn = liq_pos_s * liq_scale

        asf_w = pd.to_numeric(p_df.get("NSFR ASF Weight", 0.0), errors="coerce").fillna(0.0)
        rsf_w = pd.to_numeric(p_df.get("NSFR RSF Weight", 0.0), errors="coerce").fillna(0.0)
        asf_pos_b = float((p_df["Before Balance"] * asf_w).sum()) / 1e6 * liq_scale + tot_eq_b
        asf_pos_s = float((p_df["After Balance"] * asf_w).sum()) / 1e6 * liq_scale + tot_eq_s
        rsf_pos_b = float((p_df["Before Balance"] * rsf_w).sum()) / 1e6 * liq_scale
        rsf_pos_s = float((p_df["After Balance"] * rsf_w).sum()) / 1e6 * liq_scale

        fcy_m = p_df["Valuation Basis"].astype(str).str.lower().eq("fx")
        ast_m = p_df["Category"].astype(str).str.lower().isin(["loan", "investment"])
        fcy_ast_b = float(p_df.loc[fcy_m & ast_m, "Before Balance"].sum()) / 1e6 * liq_scale
        fcy_liab_b = float(p_df.loc[fcy_m & liab_m, "Before Balance"].sum()) / 1e6 * liq_scale
        fcy_ast_s = float(p_df.loc[fcy_m & ast_m, "After Balance"].sum()) / 1e6 * liq_scale
        fcy_liab_s = float(p_df.loc[fcy_m & liab_m, "After Balance"].sum()) / 1e6 * liq_scale
        nop_base_mn = fcy_ast_b - fcy_liab_b
        nop_scn_mn = fcy_ast_s - fcy_liab_s

        # --- NEW KPIs: Core & Volatile Ratios (driven by SQL products.core_deposit_pct) ---
        core_pct_col = pd.to_numeric(p_df.get("Core Deposit Pct", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
        core_dep_pos_b = float((p_df.loc[dep_m, "Before Balance"] * core_pct_col.loc[dep_m]).sum())
        core_dep_pos_s = float((p_df.loc[dep_m, "After Balance"] * core_pct_col.loc[dep_m]).sum())
        core_ratio_base = (core_dep_pos_b / dep_pos_b * 100.0) if dep_pos_b > 0 else 0.0
        core_ratio_scn = (core_dep_pos_s / dep_pos_s * 100.0) if dep_pos_s > 0 else 0.0
        volatile_ratio_base = (100.0 - core_ratio_base) if dep_pos_b > 0 else 0.0
        volatile_ratio_scn = (100.0 - core_ratio_scn) if dep_pos_s > 0 else 0.0

        tot_fund_pos_b = float(p_df.loc[liab_m, "Before Balance"].sum())
        tot_fund_pos_s = float(p_df.loc[liab_m, "After Balance"].sum())
        core_fund_pos_b = float((p_df.loc[liab_m, "Before Balance"] * core_pct_col.loc[liab_m]).sum())
        core_fund_pos_s = float((p_df.loc[liab_m, "After Balance"] * core_pct_col.loc[liab_m]).sum())
        core_funding_ratio_base = (core_fund_pos_b / tot_fund_pos_b * 100.0) if tot_fund_pos_b > 0 else 0.0
        core_funding_ratio_scn = (core_fund_pos_s / tot_fund_pos_s * 100.0) if tot_fund_pos_s > 0 else 0.0
        volatile_funding_ratio_base = (100.0 - core_funding_ratio_base) if tot_fund_pos_b > 0 else 0.0
        volatile_funding_ratio_scn = (100.0 - core_funding_ratio_scn) if tot_fund_pos_s > 0 else 0.0

        # --- NEW KPIs: Full Banking Book Duration Gap, EVE & IRRBB (RSA/RSL, DV01, EaR ±200bp) ---
        bdur = pd.to_numeric(p_df.get("Book Duration (yrs)", p_df.get("Duration (yrs)", 0.0)), errors="coerce").fillna(0.0)
        ast_b_mn = float(p_df.loc[ast_m, "Before Balance"].sum()) / 1e6
        ast_s_mn = float(p_df.loc[ast_m, "After Balance"].sum()) / 1e6
        liab_b_mn = float(p_df.loc[liab_m, "Before Balance"].sum()) / 1e6
        liab_s_mn = float(p_df.loc[liab_m, "After Balance"].sum()) / 1e6

        dur_assets_base = float((p_df.loc[ast_m, "Before Balance"] * bdur.loc[ast_m]).sum() / (ast_b_mn * 1e6)) if ast_b_mn > 1e-6 else 0.0
        dur_assets_scn = float((p_df.loc[ast_m, "After Balance"] * bdur.loc[ast_m]).sum() / (ast_s_mn * 1e6)) if ast_s_mn > 1e-6 else 0.0
        dur_liab_base = float((p_df.loc[liab_m, "Before Balance"] * bdur.loc[liab_m]).sum() / (liab_b_mn * 1e6)) if liab_b_mn > 1e-6 else 0.0
        dur_liab_scn = float((p_df.loc[liab_m, "After Balance"] * bdur.loc[liab_m]).sum() / (liab_s_mn * 1e6)) if liab_s_mn > 1e-6 else 0.0

        dgap_base = dur_assets_base - ((liab_b_mn / ast_b_mn) * dur_liab_base if ast_b_mn > 1e-6 else 0.0)
        dgap_scn = dur_assets_scn - ((liab_s_mn / ast_s_mn) * dur_liab_scn if ast_s_mn > 1e-6 else 0.0)

        # Signed Duration * Balance (scaled to BS)
        signed_db_base_mn = ((p_df.loc[ast_m, "Before Balance"] * bdur.loc[ast_m]).sum() - (p_df.loc[liab_m, "Before Balance"] * bdur.loc[liab_m]).sum()) / 1e6 * liq_scale
        signed_db_scn_mn = ((p_df.loc[ast_m, "After Balance"] * bdur.loc[ast_m]).sum() - (p_df.loc[liab_m, "After Balance"] * bdur.loc[liab_m]).sum()) / 1e6 * liq_scale

        # Rate-Sensitive Assets (RSA) & Rate-Sensitive Liabilities (RSL) within horizon
        elig_m = p_df["Eligible"].astype(bool) if "Eligible" in p_df.columns else pd.Series(False, index=p_df.index)
        rsa_base_mn = float(p_df.loc[ast_m & elig_m, "Before Balance"].sum()) / 1e6
        rsa_scn_mn = float(p_df.loc[ast_m & elig_m, "After Balance"].sum()) / 1e6
        rsl_base_mn = float(p_df.loc[liab_m & elig_m, "Before Balance"].sum()) / 1e6
        rsl_scn_mn = float(p_df.loc[liab_m & elig_m, "After Balance"].sum()) / 1e6

        # --- NEW KPI: 99% 10-Day Parametric Market VaR (FX + Gold + Interest Rate FVOCI) ---
        v_map = vol_map or {}
        vol_fx_used = float(v_map.get("FX_USD_EGP", 0.08))
        vol_gold_used = float(v_map.get("GOLD_24K_EGP", 0.18))
        vol_ir_used = float(v_map.get("CBE_POLICY_RATE", 0.03))
        z99_10d = 2.326347874 * np.sqrt(10.0 / 252.0)

        gold_m = p_df["Valuation Basis"].astype(str).str.lower().eq("gold")
        gold_nop_b_mn = (float(p_df.loc[gold_m & ast_m, "Before Balance"].sum()) - float(p_df.loc[gold_m & liab_m, "Before Balance"].sum())) / 1e6 * liq_scale
        gold_nop_s_mn = (float(p_df.loc[gold_m & ast_m, "After Balance"].sum()) - float(p_df.loc[gold_m & liab_m, "After Balance"].sum())) / 1e6 * liq_scale

        if "Accounting Class" in p_df.columns:
            fvoci_m_kpi = p_df["Accounting Class"].astype(str).str.upper().eq("FVOCI")
        else:
            fvoci_m_kpi = p_df.get("BS Line Code", pd.Series("", index=p_df.index)).astype(str).str.upper().eq("BS_AST_FVOCI")

        fvoci_db_b_mn = float((p_df.loc[fvoci_m_kpi, "Before Balance"] * bdur.loc[fvoci_m_kpi]).sum()) / 1e6 * liq_scale
        fvoci_db_s_mn = float((p_df.loc[fvoci_m_kpi, "After Balance"] * bdur.loc[fvoci_m_kpi]).sum()) / 1e6 * liq_scale

        var_fx_base_mn = abs(nop_base_mn) * vol_fx_used * z99_10d
        var_fx_scn_mn = abs(nop_scn_mn) * vol_fx_used * z99_10d
        var_gold_base_mn = abs(gold_nop_b_mn) * vol_gold_used * z99_10d
        var_gold_scn_mn = abs(gold_nop_s_mn) * vol_gold_used * z99_10d
        var_ir_base_mn = abs(fvoci_db_b_mn) * vol_ir_used * z99_10d
        var_ir_scn_mn = abs(fvoci_db_s_mn) * vol_ir_used * z99_10d
        var_total_base_mn = float(np.sqrt(var_fx_base_mn ** 2 + var_gold_base_mn ** 2 + var_ir_base_mn ** 2))
        var_total_scn_mn = float(np.sqrt(var_fx_scn_mn ** 2 + var_gold_scn_mn ** 2 + var_ir_scn_mn ** 2))
    else:
        non_int_share = 0.20
        casa_ratio_base = casa_ratio_scn = 0.0
        liq_assets_base_mn = _bs_val("BS_AST_CASH", col_bs_base) + _bs_val("BS_AST_BANKS", col_bs_base)
        liq_assets_scn_mn = _bs_val("BS_AST_CASH", "Scenario (After)") + _bs_val("BS_AST_BANKS", "Scenario (After)")
        asf_pos_b = asf_pos_s = rsf_pos_b = rsf_pos_s = 1.0
        nop_base_mn = nop_scn_mn = 0.0
        core_ratio_base = core_ratio_scn = 0.0
        volatile_ratio_base = volatile_ratio_scn = 0.0
        core_funding_ratio_base = core_funding_ratio_scn = 0.0
        volatile_funding_ratio_base = volatile_funding_ratio_scn = 0.0
        dur_assets_base = dur_assets_scn = dur_liab_base = dur_liab_scn = 0.0
        dgap_base = dgap_scn = signed_db_base_mn = signed_db_scn_mn = 0.0
        rsa_base_mn = rsa_scn_mn = rsl_base_mn = rsl_scn_mn = 0.0
        vol_fx_used, vol_gold_used, vol_ir_used = 0.08, 0.18, 0.03
        gold_nop_b_mn = gold_nop_s_mn = 0.0
        var_fx_base_mn = var_fx_scn_mn = var_gold_base_mn = var_gold_scn_mn = 0.0
        var_ir_base_mn = var_ir_scn_mn = var_total_base_mn = var_total_scn_mn = 0.0

    costed_liab_b = (
        _bs_val("BS_LIAB_BANKS", col_bs_base)
        + _bs_val("BS_LIAB_REPO", col_bs_base)
        + _bs_val("BS_LIAB_DEP", col_bs_base) * (1.0 - non_int_share)
        + _bs_val("BS_LIAB_BORROW", col_bs_base)
    )
    costed_liab_s = (
        _bs_val("BS_LIAB_BANKS", "Scenario (After)")
        + _bs_val("BS_LIAB_REPO", "Scenario (After)")
        + _bs_val("BS_LIAB_DEP", "Scenario (After)") * (1.0 - non_int_share)
        + _bs_val("BS_LIAB_BORROW", "Scenario (After)")
    )

    cof_fs_base = (abs(is_base["IS_INT_EXP"]) / costed_liab_b * 100.0) if costed_liab_b > 0 else 0.0
    cof_fs_scn = (abs(is_scn["IS_INT_EXP"]) / costed_liab_s * 100.0) if costed_liab_s > 0 else 0.0

    dep_b = _bs_val("BS_LIAB_DEP", col_bs_base)
    dep_s = _bs_val("BS_LIAB_DEP", "Scenario (After)")

    op_inc_b = (
        is_base["IS_NII"]
        + is_base["IS_NET_FEE"]
        + is_base["IS_DIVIDENDS"]
        + is_base["IS_TRADING"]
        + is_base["IS_INV_GAINS"]
    )
    op_inc_s = (
        is_scn["IS_NII"]
        + is_scn["IS_NET_FEE"]
        + is_scn["IS_DIVIDENDS"]
        + is_scn["IS_TRADING"]
        + is_scn["IS_INV_GAINS"]
    )

    avg_eq_b = (tot_eq_24 + tot_eq_b) / 2.0 if tot_eq_24 > 0 else tot_eq_b
    avg_eq_s = (tot_eq_24 + tot_eq_s) / 2.0 if tot_eq_24 > 0 else tot_eq_s
    avg_ast_b = (tot_ast_24 + tot_ast_b) / 2.0 if tot_ast_24 > 0 else tot_ast_b
    avg_ast_s = (tot_ast_24 + tot_ast_s) / 2.0 if tot_ast_24 > 0 else tot_ast_s

    rep_gap_b_mn = float(before_dict.get("Repricing Gap", 0.0)) / 1e6
    rep_gap_s_mn = float(after_dict.get("Repricing Gap", 0.0)) / 1e6
    base_nii_pos_mn = float(before_dict.get("NII", 1.0)) / 1e6

    fs_kpis = {
        "fs_meta": periods,
        "total_assets_base_mn": tot_ast_b,
        "total_assets_scn_mn": tot_ast_s,
        "total_liab_base_mn": tot_liab_b,
        "total_liab_scn_mn": tot_liab_s,
        "total_eq_base_mn": tot_eq_b,
        "total_eq_scn_mn": tot_eq_s,
        "earning_assets_base_mn": ea_b,
        "earning_assets_scn_mn": ea_s,
        "base_net_profit_mn": is_base["IS_NET_PROFIT"],
        "scn_net_profit_mn": is_scn["IS_NET_PROFIT"],
        "delta_net_profit_mn": d_net_profit,
        "yield_ea_base": yield_ea_base,
        "yield_ea_scn": yield_ea_scn,
        "cof_fs_base": cof_fs_base,
        "cof_fs_scn": cof_fs_scn,
        "spread_base": yield_ea_base - cof_fs_base,
        "spread_scn": yield_ea_scn - cof_fs_scn,
        "rep_gap_base_mn": rep_gap_b_mn,
        "rep_gap_scn_mn": rep_gap_s_mn,
        "nii_sens_100bp": (rep_gap_b_mn * 0.01 / base_nii_pos_mn * 100.0) if abs(base_nii_pos_mn) > 1e-6 else 0.0,
        "fvoci_mtm_mn": fvoci_mtm_scaled_mn,
        "eve_eq_scn": (fvoci_mtm_scaled_mn / tot_eq_b * 100.0) if tot_eq_b > 0 else 0.0,
        "op_inc_base_mn": op_inc_b,
        "op_inc_scn_mn": op_inc_s,
        "cti_base": (abs(is_base["IS_GA_EXP"]) / op_inc_b * 100.0) if op_inc_b > 0 else 0.0,
        "cti_scn": (abs(is_scn["IS_GA_EXP"]) / op_inc_s * 100.0) if op_inc_s > 0 else 0.0,
        "dep_base_mn": dep_b,
        "dep_scn_mn": dep_s,
        "liq_assets_base_mn": liq_assets_base_mn,
        "liq_assets_scn_mn": liq_assets_scn_mn,
        "liq_dep_base": (liq_assets_base_mn / dep_b * 100.0) if dep_b > 0 else 0.0,
        "liq_dep_scn": (liq_assets_scn_mn / dep_s * 100.0) if dep_s > 0 else 0.0,
        "casa_dep_base_mn": dep_b * (casa_ratio_base / 100.0),
        "casa_dep_scn_mn": dep_s * (casa_ratio_scn / 100.0),
        "casa_ratio_base": casa_ratio_base,
        "casa_ratio_scn": casa_ratio_scn,
        "roe_base": (is_base["IS_NET_PROFIT"] / avg_eq_b * 100.0) if avg_eq_b > 0 else 0.0,
        "roe_scn": (is_scn["IS_NET_PROFIT"] / avg_eq_s * 100.0) if avg_eq_s > 0 else 0.0,
        "roa_base": (is_base["IS_NET_PROFIT"] / avg_ast_b * 100.0) if avg_ast_b > 0 else 0.0,
        "roa_scn": (is_scn["IS_NET_PROFIT"] / avg_ast_s * 100.0) if avg_ast_s > 0 else 0.0,
        "eq_ast_base": (tot_eq_b / tot_ast_b * 100.0) if tot_ast_b > 0 else 0.0,
        "eq_ast_scn": (tot_eq_s / tot_ast_s * 100.0) if tot_ast_s > 0 else 0.0,
        "nop_base_mn": nop_base_mn,
        "nop_scn_mn": nop_scn_mn,
        "nop_eq_base": (nop_base_mn / tot_eq_b * 100.0) if tot_eq_b > 0 else 0.0,
        "nop_eq_scn": (nop_scn_mn / tot_eq_s * 100.0) if tot_eq_s > 0 else 0.0,
        "asf_base_mn": asf_pos_b,
        "asf_scn_mn": asf_pos_s,
        "rsf_base_mn": rsf_pos_b,
        "rsf_scn_mn": rsf_pos_s,
        "nsfr_base": (asf_pos_b / rsf_pos_b * 100.0) if rsf_pos_b > 0 else 0.0,
        "nsfr_scn": (asf_pos_s / rsf_pos_s * 100.0) if rsf_pos_s > 0 else 0.0,
        "sov_ast_base": ((_bs_val("BS_AST_FVOCI", col_bs_base) + _bs_val("BS_AST_AMORT", col_bs_base)) / tot_ast_b * 100.0) if tot_ast_b > 0 else 0.0,
        "sov_ast_scn": ((_bs_val("BS_AST_FVOCI", "Scenario (After)") + _bs_val("BS_AST_AMORT", "Scenario (After)")) / tot_ast_s * 100.0) if tot_ast_s > 0 else 0.0,
        "borrow_base_mn": _bs_val("BS_LIAB_BORROW", col_bs_base),
        "borrow_scn_mn": _bs_val("BS_LIAB_BORROW", "Scenario (After)"),
        "wsf_liab_base": (_bs_val("BS_LIAB_BORROW", col_bs_base) / tot_liab_b * 100.0) if tot_liab_b > 0 else 0.0,
        "wsf_liab_scn": (_bs_val("BS_LIAB_BORROW", "Scenario (After)") / tot_liab_s * 100.0) if tot_liab_s > 0 else 0.0,
        "off_eq_base": (_bs_val("BS_OFF_CONTINGENT", col_bs_base) / tot_eq_b * 100.0) if tot_eq_b > 0 else 0.0,
        "off_eq_scn": (_bs_val("BS_OFF_CONTINGENT", "Scenario (After)") / tot_eq_s * 100.0) if tot_eq_s > 0 else 0.0,
        # --- 1. Value at Risk (VaR 99% 10-Day Parametric Market VaR) ---
        "vol_fx_used": vol_fx_used,
        "vol_gold_used": vol_gold_used,
        "vol_ir_used": vol_ir_used,
        "gold_nop_base_mn": gold_nop_b_mn,
        "gold_nop_scn_mn": gold_nop_s_mn,
        "var_fx_base_mn": var_fx_base_mn,
        "var_fx_scn_mn": var_fx_scn_mn,
        "var_gold_base_mn": var_gold_base_mn,
        "var_gold_scn_mn": var_gold_scn_mn,
        "var_ir_base_mn": var_ir_base_mn,
        "var_ir_scn_mn": var_ir_scn_mn,
        "var_total_base_mn": var_total_base_mn,
        "var_total_scn_mn": var_total_scn_mn,
        "var_eq_base": (var_total_base_mn / tot_eq_b * 100.0) if tot_eq_b > 0 else 0.0,
        "var_eq_scn": (var_total_scn_mn / tot_eq_s * 100.0) if tot_eq_s > 0 else 0.0,
        # --- 2. Economic Value of Equity (Full Banking Book EVE & Basel III ±200bp SOT) ---
        "dur_assets_base": dur_assets_base,
        "dur_assets_scn": dur_assets_scn,
        "dur_liab_base": dur_liab_base,
        "dur_liab_scn": dur_liab_scn,
        "dgap_base": dgap_base,
        "dgap_scn": dgap_scn,
        "eve_base_mn": tot_eq_b,
        "delta_eve_scn_mn": -signed_db_scn_mn * (float(params.get("rate_change_pp", 0.0)) / 100.0),
        "eve_scn_mn": tot_eq_b + (-signed_db_scn_mn * (float(params.get("rate_change_pp", 0.0)) / 100.0)),
        "eve_full_eq_pct": ((-signed_db_scn_mn * (float(params.get("rate_change_pp", 0.0)) / 100.0)) / tot_eq_b * 100.0) if tot_eq_b > 0 else 0.0,
        "eve_200bp_base_mn": -signed_db_base_mn * 0.02,
        "eve_200bp_scn_mn": -signed_db_scn_mn * 0.02,
        "eve_200bp_eq_base_pct": ((-signed_db_base_mn * 0.02) / tot_eq_b * 100.0) if tot_eq_b > 0 else 0.0,
        "eve_200bp_eq_scn_pct": ((-signed_db_scn_mn * 0.02) / tot_eq_s * 100.0) if tot_eq_s > 0 else 0.0,
        # --- 3. Core Deposits & Funding Ratios ---
        "core_dep_base_mn": dep_b * (core_ratio_base / 100.0),
        "core_dep_scn_mn": dep_s * (core_ratio_scn / 100.0),
        "core_ratio_base": core_ratio_base,
        "core_ratio_scn": core_ratio_scn,
        "core_funding_ratio_base": core_funding_ratio_base,
        "core_funding_ratio_scn": core_funding_ratio_scn,
        # --- 4. Volatile Deposits & Funding Ratios ---
        "volatile_dep_base_mn": dep_b * (volatile_ratio_base / 100.0),
        "volatile_dep_scn_mn": dep_s * (volatile_ratio_scn / 100.0),
        "volatile_ratio_base": volatile_ratio_base,
        "volatile_ratio_scn": volatile_ratio_scn,
        "volatile_funding_ratio_base": volatile_funding_ratio_base,
        "volatile_funding_ratio_scn": volatile_funding_ratio_scn,
        # --- 5. Interest Rate Risk (IRRBB: RSA/RSL, DV01, Earnings at Risk ±200bp) ---
        "rsa_base_mn": rsa_base_mn,
        "rsa_scn_mn": rsa_scn_mn,
        "rsl_base_mn": rsl_base_mn,
        "rsl_scn_mn": rsl_scn_mn,
        "rsa_rsl_base": (rsa_base_mn / rsl_base_mn * 100.0) if rsl_base_mn > 1e-6 else 0.0,
        "rsa_rsl_scn": (rsa_scn_mn / rsl_scn_mn * 100.0) if rsl_scn_mn > 1e-6 else 0.0,
        "dv01_base_mn": -signed_db_base_mn * 0.0001,
        "dv01_scn_mn": -signed_db_scn_mn * 0.0001,
        "ear_200bp_base_mn": rep_gap_b_mn * 0.02,
        "ear_200bp_scn_mn": rep_gap_s_mn * 0.02,
        "ear_200bp_nii_base_pct": (rep_gap_b_mn * 0.02 / base_nii_pos_mn * 100.0) if abs(base_nii_pos_mn) > 1e-6 else 0.0,
        "ear_200bp_nii_scn_pct": (rep_gap_s_mn * 0.02 / (float(after_dict.get("NII", 1.0)) / 1e6) * 100.0) if abs(float(after_dict.get("NII", 0.0))) > 1e-6 else 0.0,
    }

    return {
        "balance_sheet_df": df_bs_multi,
        "income_statement_df": df_is_multi,
        "income_statement_monthly_by_year": is_monthly_by_year,
        "cash_flow_df": df_cf_multi,
        "fs_kpis": fs_kpis,
        "fs_meta": periods,
    }
