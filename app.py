# -*- coding: utf-8 -*-
"""
NHTM NIM Research Explorer — Streamlit Web Application
Kiến trúc modular chuẩn nghiên cứu định lượng ngân hàng (PanelOLS / FE / Driscoll-Kraay / TW-FE).
Tương thích triển khai trực tiếp trên Streamlit Community Cloud.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects
from scipy import stats
from scipy.stats import mstats
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ==============================================================================
# CẤU HÌNH TRANG & DESIGN SYSTEM (APPLE HIG + IMPECCABLE)
# ==============================================================================
st.set_page_config(
    page_title="NHTM NIM Research Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_EXCEL_PATH = APP_DIR / "Data_NHTM_Audited_Clean.xlsx"
DEFAULT_JSON_PATH = APP_DIR / "panel_regression_results.json"

PALETTE = {
    "bg": "#F5F5F7",
    "surface": "#FCFCFD",
    "sidebar": "#EFEFF2",
    "border": "rgba(15, 23, 42, 0.09)",
    "ink": "#1D1D1F",
    "ink_secondary": "#52525B",
    "ink_muted": "#71717A",
    "accent": "#0066CC",
    "accent_soft": "#EBF4FF",
    "teal": "#0F766E",
    "slate": "#475569",
    "positive": "#15803D",
    "positive_bg": "#ECFDF3",
    "warning": "#B45309",
    "warning_bg": "#FFFBEB",
    "critical": "#B91C1C",
    "critical_bg": "#FEF2F2",
    "info": "#0066CC",
    "info_bg": "#EFF6FF",
}

TOPIC_OPTIONS = [
    "T1 · GAP & Tiền gửi",
    "T2 · Retail vs Corporate",
    "T3 · Rủi ro Nợ xấu (NPL)",
    "T4 · Quy mô & Chi phí",
]

CITATIONS: Dict[str, List[Dict[str, str]]] = {
    "T1": [
        {
            "authors": "Ho, T. S. Y., & Saunders, A. (1981)",
            "title": "The Determinants of Bank Interest Margins: Theory and Empirical Evidence",
            "venue": "Journal of Financial and Quantitative Analysis, 16(4), 581–600",
            "doi": "10.2307/2330377",
            "role": "Mô hình đại lý (Dealership Model) nền tảng giải thích NIM theo rủi ro, cấu trúc thị trường và biến động lãi suất.",
        },
        {
            "authors": "Brunnermeier, M. K., & Pedersen, L. H. (2009)",
            "title": "Market Liquidity and Funding Liquidity",
            "venue": "The Review of Financial Studies, 22(6), 2201–2238",
            "doi": "10.1093/rfs/hhn098",
            "role": "Cơ sở thanh khoản nguồn vốn: tương tác giữa tăng trưởng tín dụng và độ ổn định tiền gửi khách hàng.",
        },
        {
            "authors": "Driscoll, J. C., & Kraay, A. C. (1998)",
            "title": "Consistent Covariance Matrix Estimation with Spatially Dependent Panel Data",
            "venue": "The Review of Economics and Statistics, 80(4), 549–560",
            "doi": "10.1162/003465398557825",
            "role": "Nền tảng sai số chuẩn kernel Bartlett kháng tự tương quan và tương quan chéo trong dữ liệu bảng ngân hàng.",
        },
    ],
    "T2": [
        {
            "authors": "Demirgüç-Kunt, A., & Huizinga, H. (2010)",
            "title": "Bank activity and funding strategies: The impact on risk and returns",
            "venue": "Journal of Financial Economics, 98(3), 626–650",
            "doi": "10.1016/j.jfineco.2010.06.004",
            "role": "Phân biệt chiến lược tài trợ bán lẻ (tiền gửi) và bán buôn (phi tiền gửi) lên biên sinh lời và rủi ro.",
        },
        {
            "authors": "Stiroh, K. J. (2004)",
            "title": "Diversification in Banking: Is Noninterest Income the Answer?",
            "venue": "Journal of Money, Credit and Banking, 36(5), 853–882",
            "doi": "10.1353/mcb.2004.0076",
            "role": "Kiểm chứng tác động đa dạng hóa danh mục/phân khúc khách hàng lên cấu trúc thu nhập ngân hàng.",
        },
        {
            "authors": "Maudos, J., & Solís, L. (2009)",
            "title": "The determinants of net interest income in the Mexican banking system: An integrated model",
            "venue": "Journal of Banking & Finance, 33(10), 1920–1931",
            "doi": "10.1016/j.jbankfin.2009.04.012",
            "role": "Mô hình tích hợp vai trò chi phí hoạt động, sức mạnh thị trường và cơ cấu khách hàng đối với biên lãi ròng.",
        },
    ],
    "T3": [
        {
            "authors": "Angbazo, L. (1997)",
            "title": "Commercial bank net interest margins, default risk, interest-rate risk, and off-balance sheet banking",
            "venue": "Journal of Banking & Finance, 21(1), 55–87",
            "doi": "10.1016/S0378-4266(96)00025-8",
            "role": "Chứng minh phần bù rủi ro tín dụng (default risk / NPL) là nhân tố cấu thành trực tiếp biên lãi ròng.",
        },
        {
            "authors": "Berger, A. N., & DeYoung, R. (1997)",
            "title": "Problem loans and cost efficiency in commercial banks",
            "venue": "Journal of Banking & Finance, 21(6), 849–870",
            "doi": "10.1016/S0378-4266(97)00003-4",
            "role": "Phân tích quan hệ nhân quả giữa nợ xấu (NPL) và hiệu quả chi phí vận hành (bad management / skimping).",
        },
        {
            "authors": "Cameron, A. C., & Miller, D. L. (2015)",
            "title": "A Practitioner's Guide to Cluster-Robust Inference",
            "venue": "Journal of Human Resources, 50(2), 317–372",
            "doi": "10.3368/jhr.50.2.317",
            "role": "Cảnh báo thiên lệch giảm sai số chuẩn (downward bias) khi số cụm ngân hàng nhỏ (N < 30).",
        },
    ],
    "T4": [
        {
            "authors": "Maudos, J., & Fernández de Guevara, J. (2004)",
            "title": "Factors explaining the interest margin in the banking sectors of the European Union",
            "venue": "Journal of Banking & Finance, 28(9), 2259–2281",
            "doi": "10.1016/j.jbankfin.2003.09.004",
            "role": "Mở rộng Dealership Model bổ sung chi phí hoạt động (Opex) và quy mô tài sản làm biến quyết định NIM.",
        },
        {
            "authors": "Demirgüç-Kunt, A., & Huizinga, H. (1999)",
            "title": "Determinants of Commercial Bank Interest Margins and Profitability: Some International Evidence",
            "venue": "The World Bank Economic Review, 13(2), 379–408",
            "doi": "10.1093/wber/13.2.379",
            "role": "Bằng chứng xuyên quốc gia về mối liên hệ giữa quy mô, chi phí vận hành, cấu trúc vốn và NIM.",
        },
        {
            "authors": "Hausman, J. A. (1978)",
            "title": "Specification Tests in Econometrics",
            "venue": "Econometrica, 46(6), 1251–1271",
            "doi": "10.2307/1913827",
            "role": "Kiểm định đặc tả lựa chọn giữa Fixed Effects (FE) và Random Effects (RE) trong dữ liệu bảng.",
        },
    ],
}

NEXT_GEN_REF = {
    "authors": "Roodman, D. (2009)",
    "title": "How to do xtabond2: An introduction to difference and system GMM in Stata",
    "venue": "The Stata Journal, 9(1), 86–136",
    "doi": "10.1177/1536867X0900900106",
}


def inject_custom_css() -> None:
    """Custom CSS theo chuẩn Apple HIG & Impeccable: trung tính, sắc nét, phân cấp rõ."""
    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: light;
            --bg: {PALETTE["bg"]};
            --surface: {PALETTE["surface"]};
            --sidebar: {PALETTE["sidebar"]};
            --border: {PALETTE["border"]};
            --ink: {PALETTE["ink"]};
            --ink-2: {PALETTE["ink_secondary"]};
            --ink-3: {PALETTE["ink_muted"]};
            --accent: {PALETTE["accent"]};
            --accent-soft: {PALETTE["accent_soft"]};
            --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI", system-ui, sans-serif;
            --ease-apple: cubic-bezier(0.22, 1, 0.36, 1);
        }}

        html, body, [class*="css"] {{
            font-family: var(--font-sans);
            color: var(--ink);
            -webkit-font-smoothing: antialiased;
        }}

        .stApp {{
            background-color: var(--bg);
            color: var(--ink);
        }}

        header[data-testid="stHeader"] {{
            background: rgba(245, 245, 247, 0.85);
            backdrop-filter: saturate(160%) blur(14px);
            border-bottom: 1px solid rgba(15, 23, 42, 0.06);
        }}

        .block-container {{
            max-width: 1280px;
            padding-top: 2.25rem;
            padding-bottom: 3.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }}

        section[data-testid="stSidebar"] {{
            background-color: var(--sidebar);
            border-right: 1px solid rgba(15, 23, 42, 0.08);
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.5rem;
            padding-left: 1.2rem;
            padding-right: 1.2rem;
        }}

        /* Hero Header */
        .hero-wrap {{
            padding: 0.25rem 0 1.25rem 0;
            border-bottom: 1px solid var(--border);
            margin-bottom: 1.25rem;
        }}
        .hero-eyebrow {{
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--accent);
            margin-bottom: 0.35rem;
        }}
        .hero-title {{
            font-size: 30px;
            font-weight: 700;
            letter-spacing: -0.025em;
            line-height: 1.18;
            color: var(--ink);
            margin: 0 0 0.4rem 0;
        }}
        .hero-sub {{
            font-size: 15px;
            line-height: 1.55;
            color: var(--ink-2);
            margin: 0;
            max-width: 820px;
        }}

        /* Meta Badges */
        .badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 0.85rem;
        }}
        .meta-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 12px;
            font-weight: 500;
            padding: 4px 11px;
            border-radius: 999px;
            background: var(--surface);
            border: 1px solid var(--border);
            color: var(--ink-2);
            font-variant-numeric: tabular-nums;
        }}
        .meta-pill.ok {{
            background: {PALETTE["positive_bg"]};
            border-color: rgba(21, 128, 61, 0.22);
            color: {PALETTE["positive"]};
        }}
        .meta-pill.warn {{
            background: {PALETTE["warning_bg"]};
            border-color: rgba(180, 83, 9, 0.24);
            color: {PALETTE["warning"]};
        }}
        .meta-pill.crit {{
            background: {PALETTE["critical_bg"]};
            border-color: rgba(185, 28, 28, 0.24);
            color: {PALETTE["critical"]};
        }}

        /* Elevated Cards */
        .apple-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 4px 14px rgba(15, 23, 42, 0.025);
            transition: border-color 180ms var(--ease-apple), box-shadow 180ms var(--ease-apple);
            margin-bottom: 0.85rem;
        }}
        .apple-card:hover {{
            border-color: rgba(15, 23, 42, 0.14);
        }}

        /* KPI Grid */
        .kpi-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            height: 100%;
        }}
        .kpi-label {{
            font-size: 12px;
            font-weight: 500;
            color: var(--ink-3);
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 24px;
            font-weight: 650;
            letter-spacing: -0.02em;
            color: var(--ink);
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .kpi-note {{
            font-size: 12px;
            color: var(--ink-2);
            margin-top: 0.35rem;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-note.pos {{ color: {PALETTE["positive"]}; }}
        .kpi-note.warn {{ color: {PALETTE["warning"]}; }}
        .kpi-note.crit {{ color: {PALETTE["critical"]}; }}

        /* Section Headers */
        .sec-header {{
            display: flex;
            align-items: baseline;
            gap: 10px;
            margin: 1.65rem 0 0.75rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid var(--border);
        }}
        .sec-num {{
            font-size: 12px;
            font-weight: 700;
            color: var(--accent);
            background: var(--accent-soft);
            padding: 2px 8px;
            border-radius: 6px;
            font-variant-numeric: tabular-nums;
        }}
        .sec-title {{
            font-size: 19px;
            font-weight: 650;
            letter-spacing: -0.015em;
            color: var(--ink);
            margin: 0;
        }}
        .sec-desc {{
            font-size: 13px;
            color: var(--ink-3);
            margin-left: auto;
        }}

        /* Pipeline Strip */
        .pipeline-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 10px;
            margin: 0.75rem 0 1rem 0;
        }}
        .pipe-step {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.8rem 0.9rem;
        }}
        .pipe-idx {{
            font-size: 12px;
            font-weight: 600;
            color: var(--accent);
            margin-bottom: 0.25rem;
            font-variant-numeric: tabular-nums;
        }}
        .pipe-name {{
            font-size: 13px;
            font-weight: 600;
            color: var(--ink);
            margin-bottom: 0.2rem;
        }}
        .pipe-detail {{
            font-size: 12px;
            line-height: 1.45;
            color: var(--ink-2);
        }}

        /* Citation Card */
        .cite-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            height: 100%;
        }}
        .cite-authors {{
            font-size: 13px;
            font-weight: 650;
            color: var(--ink);
        }}
        .cite-title {{
            font-size: 13px;
            font-style: italic;
            color: var(--ink);
            margin: 0.22rem 0;
            line-height: 1.4;
        }}
        .cite-venue {{
            font-size: 12px;
            color: var(--ink-3);
            margin-bottom: 0.45rem;
        }}
        .cite-role {{
            font-size: 12.5px;
            color: var(--ink-2);
            line-height: 1.48;
            margin-bottom: 0.5rem;
        }}
        .cite-link {{
            font-size: 12px;
            font-weight: 500;
            color: var(--accent) !important;
            text-decoration: none;
        }}
        .cite-link:hover {{
            text-decoration: underline;
        }}

        /* Audit Cards */
        .audit-item {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.6rem;
        }}
        .audit-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin-bottom: 0.3rem;
        }}
        .audit-title {{
            font-size: 13.5px;
            font-weight: 600;
            color: var(--ink);
        }}
        .audit-tag {{
            font-size: 12px;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 999px;
            white-space: nowrap;
        }}
        .audit-tag.CRITICAL {{ background: {PALETTE["critical_bg"]}; color: {PALETTE["critical"]}; }}
        .audit-tag.WARNING {{ background: {PALETTE["warning_bg"]}; color: {PALETTE["warning"]}; }}
        .audit-tag.INFO {{ background: {PALETTE["info_bg"]}; color: {PALETTE["info"]}; }}
        .audit-tag.PASS {{ background: {PALETTE["positive_bg"]}; color: {PALETTE["positive"]}; }}
        .audit-body {{
            font-size: 13px;
            line-height: 1.5;
            color: var(--ink-2);
        }}

        /* Strengths & Next Steps */
        .pillar-list {{
            margin: 0.35rem 0 0 0;
            padding-left: 1.1rem;
            font-size: 13.5px;
            line-height: 1.65;
            color: var(--ink-2);
        }}
        .pillar-list li {{
            margin-bottom: 0.35rem;
        }}

        /* Streamlit Widgets Polish */
        div[data-testid="stSegmentedControl"] button {{
            font-size: 13.5px;
            font-weight: 500;
            border-radius: 10px;
            padding: 0.45rem 0.9rem;
            transition: background-color 160ms var(--ease-apple), color 160ms var(--ease-apple);
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
            background: var(--surface);
            font-variant-numeric: tabular-nums;
        }}
        div.stDownloadButton > button {{
            border-radius: 10px;
            border: 1px solid var(--border);
            background: var(--surface);
            color: var(--ink);
            font-size: 13px;
            font-weight: 500;
        }}
        div.stDownloadButton > button:hover {{
            border-color: var(--accent);
            color: var(--accent);
        }}
        .formula-box {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.85rem 1.1rem;
            margin: 0.6rem 0 1rem 0;
            font-size: 14px;
        }}

        @media (max-width: 980px) {{
            .pipeline-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            .sec-desc {{ display: none; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            * {{ transition: none !important; animation: none !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# MODULE 1: BANK DATA AUDITOR & LOADER
# ==============================================================================
REQUIRED_COLS = ["Bank", "Year", "NIM", "Loans", "Total_Assets", "Deposits", "Operating_Expense"]

COL_ALIASES = {
    "bank": "Bank",
    "mã ck": "Bank",
    "ma ck": "Bank",
    "ticker": "Bank",
    "year": "Year",
    "năm": "Year",
    "nam": "Year",
    "nim": "NIM",
    "loans": "Loans",
    "total_assets": "Total_Assets",
    "deposits": "Deposits",
    "operating_expense": "Operating_Expense",
    "npl": "NPL",
    "casa": "CASA_real",
    "casa_proxy": "CASA_proxy_input",
}


class BankDataAuditor:
    """Đọc dữ liệu Excel/CSV động, đối chiếu sheet Data_Audit_Log và kiểm toán trực tiếp."""

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.columns = [str(c).strip() for c in out.columns]
        rename_map = {}
        for col in out.columns:
            low = col.lower()
            if low in COL_ALIASES and COL_ALIASES[low] not in out.columns:
                rename_map[col] = COL_ALIASES[low]
        if rename_map:
            out = out.rename(columns=rename_map)
        return out

    @staticmethod
    def read_source(
        file_bytes: Optional[bytes],
        file_name: str,
        preferred_sheet: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], List[str], str]:
        """Trả về (df_raw, df_audit_sheet, sheet_names, loaded_sheet)."""
        if file_bytes is None:
            if not DEFAULT_EXCEL_PATH.exists():
                raise FileNotFoundError(f"Không tìm thấy tệp mặc định: {DEFAULT_EXCEL_PATH.name}")
            xls = pd.ExcelFile(DEFAULT_EXCEL_PATH)
            sheets = xls.sheet_names
            target = preferred_sheet if preferred_sheet in sheets else (
                "Cleaned_Panel" if "Cleaned_Panel" in sheets else sheets[0]
            )
            df_raw = pd.read_excel(xls, sheet_name=target)
            df_audit = pd.read_excel(xls, sheet_name="Data_Audit_Log") if "Data_Audit_Log" in sheets else None
            return df_raw, df_audit, sheets, target

        lower = file_name.lower()
        if lower.endswith(".csv"):
            df_raw = pd.read_csv(io.BytesIO(file_bytes))
            return df_raw, None, ["CSV"], "CSV"

        xls = pd.ExcelFile(io.BytesIO(file_bytes))
        sheets = xls.sheet_names
        target = preferred_sheet if preferred_sheet in sheets else (
            "Cleaned_Panel" if "Cleaned_Panel" in sheets else sheets[0]
        )
        df_raw = pd.read_excel(xls, sheet_name=target)
        df_audit = pd.read_excel(xls, sheet_name="Data_Audit_Log") if "Data_Audit_Log" in sheets else None
        return df_raw, df_audit, sheets, target

    @staticmethod
    def audit_and_clean(
        df_raw: pd.DataFrame,
        df_audit_sheet: Optional[pd.DataFrame],
        source_label: str,
        has_audit_sheet: bool,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
        df = BankDataAuditor._normalize_columns(df_raw)
        missing_req = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing_req:
            raise ValueError(
                f"Dữ liệu thiếu cột bắt buộc: {', '.join(missing_req)}. "
                f"Các cột hiện có: {', '.join(df.columns.astype(str))}."
            )

        df["Bank"] = df["Bank"].astype(str).str.strip()
        for col in [c for c in df.columns if c != "Bank"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["Bank", "Year"]).copy()
        df["Year"] = df["Year"].astype(int)

        raw_rows = len(df)
        findings: List[Dict[str, str]] = []

        # 1. Trạng thái sheet Data_Audit_Log
        if has_audit_sheet and df_audit_sheet is not None and not df_audit_sheet.empty:
            findings.append({
                "Topic": "ALL",
                "Severity": "PASS",
                "Check": "Sheet Data_Audit_Log",
                "Detail": f"Đã đọc trực tiếp {len(df_audit_sheet)} bản ghi kiểm toán từ sheet Data_Audit_Log của tệp '{source_label}'.",
                "Action": "Đối chiếu chi tiết trong bảng nhật ký kiểm toán bên dưới.",
            })
        else:
            findings.append({
                "Topic": "ALL",
                "Severity": "WARNING",
                "Check": "Thiếu sheet Data_Audit_Log",
                "Detail": (
                    f"Tệp '{source_label}' hiện chỉ chứa dữ liệu bảng, chưa có sheet Data_Audit_Log đi kèm. "
                    "Hệ thống kích hoạt bộ kiểm toán tự động trực tiếp (live BankDataAuditor) trên dữ liệu đã nạp."
                ),
                "Action": "Tải lên tệp .xlsx đầy đủ gồm cả Cleaned_Panel và Data_Audit_Log để hiển thị nhật ký gốc.",
            })

        # 2. Phát hiện trùng lặp (Bank, Year)
        dup_mask = df.duplicated(subset=["Bank", "Year"], keep="first")
        n_dup = int(dup_mask.sum())
        if n_dup > 0:
            findings.append({
                "Topic": "ALL",
                "Severity": "WARNING",
                "Check": "Trùng khóa (Bank, Year)",
                "Detail": f"Phát hiện {n_dup} dòng trùng cặp (Bank, Year). Đã giữ lại bản ghi đầu tiên.",
                "Action": "Kiểm tra nguồn hợp nhất nhiều sheet Excel.",
            })
            df = df.loc[~dup_mask].copy()

        # 3. Kiểm tra giá trị không hợp lệ tài chính (Loans <= 0, Total_Assets <= 0, Deposits <= 0)
        bad_loans = df[df["Loans"].isna() | (df["Loans"] <= 0)]
        bad_assets = df[df["Total_Assets"].isna() | (df["Total_Assets"] <= 0)]
        bad_dep = df[df["Deposits"].isna() | (df["Deposits"] <= 0)]
        invalid_mask = (
            df["Loans"].isna() | (df["Loans"] <= 0)
            | df["Total_Assets"].isna() | (df["Total_Assets"] <= 0)
            | df["Deposits"].isna() | (df["Deposits"] <= 0)
        )
        n_invalid = int(invalid_mask.sum())
        if n_invalid > 0:
            samples = [
                f"{r.Bank} {int(r.Year)} (Loans={r.Loans}, Assets={r.Total_Assets}, Dep={r.Deposits})"
                for r in df.loc[invalid_mask].head(5).itertuples()
            ]
            findings.append({
                "Topic": "T1",
                "Severity": "CRITICAL",
                "Check": "Vi phạm ràng buộc tài chính (> 0)",
                "Detail": (
                    f"Loại bỏ {n_invalid} quan sát có Loans/Total_Assets/Deposits ≤ 0 hoặc NaN "
                    f"(ví dụ: {'; '.join(samples)})."
                ),
                "Action": "Đối soát lại báo cáo tài chính kiểm toán gốc (lỗi tương tự OCB 2023 Loans=0 trong bản dữ liệu cũ).",
            })
        else:
            findings.append({
                "Topic": "T1",
                "Severity": "PASS",
                "Check": "Ràng buộc dương (Loans, Assets, Deposits > 0)",
                "Detail": f"Toàn bộ {raw_rows} quan sát thỏa mãn Loans > 0, Total_Assets > 0 và Deposits > 0.",
                "Action": "Không cần loại bỏ dòng lỗi dương tính.",
            })

        df_clean = df.loc[~invalid_mask].sort_values(["Bank", "Year"]).reset_index(drop=True)

        # 4. Kiểm tra dấu hiệu dữ liệu giả lập (Cell 25 fallback trong Untitled8.ipynb)
        synthetic_flag = False
        if len(df_clean) >= 30:
            nim_vals = df_clean["NIM"].dropna()
            nim_min, nim_max = float(nim_vals.min()), float(nim_vals.max())
            # Kiểm định đồng nhất KS trên khoảng [0.015, 0.045] giống Cell 25
            if 0.0145 <= nim_min <= 0.0165 and 0.0435 <= nim_max <= 0.0455:
                ks_stat, ks_p = stats.kstest((nim_vals - 0.015) / 0.030, "uniform")
                if ks_p > 0.15:
                    synthetic_flag = True
                    findings.append({
                        "Topic": "ALL",
                        "Severity": "CRITICAL",
                        "Check": "Phát hiện dữ liệu giả lập (Notebook Cell 25 fallback)",
                        "Detail": (
                            f"Phân phối NIM (min={nim_min:.4f}, max={nim_max:.4f}, KS p-value={ks_p:.3f}) khớp "
                            "với khối sinh dữ liệu ngẫu nhiên đều np.random.uniform(0.015, 0.045) trong Cell 25 "
                            "của notebook gốc khi tệp /content/Data_NHTM_Audited_Clean.xlsx chưa tồn tại."
                        ),
                        "Action": (
                            "Chỉ dùng bộ dữ liệu này để kiểm thử luồng pipeline & giao diện. "
                            "Để bảo vệ luận án hoặc công bố học thuật, bắt buộc thay thế bằng BCTC thực đã kiểm toán."
                        ),
                    })

        # 5. Cảnh báo biến thay thế CASA_proxy
        has_real_casa = "CASA_real" in df_clean.columns and df_clean["CASA_real"].notna().sum() > 0
        if not has_real_casa:
            findings.append({
                "Topic": "T1",
                "Severity": "WARNING",
                "Check": "CASA_proxy chưa phải CASA thực",
                "Detail": (
                    "Tệp dữ liệu chưa có cột tiền gửi không kỳ hạn (Demand Deposits / CASA thực). "
                    "Hệ thống sử dụng tỷ lệ Deposit_to_Assets_Ratio = Deposits / Total_Assets để phản ánh cấu trúc tiền gửi."
                ),
                "Action": "Thu thập thuyết minh tiền gửi khách hàng (không kỳ hạn / tổng tiền gửi) cho từng NHTM.",
            })

        # 6. Cảnh báo biến NPL (thiếu hoặc bị hằng số do ffill/bfill)
        if "NPL" not in df_clean.columns:
            findings.append({
                "Topic": "T3",
                "Severity": "WARNING",
                "Check": "Thiếu cột NPL trong tệp hiện tại",
                "Detail": (
                    "Sheet hiện tại chỉ chứa 7 cột cơ sở (không có NPL). Trong notebook gốc (Cell 16), "
                    "NPL gốc bị khuyết 119/143 dòng trước khi dùng ffill/bfill dẫn đến chuỗi hằng số theo ngân hàng."
                ),
                "Action": "Bổ sung cột NPL thực tế theo phân loại nợ nhóm 3–5 từ BCTC kiểm toán hoặc NHNN.",
            })
        else:
            n_nan_npl = int(df_clean["NPL"].isna().sum())
            const_banks = [
                b for b, grp in df_clean.groupby("Bank")
                if grp["NPL"].notna().sum() >= 3 and grp["NPL"].dropna().nunique() == 1
            ]
            if const_banks or n_nan_npl > 0:
                findings.append({
                    "Topic": "T3",
                    "Severity": "CRITICAL" if const_banks else "WARNING",
                    "Check": "Chất lượng chuỗi NPL (nguy cơ ffill/bfill)",
                    "Detail": (
                        f"NPL khuyết {n_nan_npl}/{len(df_clean)} dòng; "
                        f"phát hiện {len(const_banks)} ngân hàng có NPL hằng số ({', '.join(const_banks[:6]) or 'không'})."
                    ),
                    "Action": "Không áp dụng ffill/bfill cho NPL; giữ NaN tự nhiên hoặc trích xuất bổ sung thuyết minh BCTC.",
                })

        # 7. Cảnh báo phân khúc Retail / Corporate
        if "Retail_Loans" not in df_clean.columns:
            findings.append({
                "Topic": "T2",
                "Severity": "WARNING",
                "Check": "Phân khúc Retail/Corporate là biến tổng hợp từ ROI",
                "Detail": (
                    "Dữ liệu gốc chưa tách dư nợ/tiền gửi theo đối tượng khách hàng. Tab T2 tái lập công thức "
                    "Cell 19 của notebook (ROI từ Opex, LDR, 1−Size) chỉ nhằm mục đích minh họa cơ chế mô hình."
                ),
                "Action": "Thu thập thuyết minh cơ cấu dư nợ/tiền gửi theo phân khúc cá nhân vs doanh nghiệp để kiểm định thực.",
            })

        # 8. Số cụm ngân hàng nhỏ (N_entities < 30)
        n_banks = int(df_clean["Bank"].nunique())
        if n_banks < 30:
            findings.append({
                "Topic": "ALL",
                "Severity": "WARNING",
                "Check": f"Số cụm ngân hàng nhỏ (N = {n_banks} < 30)",
                "Detail": (
                    f"Mẫu hiện có {n_banks} ngân hàng. Theo Cameron & Miller (2015), sai số chuẩn gộp cụm "
                    "(cluster-robust SE) có thể thiên lệch giảm khi G < 30; ưu tiên đọc kèm Driscoll-Kraay kernel Bartlett."
                ),
                "Action": "Mở rộng mẫu lên 25–30 NHTM niêm yết/UPCoM giai đoạn 2011–2024 và áp dụng wild cluster bootstrap.",
            })

        # 9. Kiểm tra biến vĩ mô & Opex/Size
        findings.append({
            "Topic": "T4",
            "Severity": "INFO",
            "Check": "Thiếu biến vĩ mô kiểm soát & đồng thời hóa (Endogeneity)",
            "Detail": (
                "Chưa tích hợp GDP, CPI, lãi suất điều hành NHNN; mô hình TW-FE hấp thụ cú sốc chung theo năm "
                "nhưng chưa xử lý nội sinh động (NIM trễ) như Dynamic Panel System GMM."
            ),
            "Action": "Bổ sung chuỗi vĩ mô (GSO/SBV/World Bank) và kiểm định System GMM (Roodman, 2009) khi mở rộng N.",
        })

        audit_summary = {
            "source_label": source_label,
            "has_audit_sheet": has_audit_sheet,
            "raw_rows": raw_rows,
            "clean_rows": len(df_clean),
            "dropped_rows": raw_rows - len(df_clean),
            "n_banks": n_banks,
            "year_min": int(df_clean["Year"].min()) if len(df_clean) else None,
            "year_max": int(df_clean["Year"].max()) if len(df_clean) else None,
            "synthetic_flag": synthetic_flag,
            "has_npl": "NPL" in df_clean.columns and df_clean["NPL"].notna().sum() > 0,
            "has_real_casa": has_real_casa,
            "findings": findings,
        }

        auto_audit_df = pd.DataFrame(findings)
        return df_clean, auto_audit_df, audit_summary


# ==============================================================================
# MODULE 2: FEATURE ENGINEERING
# ==============================================================================
def _min_max(series: pd.Series) -> pd.Series:
    lo, hi = series.min(), series.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series(0.5, index=series.index)
    return (series - lo) / (hi - lo)


class BankFeatureEngineer:
    """Tính biến trực tiếp không ffill/bfill; tùy chọn Winsorize 1%–99%."""

    @staticmethod
    def build_features(df_clean: pd.DataFrame, winsorize: bool = False) -> pd.DataFrame:
        df = df_clean.sort_values(["Bank", "Year"]).copy()
        df["Loan_Growth"] = df.groupby("Bank")["Loans"].pct_change()
        df["Deposit_Growth"] = df.groupby("Bank")["Deposits"].pct_change()
        df["GAP"] = df["Loan_Growth"] - df["Deposit_Growth"]
        df["Deposit_to_Assets_Ratio"] = df["Deposits"] / df["Total_Assets"]
        df["GAP_x_DepToAssets"] = df["GAP"] * df["Deposit_to_Assets_Ratio"]
        df["Log_Assets"] = np.log(df["Total_Assets"])
        df["Opex_Ratio"] = df["Operating_Expense"] / df["Total_Assets"]
        df["LDR"] = df["Loans"] / df["Deposits"]

        # Biến phân khúc tổng hợp (chỉ phục vụ khám phá T2 theo Cell 19 của notebook)
        df["LDR_scaled"] = _min_max(df["LDR"].fillna(df["LDR"].median()))
        df["Opex_scaled"] = _min_max(df["Opex_Ratio"].fillna(df["Opex_Ratio"].median()))
        df["Size_inv_scaled"] = 1.0 - _min_max(df["Log_Assets"])
        df["ROI"] = 0.4 * df["Opex_scaled"] + 0.3 * df["LDR_scaled"] + 0.3 * df["Size_inv_scaled"]

        df["Retail_Loan_Share"] = 0.2 + 0.5 * df["ROI"]
        df["Retail_Loans"] = df["Loans"] * df["Retail_Loan_Share"]
        df["Corporate_Loans"] = df["Loans"] * (1.0 - df["Retail_Loan_Share"])

        df["Retail_Deposit_Share"] = 0.3 + 0.4 * df["ROI"]
        df["Retail_Deposits"] = df["Deposits"] * df["Retail_Deposit_Share"]
        df["Corporate_Deposits"] = df["Deposits"] * (1.0 - df["Retail_Deposit_Share"])

        df["GAP_Retail"] = (
            df.groupby("Bank")["Retail_Loans"].pct_change()
            - df.groupby("Bank")["Retail_Deposits"].pct_change()
        )
        df["GAP_Corporate"] = (
            df.groupby("Bank")["Corporate_Loans"].pct_change()
            - df.groupby("Bank")["Corporate_Deposits"].pct_change()
        )
        df["GAP_Retail_x_Dep"] = df["GAP_Retail"] * df["Deposit_to_Assets_Ratio"]
        df["GAP_Corporate_x_Dep"] = df["GAP_Corporate"] * df["Deposit_to_Assets_Ratio"]

        roi_mean = df.groupby("Bank")["ROI"].transform("mean")
        df["Segment_Focus"] = np.where(roi_mean >= roi_mean.median(), "Thiên hướng Bán lẻ", "Thiên hướng Bán buôn")

        if winsorize:
            w_cols = ["NIM", "GAP", "GAP_Retail", "GAP_Corporate", "Deposit_to_Assets_Ratio", "Opex_Ratio", "LDR"]
            if "NPL" in df.columns:
                w_cols.append("NPL")
            for col in w_cols:
                idx = df[col].notna()
                if idx.sum() >= 20:
                    df.loc[idx, col] = np.asarray(mstats.winsorize(df.loc[idx, col], limits=[0.01, 0.01]))
            df["GAP_x_DepToAssets"] = df["GAP"] * df["Deposit_to_Assets_Ratio"]
            df["GAP_Retail_x_Dep"] = df["GAP_Retail"] * df["Deposit_to_Assets_Ratio"]
            df["GAP_Corporate_x_Dep"] = df["GAP_Corporate"] * df["Deposit_to_Assets_Ratio"]

        return df


# ==============================================================================
# MODULE 3: ECONOMETRIC ENGINE
# ==============================================================================
@dataclass
class ModelSummary:
    name: str
    n_obs: int
    n_entities: int
    r2_within: float
    r2_overall: float
    coefficients: Dict[str, float]
    std_errors: Dict[str, float]
    t_stats: Dict[str, float]
    p_values: Dict[str, float]
    cov_matrix: Optional[pd.DataFrame] = None


def stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


class BankEconometricEngine:
    """Ước lượng PanelOLS (Robust, Driscoll-Kraay Bartlett, Two-Way FE, Clustered), RE & Hausman."""

    @staticmethod
    def fit_panel(
        df_feat: pd.DataFrame,
        exog_cols: List[str],
        name: str,
        endog_col: str = "NIM",
        entity_effects: bool = True,
        time_effects: bool = False,
        cov_type: str = "robust",
        **fit_kwargs,
    ) -> Optional[ModelSummary]:
        req = ["Bank", "Year", endog_col] + exog_cols
        sub = df_feat[req].dropna().copy()
        if len(sub) < max(15, len(exog_cols) + 5) or sub["Bank"].nunique() < 2:
            return None
        panel = sub.set_index(["Bank", "Year"])
        exog = sm.add_constant(panel[exog_cols], has_constant="add")
        endog = panel[endog_col]
        res = PanelOLS(
            endog,
            exog,
            entity_effects=entity_effects,
            time_effects=time_effects,
            drop_absorbed=True,
        ).fit(cov_type=cov_type, **fit_kwargs)
        return ModelSummary(
            name=name,
            n_obs=int(res.nobs),
            n_entities=int(sub["Bank"].nunique()),
            r2_within=float(res.rsquared_within),
            r2_overall=float(res.rsquared_overall),
            coefficients=res.params.to_dict(),
            std_errors=res.std_errors.to_dict(),
            t_stats=res.tstats.to_dict(),
            p_values=res.pvalues.to_dict(),
            cov_matrix=res.cov,
        )

    @staticmethod
    def fit_hausman(df_feat: pd.DataFrame, exog_cols: List[str], endog_col: str = "NIM") -> Optional[Dict[str, float]]:
        req = ["Bank", "Year", endog_col] + exog_cols
        sub = df_feat[req].dropna().copy()
        if len(sub) < 20 or sub["Bank"].nunique() < 3:
            return None
        panel = sub.set_index(["Bank", "Year"])
        exog = sm.add_constant(panel[exog_cols], has_constant="add")
        endog = panel[endog_col]
        fe = PanelOLS(endog, exog, entity_effects=True).fit()
        re = RandomEffects(endog, exog).fit()
        b_fe = fe.params.drop("const", errors="ignore")
        b_re = re.params.drop("const", errors="ignore")
        common = [c for c in b_fe.index if c in b_re.index]
        diff = b_fe[common] - b_re[common]
        cov_diff = fe.cov.loc[common, common] - re.cov.loc[common, common]
        try:
            stat = float(diff.T @ np.linalg.inv(cov_diff.values) @ diff.values)
        except np.linalg.LinAlgError:
            stat = float(diff.T @ np.linalg.pinv(cov_diff.values) @ diff.values)
        df_deg = len(common)
        if stat < 0:
            # Ma trận hiệp phương sai hiệu không xác định dương hữu hạn — sử dụng abs + cảnh báo
            p_val = float("nan")
        else:
            p_val = float(1.0 - stats.chi2.cdf(stat, df_deg))
        return {"chi2": stat, "df": df_deg, "p_value": p_val, "n_obs": int(fe.nobs)}

    @staticmethod
    def compute_vif(df_feat: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        sub = df_feat[cols].dropna()
        if len(sub) < len(cols) + 5:
            return pd.DataFrame(columns=["Biến số", "VIF", "Đánh giá"])
        X = sm.add_constant(sub, has_constant="add")
        rows = []
        for i, col in enumerate(cols):
            val = float(variance_inflation_factor(X.values, i + 1))
            level = "Cao (≥ 10)" if val >= 10 else ("Cần lưu ý (5–10)" if val >= 5 else "An toàn (< 5)")
            rows.append({"Biến số": col, "VIF": round(val, 2), "Đánh giá": level})
        return pd.DataFrame(rows)


# ==============================================================================
# UI HELPERS & PLOTLY STYLING
# ==============================================================================
PLOTLY_LAYOUT_BASE = dict(
    font=dict(
        family='-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", system-ui, sans-serif',
        size=12,
        color=PALETTE["ink"],
    ),
    paper_bgcolor=PALETTE["surface"],
    plot_bgcolor=PALETTE["surface"],
    margin=dict(l=52, r=28, t=72, b=58),
    hoverlabel=dict(bgcolor="#1D1D1F", font_size=12, font_color="#FCFCFD"),
    xaxis=dict(gridcolor="rgba(15,23,42,0.06)", zerolinecolor="rgba(15,23,42,0.12)", showline=False, automargin=True),
    yaxis=dict(gridcolor="rgba(15,23,42,0.06)", zerolinecolor="rgba(15,23,42,0.12)", showline=False, automargin=True),
)


def style_fig(fig: go.Figure, title: str, height: int = 360, legend_top: bool = False) -> go.Figure:
    margin = dict(l=52, r=28, t=82 if legend_top else 56, b=58)
    fig.update_layout(
        **{k: v for k, v in PLOTLY_LAYOUT_BASE.items() if k != "margin"},
        margin=margin,
        title=dict(text=title, font=dict(size=14, color=PALETTE["ink"]), x=0.02, y=0.96, yanchor="top"),
        height=height,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5),
        ),
    )
    return fig


def section_header(num: str, title: str, desc: str = "") -> None:
    desc_html = f'<span class="sec-desc">{desc}</span>' if desc else ""
    st.markdown(
        f'<div class="sec-header"><span class="sec-num">{num}</span>'
        f'<h2 class="sec-title">{title}</h2>{desc_html}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_row(items: List[Tuple[str, str, str, str]]) -> None:
    """items: list of (label, value, note, tone: ''|'pos'|'warn'|'crit')."""
    cols = st.columns(len(items), gap="small")
    for col, (label, value, note, tone) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-note {tone}">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def models_comparison_df(models: List[ModelSummary], var_order: List[str]) -> pd.DataFrame:
    rows = []
    for var in var_order:
        row = {"Biến số": var}
        for m in models:
            if var in m.coefficients:
                c = m.coefficients[var]
                p = m.p_values[var]
                se = m.std_errors[var]
                row[m.name] = f"{c:+.4f}{stars(p)} ({se:.4f}, p={p:.3f})"
            else:
                row[m.name] = "—"
        rows.append(row)
    rows.append({"Biến số": "Số quan sát (N)", **{m.name: str(m.n_obs) for m in models}})
    rows.append({"Biến số": "Số NHTM (Entities)", **{m.name: str(m.n_entities) for m in models}})
    rows.append({"Biến số": "R² Within", **{m.name: f"{m.r2_within:.4f}" for m in models}})
    return pd.DataFrame(rows)


def render_citations(topic_key: str) -> None:
    cites = CITATIONS[topic_key]
    cols = st.columns(len(cites), gap="small")
    for col, c in zip(cols, cites):
        url = f"https://doi.org/{c['doi']}"
        with col:
            st.markdown(
                f"""
                <div class="cite-card">
                    <div class="cite-authors">{c["authors"]}</div>
                    <div class="cite-title">{c["title"]}</div>
                    <div class="cite-venue">{c["venue"]}</div>
                    <div class="cite-role">{c["role"]}</div>
                    <a class="cite-link" href="{url}" target="_blank" rel="noopener">DOI: {c["doi"]} ↗</a>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_pipeline_strip(steps: List[Tuple[str, str, str]]) -> None:
    cards = "".join(
        f'<div class="pipe-step"><div class="pipe-idx">{idx}</div>'
        f'<div class="pipe-name">{name}</div><div class="pipe-detail">{detail}</div></div>'
        for idx, name, detail in steps
    )
    st.markdown(f'<div class="pipeline-grid">{cards}</div>', unsafe_allow_html=True)


def render_audit_section(topic_key: str, audit_summary: Dict[str, object], df_audit_sheet: Optional[pd.DataFrame]) -> None:
    findings = [f for f in audit_summary["findings"] if f["Topic"] in ("ALL", topic_key)]
    for f in findings:
        sev = f["Severity"]
        st.markdown(
            f"""
            <div class="audit-item">
                <div class="audit-top">
                    <span class="audit-title">{f["Check"]}</span>
                    <span class="audit-tag {sev}">{sev}</span>
                </div>
                <div class="audit-body">{f["Detail"]}<br><strong>Khuyến nghị:</strong> {f["Action"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if df_audit_sheet is not None and not df_audit_sheet.empty:
        with st.expander(f"Xem toàn bộ sheet gốc Data_Audit_Log ({len(df_audit_sheet)} dòng)", expanded=False):
            st.dataframe(df_audit_sheet, width="stretch", hide_index=True)
    else:
        with st.expander("Đối chiếu các lỗi kiểm toán đã ghi nhận trong notebook gốc (Untitled8.ipynb)", expanded=False):
            hist_df = pd.DataFrame([
                {"Vị trí": "Dữ liệu gốc / OCB 2023", "Vấn đề": "Loans = 0 tại OCB 2023 (vi phạm kế toán)", "Trạng thái trong app": "Đã chặn tự động qua điều kiện Loans > 0"},
                {"Vị trí": "Cell 16 (NPL)", "Vấn đề": "NPL khuyết 119/143 dòng; ffill/bfill tạo chuỗi hằng số theo ngân hàng", "Trạng thái trong app": "Loại bỏ ffill/bfill; phát hiện hằng số tự động"},
                {"Vị trí": "Cell 19 (CASA_proxy)", "Vấn đề": "Dùng Deposits / Total_Assets thay cho tiền gửi không kỳ hạn thực", "Trạng thái trong app": "Ghi nhãn trung thực là proxy cấu trúc tiền gửi"},
                {"Vị trí": "Cell 19 (Retail/Corporate)", "Vấn đề": "Phân rã dư nợ/tiền gửi bằng ROI tự tạo (0.4·Opex + 0.3·LDR + 0.3·(1−Size))", "Trạng thái trong app": "Cảnh báo rõ tại Tab T2, không coi là số liệu thật"},
                {"Vị trí": "Cell 25 (File mặc định)", "Vấn đề": "Tệp Data_NHTM_Audited_Clean.xlsx tạo fallback bằng np.random.uniform khi thiếu file gốc", "Trạng thái trong app": "Phát hiện bằng kiểm định KS & hiển thị banner cảnh báo"},
                {"Vị trí": "Cell 28 (Cỡ cụm nhỏ)", "Vấn đề": "11 ngân hàng (< 30 cụm) gây thiên lệch giảm SE trong cluster-robust", "Trạng thái trong app": "Chạy song song Driscoll-Kraay kernel Bartlett"},
            ])
            st.dataframe(hist_df, width="stretch", hide_index=True)


def render_strengths_next_steps(strengths: List[str], next_steps: List[str]) -> None:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        items = "".join(f"<li>{s}</li>" for s in strengths)
        st.markdown(
            f'<div class="apple-card"><div style="font-size:14px;font-weight:650;color:{PALETTE["positive"]};">'
            f'Lợi thế phương pháp & kiến trúc</div><ul class="pillar-list">{items}</ul></div>',
            unsafe_allow_html=True,
        )
    with c2:
        items = "".join(f"<li>{n}</li>" for n in next_steps)
        st.markdown(
            f'<div class="apple-card"><div style="font-size:14px;font-weight:650;color:{PALETTE["accent"]};">'
            f'Hướng nâng cấp & bước hành động</div><ul class="pillar-list">{items}</ul></div>',
            unsafe_allow_html=True,
        )


def serialize_models(models: List[ModelSummary]) -> str:
    payload = {}
    for m in models:
        payload[m.name] = {
            "n_obs": m.n_obs,
            "n_entities": m.n_entities,
            "r2_within": round(m.r2_within, 6),
            "r2_overall": round(m.r2_overall, 6),
            "coefficients": m.coefficients,
            "std_errors": m.std_errors,
            "t_stats": m.t_stats,
            "p_values": m.p_values,
        }
    return json.dumps(payload, indent=2, ensure_ascii=False)


# ==============================================================================
# CACHED DATA LOADER
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_and_audit_cached(
    file_bytes: Optional[bytes],
    file_name: str,
    preferred_sheet: Optional[str],
):
    df_raw, df_audit_sheet, sheets, loaded_sheet = BankDataAuditor.read_source(
        file_bytes, file_name, preferred_sheet
    )
    has_audit = df_audit_sheet is not None
    df_clean, auto_audit_df, summary = BankDataAuditor.audit_and_clean(
        df_raw, df_audit_sheet, file_name, has_audit
    )
    return df_clean, df_audit_sheet, auto_audit_df, summary, sheets, loaded_sheet


# ==============================================================================
# TOPIC RENDERERS
# ==============================================================================
def render_topic_t1(
    df_feat: pd.DataFrame,
    audit_summary: Dict[str, object],
    df_audit_sheet: Optional[pd.DataFrame],
) -> None:
    exog = ["GAP", "Deposit_to_Assets_Ratio", "GAP_x_DepToAssets", "Log_Assets", "Opex_Ratio"]
    m_a = BankEconometricEngine.fit_panel(df_feat, exog, "Model A · FE Robust", cov_type="robust")
    m_b = BankEconometricEngine.fit_panel(df_feat, exog, "Model B · FE Driscoll-Kraay", cov_type="kernel", kernel="bartlett")
    m_c = BankEconometricEngine.fit_panel(df_feat, exog, "Model C · Two-Way FE", time_effects=True, cov_type="robust")
    models = [m for m in (m_a, m_b, m_c) if m is not None]

    section_header("01", "Kết quả & Biểu đồ Tương tác", "PanelOLS song song: FE Robust · Driscoll-Kraay · Two-Way FE")
    if not models:
        st.error("Không đủ quan sát sau lọc để ước lượng mô hình T1. Hãy mở rộng phạm vi ngân hàng hoặc năm.")
        return

    ref = m_b or m_a or models[0]
    b_gap = ref.coefficients.get("GAP", float("nan"))
    p_gap = ref.p_values.get("GAP", float("nan"))
    b_int = ref.coefficients.get("GAP_x_DepToAssets", float("nan"))
    p_int = ref.p_values.get("GAP_x_DepToAssets", float("nan"))
    threshold = (-b_gap / b_int) if (not math.isnan(b_int) and abs(b_int) > 1e-8) else float("nan")

    render_kpi_row([
        ("Hệ số GAP (Driscoll-Kraay)", f"{b_gap:+.4f}{stars(p_gap)}", f"p = {p_gap:.4f} | Model B", "pos" if p_gap < 0.05 else "warn"),
        ("Tương tác GAP × Dep/Assets", f"{b_int:+.4f}{stars(p_int)}", f"p = {p_int:.4f} | Hiệu ứng điều tiết", "pos" if p_int < 0.05 else "warn"),
        ("Ngưỡng đảo chiều Dep/Assets", f"{threshold*100:.1f}%" if 0 < threshold < 1.5 else "Ngoài biên", "Điểm ∂NIM/∂GAP = 0", ""),
        ("R² Within (FE)", f"{ref.r2_within:.4f}", f"N = {ref.n_obs} quan sát · {ref.n_entities} NHTM", ""),
    ])

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    st.caption("Bảng so sánh ước lượng: Hệ số (sai số chuẩn, p-value) · *** p<0.01, ** p<0.05, * p<0.10")
    st.dataframe(models_comparison_df(models, ["const"] + exog), width="stretch", hide_index=True)

    # Coefficient CI + Marginal Effect side by side
    col_coef, c_me = st.columns([1.05, 1.05], gap="medium")
    with col_coef:
        fig_coef = go.Figure()
        colors = [PALETTE["accent"], PALETTE["teal"], PALETTE["slate"]]
        vars_plot = ["GAP", "Deposit_to_Assets_Ratio", "GAP_x_DepToAssets", "Log_Assets", "Opex_Ratio"]
        short_labels = ["GAP", "Dep/Assets", "GAP×Dep", "Log Assets", "Opex"]
        for m, clr in zip(models, colors):
            ys = [m.coefficients.get(v, np.nan) for v in vars_plot]
            errs = [1.96 * m.std_errors.get(v, np.nan) for v in vars_plot]
            fig_coef.add_trace(
                go.Scatter(
                    x=short_labels,
                    y=ys,
                    error_y=dict(type="data", array=errs, visible=True, thickness=1.5, width=5),
                    mode="markers",
                    name=m.name.replace("Model ", "").split(" · ")[1],
                    marker=dict(size=9, color=clr),
                )
            )
        fig_coef.add_hline(y=0, line_dash="dash", line_color="rgba(15,23,42,0.35)", line_width=1)
        st.plotly_chart(style_fig(fig_coef, "Hệ số ước lượng & KTC 95%", height=345, legend_top=True), width="stretch")

    with c_me:
        dep_grid = np.linspace(
            max(0.45, float(df_feat["Deposit_to_Assets_Ratio"].min())),
            min(1.00, float(df_feat["Deposit_to_Assets_Ratio"].max())),
            60,
        )
        me_vals = b_gap + b_int * dep_grid
        se_vals = np.zeros_like(dep_grid)
        if ref.cov_matrix is not None and "GAP" in ref.cov_matrix.index and "GAP_x_DepToAssets" in ref.cov_matrix.index:
            v_g = float(ref.cov_matrix.loc["GAP", "GAP"])
            v_i = float(ref.cov_matrix.loc["GAP_x_DepToAssets", "GAP_x_DepToAssets"])
            c_gi = float(ref.cov_matrix.loc["GAP", "GAP_x_DepToAssets"])
            se_vals = np.sqrt(np.maximum(0.0, v_g + (dep_grid ** 2) * v_i + 2.0 * dep_grid * c_gi))
        fig_me = go.Figure()
        fig_me.add_trace(go.Scatter(
            x=np.concatenate([dep_grid * 100, (dep_grid * 100)[::-1]]),
            y=np.concatenate([me_vals + 1.96 * se_vals, (me_vals - 1.96 * se_vals)[::-1]]),
            fill="toself",
            fillcolor="rgba(0,102,204,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="KTC 95%",
            hoverinfo="skip",
        ))
        fig_me.add_trace(go.Scatter(
            x=dep_grid * 100, y=me_vals, mode="lines",
            line=dict(color=PALETTE["accent"], width=2.4), name="∂NIM / ∂GAP",
        ))
        fig_me.add_hline(y=0, line_dash="dash", line_color="rgba(185,28,28,0.5)", line_width=1)
        fig_me.update_xaxes(title_text="Tiền gửi / Tổng tài sản (%)")
        fig_me.update_yaxes(title_text="∂NIM / ∂GAP")
        st.plotly_chart(style_fig(fig_me, "Tác động biên có điều kiện (∂NIM / ∂GAP)", height=345, legend_top=True), width="stretch")

    fig_sc = px.scatter(
        df_feat.dropna(subset=["GAP", "NIM"]),
        x="GAP",
        y="NIM",
        color="Deposit_to_Assets_Ratio",
        hover_data=["Bank", "Year", "Opex_Ratio"],
        color_continuous_scale="Blues",
        labels={"GAP": "GAP (Tăng trưởng Tín dụng − Huy động)", "NIM": "NIM", "Deposit_to_Assets_Ratio": "Dep/Assets"},
    )
    fig_sc.update_traces(marker=dict(size=8, opacity=0.82, line=dict(width=0.5, color="#FFFFFF")))
    fig_sc.update_coloraxes(colorbar_title="Dep/TA", colorbar_len=0.75)
    st.plotly_chart(style_fig(fig_sc, "Phân tán GAP vs NIM theo tỷ trọng tiền gửi", height=320), width="stretch")

    # Interactive Simulator
    with st.expander("Bộ mô phỏng kịch bản biên độ (Scenario Lab dựa trên hệ số Model B)", expanded=True):
        s1, s2, s3 = st.columns(3, gap="medium")
        with s1:
            sim_gap = st.slider("Thay đổi ΔGAP (điểm phần trăm)", -20.0, 20.0, 5.0, 0.5) / 100.0
        with s2:
            dep_med = float(df_feat["Deposit_to_Assets_Ratio"].median()) * 100
            sim_dep = st.slider("Tỷ trọng Tiền gửi / Tài sản (%)", 50.0, 95.0, round(dep_med, 1), 0.5) / 100.0
        with s3:
            sim_opex = st.slider("Thay đổi ΔOpex/Assets (bps)", -100, 100, 0, 5) / 10000.0
        delta_nim = (b_gap + b_int * sim_dep) * sim_gap + ref.coefficients.get("Opex_Ratio", 0.0) * sim_opex
        sign_txt = "Mở rộng biên lãi" if delta_nim > 0 else ("Thu hẹp biên lãi" if delta_nim < 0 else "Trung tính")
        st.markdown(
            f'<div class="apple-card" style="margin-bottom:0;display:flex;justify-content:space-between;align-items:center;">'
            f'<div><strong>Ước tính biến động ΔNIM (điểm cơ bản):</strong> {sign_txt} ở mức Dep/Assets = {sim_dep*100:.1f}%.</div>'
            f'<div style="font-size:22px;font-weight:700;color:{PALETTE["accent"]};font-variant-numeric:tabular-nums;">'
            f'{delta_nim*10000:+.1f} bps</div></div>',
            unsafe_allow_html=True,
        )

    # Export row
    ec1, ec2, _ = st.columns([1, 1, 2])
    with ec1:
        st.download_button(
            "Tải kết quả hồi quy (.json)",
            data=serialize_models(models),
            file_name="panel_regression_t1.json",
            mime="application/json",
            width="stretch",
        )
    with ec2:
        st.download_button(
            "Tải dữ liệu sạch (.csv)",
            data=df_feat[["Bank", "Year", "NIM"] + exog].dropna().to_csv(index=False).encode("utf-8-sig"),
            file_name="app_ready_data.csv",
            mime="text/csv",
            width="stretch",
        )

    # Section 2: Pipeline & Citations
    section_header("02", "Quá trình thực hiện & Cơ sở lý thuyết", "Pipeline từ dữ liệu kiểm toán đến ước lượng & trích dẫn học thuật")
    render_pipeline_strip([
        ("Bước 1", "Nạp dữ liệu", "Đọc Cleaned_Panel & Data_Audit_Log (mặc định hoặc upload)."),
        ("Bước 2", "BankDataAuditor", "Chặn Loans/Assets/Deposits ≤ 0; kiểm định KS & hằng số."),
        ("Bước 3", "Kỹ nghệ biến", "Tính GAP, Dep/Assets, tương tác trực tiếp (không ffill)."),
        ("Bước 4", "PanelOLS", "Chạy FE Robust, Driscoll-Kraay Bartlett & Two-Way FE."),
        ("Bước 5", "Mô phỏng & Xuất", "Tính ∂NIM/∂GAP, kịch bản bps và xuất JSON/CSV."),
    ])
    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(
        r"\text{NIM}_{i,t} = \beta_1 \text{GAP}_{i,t} + \beta_2 \text{DepToAssets}_{i,t} "
        r"+ \beta_3 (\text{GAP}_{i,t} \times \text{DepToAssets}_{i,t}) "
        r"+ \beta_4 \ln(\text{Assets}_{i,t}) + \beta_5 \text{OpexRatio}_{i,t} + \eta_i + \tau_t + \varepsilon_{i,t}"
    )
    st.markdown("</div>", unsafe_allow_html=True)
    render_citations("T1")

    # Section 3: Limitations & Audit Flags
    section_header("03", "Hạn chế & Cảnh báo kiểm toán", "Đọc trực tiếp từ Data_Audit_Log & kiểm tra tự động")
    render_audit_section("T1", audit_summary, df_audit_sheet)

    # Section 4: Strengths & Next Steps
    section_header("04", "Lợi thế & Hướng nâng cấp", "Khả năng mở rộng mẫu & kiến trúc modular")
    render_strengths_next_steps(
        [
            "Kiến trúc modular tách rõ <code>BankDataAuditor</code>, <code>BankFeatureEngineer</code> và <code>BankEconometricEngine</code>, dễ tái sử dụng cho FastAPI hoặc batch pipeline.",
            "Chạy đồng thời 3 đặc tả sai số chuẩn (White Robust, Driscoll-Kraay Bartlett, Two-Way FE) để đối chiếu tính vững của hệ số tương tác.",
            "Tính toán động 100% khi người dùng upload tệp <code>.xlsx</code> / <code>.csv</code> mới — không phụ thuộc kết quả tĩnh hardcode.",
        ],
        [
            "Thay thế <code>Deposit_to_Assets_Ratio</code> bằng tỷ lệ CASA thực từ thuyết minh BCTC (tiền gửi không kỳ hạn / tổng tiền gửi).",
            "Mở rộng mẫu từ 11 lên 25–30 NHTM (2011–2024) và bổ sung kiểm định Dynamic Panel System GMM (Roodman, 2009) xử lý nội sinh.",
            "Tích hợp thêm kiểm định Wild Cluster Bootstrap cho kịch bản số cụm nhỏ G &lt; 30.",
        ],
    )


def render_topic_t2(
    df_feat: pd.DataFrame,
    audit_summary: Dict[str, object],
    df_audit_sheet: Optional[pd.DataFrame],
) -> None:
    controls = ["Log_Assets", "Opex_Ratio"]
    m_all = BankEconometricEngine.fit_panel(
        df_feat, ["GAP", "Deposit_to_Assets_Ratio", "GAP_x_DepToAssets"] + controls,
        "Overall Model", cov_type="clustered", cluster_entity=True,
    )
    m_ret = BankEconometricEngine.fit_panel(
        df_feat, ["GAP_Retail", "Deposit_to_Assets_Ratio", "GAP_Retail_x_Dep"] + controls,
        "Retail Model (Proxy)", cov_type="clustered", cluster_entity=True,
    )
    m_cor = BankEconometricEngine.fit_panel(
        df_feat, ["GAP_Corporate", "Deposit_to_Assets_Ratio", "GAP_Corporate_x_Dep"] + controls,
        "Corporate Model (Proxy)", cov_type="clustered", cluster_entity=True,
    )
    models = [m for m in (m_all, m_ret, m_cor) if m is not None]

    section_header("01", "Kết quả & Biểu đồ Tương tác", "So sánh Overall vs Retail vs Corporate (từ biến tổng hợp ROI)")
    st.markdown(
        f'<div class="audit-item" style="background:{PALETTE["warning_bg"]};border-color:rgba(180,83,9,0.28);">'
        f'<div class="audit-top"><span class="audit-title">Lưu ý diễn giải: Phân khúc Retail/Corporate là biến tổng hợp (synthetic proxy)</span>'
        f'<span class="audit-tag WARNING">PROXY</span></div>'
        f'<div class="audit-body">Dữ liệu hiện tại không chứa thuyết minh dư nợ/tiền gửi theo phân khúc khách hàng thực tế. '
        f'Tất cả kết quả Retail/Corporate bên dưới tái lập công thức ROI trong Cell 19 của notebook gốc để kiểm thử cơ chế mô hình.</div></div>',
        unsafe_allow_html=True,
    )

    if not models:
        st.error("Không đủ dữ liệu để ước lượng phân khúc.")
        return

    mean_roi = float(df_feat["ROI"].mean())
    ret_share = float(df_feat["Retail_Loan_Share"].mean()) * 100
    r2_ret = m_ret.r2_within if m_ret else 0.0
    r2_cor = m_cor.r2_within if m_cor else 0.0
    render_kpi_row([
        ("ROI trung bình mẫu", f"{mean_roi:.3f}", "Chỉ số định hướng bán lẻ [0, 1]", "warn"),
        ("Tỷ trọng Retail ước tính", f"{ret_share:.1f}%", "0.20 + 0.50 × ROI", "warn"),
        ("R² Within · Retail", f"{r2_ret:.4f}", f"GAP_Retail: {m_ret.coefficients.get('GAP_Retail',0):+.4f}", ""),
        ("R² Within · Corporate", f"{r2_cor:.4f}", f"GAP_Corporate: {m_cor.coefficients.get('GAP_Corporate',0):+.4f}", ""),
    ])

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    st.caption("So sánh mô hình phân khúc (Clustered theo ngân hàng · *** p<0.01, ** p<0.05, * p<0.10)")
    var_list = [
        "GAP", "GAP_Retail", "GAP_Corporate",
        "Deposit_to_Assets_Ratio", "GAP_x_DepToAssets",
        "GAP_Retail_x_Dep", "GAP_Corporate_x_Dep",
        "Log_Assets", "Opex_Ratio",
    ]
    st.dataframe(models_comparison_df(models, var_list), width="stretch", hide_index=True)

    c1, c2 = st.columns([1.0, 1.15], gap="medium")
    with c1:
        bank_roi = (
            df_feat.groupby("Bank", as_index=False)[["ROI", "NIM", "Retail_Loan_Share", "LDR"]]
            .mean()
            .sort_values("ROI", ascending=True)
        )
        fig_roi = go.Figure(go.Bar(
            y=bank_roi["Bank"],
            x=bank_roi["ROI"],
            orientation="h",
            marker=dict(
                color=np.where(bank_roi["ROI"] >= bank_roi["ROI"].median(), PALETTE["accent"], PALETTE["slate"]),
                line=dict(width=0),
            ),
            text=[f"{v:.3f}" for v in bank_roi["ROI"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>ROI TB: %{x:.3f}<extra></extra>",
        ))
        fig_roi.update_xaxes(range=[0, max(0.85, float(bank_roi["ROI"].max()) * 1.18)], title_text="ROI trung bình")
        st.plotly_chart(style_fig(fig_roi, "Xếp hạng định hướng bán lẻ (ROI)", height=345), width="stretch")

    with c2:
        fig_seg = go.Figure()
        yr_df = df_feat.groupby("Year", as_index=False)[["GAP_Retail", "GAP_Corporate"]].mean()
        fig_seg.add_trace(go.Scatter(
            x=yr_df["Year"], y=yr_df["GAP_Retail"], mode="lines+markers",
            name="GAP Retail (proxy)", line=dict(color=PALETTE["accent"], width=2.2),
        ))
        fig_seg.add_trace(go.Scatter(
            x=yr_df["Year"], y=yr_df["GAP_Corporate"], mode="lines+markers",
            name="GAP Corporate (proxy)", line=dict(color=PALETTE["teal"], width=2.2, dash="dash"),
        ))
        fig_seg.add_hline(y=0, line_color="rgba(15,23,42,0.25)", line_width=1)
        fig_seg.update_yaxes(title_text="Trung bình GAP theo năm")
        st.plotly_chart(style_fig(fig_seg, "Diễn biến GAP phân khúc theo năm (proxy)", height=345, legend_top=True), width="stretch")

    section_header("02", "Quá trình thực hiện & Cơ sở lý thuyết", "Phân rã ROI theo Cell 19 & ước lượng Entity FE Clustered")
    render_pipeline_strip([
        ("Bước 1", "Chuẩn hóa Min-Max", "Scale 3 thành phần: Opex_Ratio, LDR, và nghịch đảo Log_Assets."),
        ("Bước 2", "Tổng hợp ROI", "ROI = 0.4·Opex + 0.3·LDR + 0.3·(1 − Size)."),
        ("Bước 3", "Phân rã giả định", "Tách Retail_Share = 0.2 + 0.5·ROI (dư nợ) và 0.3 + 0.4·ROI (huy động)."),
        ("Bước 4", "Tính GAP phân khúc", "Lấy sai phân tăng trưởng Loans − Deposits riêng cho 2 phân khúc."),
        ("Bước 5", "PanelOLS Clustered", "Chạy 3 mô hình Overall, Retail, Corporate (cluster theo Bank)."),
    ])
    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"\text{ROI}_{i,t} = 0.4 \cdot \widetilde{\text{Opex}}_{i,t} + 0.3 \cdot \widetilde{\text{LDR}}_{i,t} + 0.3 \cdot (1 - \widetilde{\ln\text{Assets}}_{i,t})")
    st.markdown("</div>", unsafe_allow_html=True)
    render_citations("T2")

    section_header("03", "Hạn chế & Cảnh báo kiểm toán", "Rủi ro suy diễn vòng tròn từ biến tổng hợp ROI")
    render_audit_section("T2", audit_summary, df_audit_sheet)

    section_header("04", "Lợi thế & Hướng nâng cấp", "Khung mở sẵn sàng tiếp nhận thuyết minh phân khúc thực")
    render_strengths_next_steps(
        [
            "Cơ chế giao diện phân tách rõ ràng Overall vs Retail vs Corporate, giúp dễ dàng thay cột proxy bằng cột thực mà không đổi code mô hình.",
            "Cảnh báo <code>PROXY</code> hiển thị trực tiếp ngay trên kết quả — đảm bảo chuẩn mực trung thực học thuật.",
        ],
        [
            "Thu thập thuyết minh dư nợ & tiền gửi theo đối tượng khách hàng (Cá nhân / SME / Doanh nghiệp lớn) từ BCTC kiểm toán hoặc FiinPro/Vietstock.",
            "Kiểm định sự khác biệt hệ số bằng kiểm định Wald/Chow hoặc mô hình tương tác biến giả phân khúc thay vì hồi quy tách rời.",
        ],
    )


def render_topic_t3(
    df_feat: pd.DataFrame,
    audit_summary: Dict[str, object],
    df_audit_sheet: Optional[pd.DataFrame],
) -> None:
    section_header("01", "Kết quả & Chẩn đoán Rủi ro Nợ xấu (NPL)", "Kiểm toán độ khuyết, hằng số hóa & hồi quy NPL (nếu khả dụng)")
    has_npl = "NPL" in df_feat.columns and df_feat["NPL"].notna().sum() > 0

    if has_npl:
        n_valid = int(df_feat["NPL"].notna().sum())
        n_total = len(df_feat)
        const_banks = [
            b for b, grp in df_feat.groupby("Bank")
            if grp["NPL"].notna().sum() >= 3 and grp["NPL"].dropna().nunique() == 1
        ]
        render_kpi_row([
            ("Quan sát NPL khả dụng", f"{n_valid}/{n_total}", f"{n_valid/n_total*100:.1f}% độ phủ", "pos" if n_valid/n_total > 0.8 else "warn"),
            ("NPL trung bình", f"{df_feat['NPL'].mean()*100:.2f}%", "Tính trực tiếp không ffill", ""),
            ("Số NHTM NPL hằng số", f"{len(const_banks)}", "Dấu hiệu ffill/bfill nếu > 0", "crit" if const_banks else "pos"),
            ("Độ lệch chuẩn trong cụm", f"{df_feat.groupby('Bank')['NPL'].std().mean()*100:.2f}%", "Biến thiên theo thời gian", ""),
        ])
        m_npl = BankEconometricEngine.fit_panel(
            df_feat, ["GAP", "Deposit_to_Assets_Ratio", "NPL", "Log_Assets", "Opex_Ratio"],
            "Model FE Robust + NPL", cov_type="robust",
        )
        if m_npl:
            st.dataframe(models_comparison_df([m_npl], ["const", "GAP", "Deposit_to_Assets_Ratio", "NPL", "Log_Assets", "Opex_Ratio"]), width="stretch", hide_index=True)
        fig_npl = px.line(
            df_feat.dropna(subset=["NPL"]), x="Year", y="NPL", color="Bank", markers=True,
            labels={"NPL": "Tỷ lệ nợ xấu (NPL)"},
        )
        st.plotly_chart(style_fig(fig_npl, "Diễn biến tỷ lệ nợ xấu NPL theo ngân hàng", height=340), width="stretch")
    else:
        render_kpi_row([
            ("Cột NPL trong tệp hiện tại", "Không có", "Chỉ gồm 7 cột cơ sở", "warn"),
            ("Khuyết gốc (Cell 16 NB)", "119 / 143", "83.2% bị thiếu trước ffill", "crit"),
            ("NPL trong FE (Cell 23 NB)", "+0.0024", "p = 0.979 (mất biến thiên)", "crit"),
            ("Trạng thái xử lý", "Đã chặn", "Không nội suy ffill/bfill", "pos"),
        ])
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns([1.05, 1.0], gap="medium")
        with c1:
            core_check = ["NIM", "Loans", "Deposits", "Total_Assets", "Operating_Expense", "GAP"]
            short_check = ["NIM", "Loans", "Deposits", "Assets", "Opex", "GAP"]
            avail = df_feat.groupby("Bank")[core_check].apply(lambda g: g.notna().mean() * 100).round(1)
            fig_hm = go.Figure(data=go.Heatmap(
                z=avail.values,
                x=short_check,
                y=avail.index.tolist(),
                colorscale=[[0.0, "#FEF2F2"], [0.5, "#FFFBEB"], [1.0, "#DBEAFE"]],
                zmin=0, zmax=100,
                text=[[f"{v:.0f}%" for v in row] for row in avail.values],
                texttemplate="%{text}",
                hovertemplate="<b>%{y}</b> · %{x}: %{z:.1f}% đầy đủ<extra></extra>",
                colorbar=dict(title="% đủ", len=0.8),
            ))
            st.plotly_chart(style_fig(fig_hm, "Độ đầy đủ dữ liệu thực tế (% quan sát)", height=350), width="stretch")
        with c2:
            diag_df = pd.DataFrame([
                {"Đặc tả (Notebook gốc)": "Pooled OLS · Cell 16", "N": 114, "Coef NPL": "+0.2135*", "p": "0.095", "Ghi chú": "Nhiễu từ ffill"},
                {"Đặc tả (Notebook gốc)": "Entity FE · Cell 23", "N": 114, "Coef NPL": "+0.0024", "p": "0.979", "Ghi chú": "Mất biến thiên"},
                {"Đặc tả (Notebook gốc)": "Cleaned_Panel · Cell 25", "N": 132, "Coef NPL": "Đã loại", "p": "—", "Ghi chú": "Không ffill"},
            ])
            st.caption("Đối chiếu kết quả NPL giữa các bước trong Untitled8.ipynb")
            st.dataframe(diag_df, width="stretch", hide_index=True)
            st.markdown(
                '<div class="apple-card" style="margin-top:0.75rem;">'
                '<div style="font-size:13px;font-weight:600;margin-bottom:0.25rem;">Cách kích hoạt hồi quy NPL trực tiếp</div>'
                '<div style="font-size:12.5px;color:#52525B;line-height:1.5;">'
                'Tải lên tệp <code>.xlsx</code> hoặc <code>.csv</code> mới có cột <code>NPL</code> (tỷ lệ thập phân, ví dụ 0.018 cho 1.8%) '
                'ở thanh bên trái. Ứng dụng sẽ tự động kiểm tra hiện tượng hằng số theo ngân hàng và chạy mô hình FE kèm NPL ngay lập tức.</div></div>',
                unsafe_allow_html=True,
            )

    section_header("02", "Quá trình thực hiện & Cơ sở lý thuyết", "Vì sao cấm ffill/bfill cho NPL trong mô hình Fixed Effects?")
    render_pipeline_strip([
        ("Bước 1", "Kiểm tra cột NPL", "Tự động phát hiện cột NPL và đo tỷ lệ NaN."),
        ("Bước 2", "Quét hằng số cụm", "Đánh dấu mọi ngân hàng có nunique(NPL) == 1."),
        ("Bước 3", "Loại ffill/bfill", "Bảo vệ biến thiên nội bộ (within-variation) khỏi làm nhiễu FE."),
        ("Bước 4", "Đối chiếu lịch sử", "So sánh Cell 16 (Pooled OLS) vs Cell 23 (FE) trong notebook."),
        ("Bước 5", "Khuyến nghị mẫu", "Gắn cờ cỡ cụm nhỏ theo Cameron & Miller (2015)."),
    ])
    render_citations("T3")

    section_header("03", "Hạn chế & Cảnh báo kiểm toán", "Tất cả phát hiện kiểm toán liên quan rủi ro tín dụng & cụm nhỏ")
    render_audit_section("T3", audit_summary, df_audit_sheet)

    section_header("04", "Lợi thế & Hướng nâng cấp", "Thiết kế kiểm toán phòng ngừa trước khi ước lượng")
    render_strengths_next_steps(
        [
            "Ngăn chặn tự động lỗi kinh tế lượng kinh điển: nội suy <code>ffill/bfill</code> trên chuỗi khuyết 83% rồi đưa vào hồi quy FE.",
            "Tự động bật mô hình hồi quy NPL kèm kiểm tra biến thiên nội bộ khi người dùng tải lên bộ dữ liệu mới.",
        ],
        [
            "Thu thập tỷ lệ NPL thực tế (nợ nhóm 3–5 / tổng dư nợ) và chi phí dự phòng rủi ro tín dụng (LLP/Loans) để kiểm định phần bù rủi ro Angbazo (1997).",
            "Bổ sung biến bao phủ nợ xấu (LLR/NPL) để phân tách tác động đệm dự phòng và rủi ro vỡ nợ.",
        ],
    )


def render_topic_t4(
    df_feat: pd.DataFrame,
    audit_summary: Dict[str, object],
    df_audit_sheet: Optional[pd.DataFrame],
) -> None:
    exog = ["GAP", "Deposit_to_Assets_Ratio", "GAP_x_DepToAssets", "Log_Assets", "Opex_Ratio"]
    hausman = BankEconometricEngine.fit_hausman(df_feat, exog)
    vif_df = BankEconometricEngine.compute_vif(df_feat, exog)
    m_fe = BankEconometricEngine.fit_panel(df_feat, exog, "Entity FE Robust", cov_type="robust")

    section_header("01", "Kết quả Quy mô & Chi phí", "Hiệu quả vận hành, đa cộng tuyến (VIF) & kiểm định Hausman")
    render_kpi_row([
        ("Opex / Assets trung bình", f"{df_feat['Opex_Ratio'].mean()*100:.2f}%", f"Biên {df_feat['Opex_Ratio'].min()*100:.2f}%–{df_feat['Opex_Ratio'].max()*100:.2f}%", ""),
        ("NIM trung bình mẫu", f"{df_feat['NIM'].mean()*100:.2f}%", f"SD = {df_feat['NIM'].std()*100:.2f}%", ""),
        ("LDR trung bình", f"{df_feat['LDR'].mean()*100:.1f}%", "Loans / Deposits", ""),
        (
            "Hausman FE vs RE",
            f"p = {hausman['p_value']:.3f}" if (hausman and not math.isnan(hausman["p_value"])) else "χ² < 0",
            (
                f"χ² = {hausman['chi2']:.2f} (df={hausman['df']})"
                if (hausman and not math.isnan(hausman["p_value"]))
                else "Hiệu Cov mẫu nhỏ âm · ưu tiên FE"
            ),
            "pos" if (hausman and not math.isnan(hausman["p_value"]) and hausman["p_value"] < 0.05) else "warn",
        ),
    ])

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        bank_eff = df_feat.groupby("Bank", as_index=False)[["Opex_Ratio", "NIM", "Log_Assets", "LDR"]].mean()
        fig_eff = px.scatter(
            bank_eff, x="Opex_Ratio", y="NIM", size=np.exp(bank_eff["Log_Assets"] - bank_eff["Log_Assets"].min()) + 8,
            color="LDR", text="Bank", color_continuous_scale="Tealgrn",
            labels={"Opex_Ratio": "Opex / Total Assets", "NIM": "NIM trung bình", "LDR": "LDR"},
        )
        fig_eff.update_traces(textposition="top center", textfont=dict(size=11))
        y_lo, y_hi = float(bank_eff["NIM"].min()), float(bank_eff["NIM"].max())
        y_pad = max(0.0018, (y_hi - y_lo) * 0.28)
        fig_eff.update_yaxes(range=[y_lo - y_pad * 0.7, y_hi + y_pad])
        fig_eff.update_coloraxes(colorbar_title="LDR", colorbar_len=0.75)
        st.plotly_chart(style_fig(fig_eff, "Hiệu quả quy mô: Opex/Assets vs NIM", height=370), width="stretch")

    with c2:
        corr_cols = ["NIM", "GAP", "Deposit_to_Assets_Ratio", "Log_Assets", "Opex_Ratio", "LDR"]
        corr_labels = ["NIM", "GAP", "Dep/TA", "Log TA", "Opex", "LDR"]
        corr = df_feat[corr_cols].dropna().corr()
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr_labels,
            y=corr_labels,
            zmin=-1, zmax=1,
            colorscale=[[0.0, "#B91C1C"], [0.5, "#F8FAFC"], [1.0, "#0066CC"]],
            text=[[f"{v:+.2f}" for v in row] for row in corr.values],
            texttemplate="%{text}",
            hovertemplate="%{y} vs %{x}: %{z:+.3f}<extra></extra>",
            colorbar=dict(title="r", len=0.8),
        ))
        st.plotly_chart(style_fig(fig_corr, "Ma trận tương quan Pearson", height=370), width="stretch")

    c_vif, c_trend = st.columns([0.9, 1.3], gap="medium")
    with c_vif:
        st.caption("Kiểm định đa cộng tuyến (VIF) — lưu ý biến tương tác GAP × Dep/Assets chưa center tự nhiên có VIF cao")
        st.dataframe(vif_df, width="stretch", hide_index=True)
        if m_fe:
            opex_c = m_fe.coefficients.get("Opex_Ratio", 0.0)
            size_c = m_fe.coefficients.get("Log_Assets", 0.0)
            st.markdown(
                f'<div class="apple-card" style="margin-top:0.6rem;font-size:12.5px;color:#52525B;line-height:1.5;">'
                f'<strong>Đọc nhanh hệ số FE:</strong> Opex_Ratio = <code>{opex_c:+.4f}</code> '
                f'(phản ánh cơ chế chuyển chi phí vận hành vào NIM theo Maudos & Fernández de Guevara, 2004); '
                f'Log_Assets = <code>{size_c:+.4f}</code>.</div>',
                unsafe_allow_html=True,
            )
    with c_trend:
        yr_bank = df_feat.groupby("Year", as_index=False)[["NIM", "Opex_Ratio"]].mean()
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Scatter(x=yr_bank["Year"], y=yr_bank["NIM"] * 100, mode="lines+markers", name="NIM TB (%)", line=dict(color=PALETTE["accent"], width=2.3)))
        fig_tr.add_trace(go.Scatter(x=yr_bank["Year"], y=yr_bank["Opex_Ratio"] * 100, mode="lines+markers", name="Opex/Assets TB (%)", line=dict(color=PALETTE["slate"], width=2.1, dash="dot")))
        fig_tr.update_yaxes(title_text="Tỷ lệ (%)")
        st.plotly_chart(style_fig(fig_tr, "Xu hướng trung bình ngành: NIM vs Opex/Assets (%)", height=315), width="stretch")

    section_header("02", "Quá trình thực hiện & Cơ sở lý thuyết", "Kiểm định Hausman (FE vs RE), VIF & vai trò Opex/Quy mô")
    render_pipeline_strip([
        ("Bước 1", "Chuẩn hóa chỉ số", "Log_Assets = ln(Assets), Opex_Ratio = Opex / Assets, LDR = Loans / Deposits."),
        ("Bước 2", "Đo đa cộng tuyến", "Tính VIF qua statsmodels variance_inflation_factor."),
        ("Bước 3", "Ma trận tương quan", "Rà soát tương quan tuyến tính giữa nhóm biến kiểm soát."),
        ("Bước 4", "Hausman Test", "Đối chiếu vector hệ số giữa Entity FE và Random Effects."),
        ("Bước 5", "Trực quan hiệu quả", "So sánh NIM–Opex–Quy mô theo từng NHTM."),
    ])
    render_citations("T4")

    section_header("03", "Hạn chế & Cảnh báo kiểm toán", "Thiếu biến vĩ mô & vấn đề quy mô mẫu")
    render_audit_section("T4", audit_summary, df_audit_sheet)

    section_header("04", "Lợi thế & Hướng nâng cấp", "Chuyển từ FE tĩnh sang System GMM & hiệu quả biên")
    render_strengths_next_steps(
        [
            "Tích hợp trực tiếp kiểm định Hausman, VIF và biểu đồ tương quan động theo bộ lọc năm/ngân hàng.",
            "Cung cấp góc nhìn so sánh chéo quy mô–chi phí–NIM rõ ràng cho thảo luận quản trị ngân hàng.",
        ],
        [
            f"Áp dụng Dynamic Panel System GMM ({NEXT_GEN_REF['authors']}, DOI: {NEXT_GEN_REF['doi']}) khi đủ T và N để kiểm soát tính ì của NIM.",
            "Bổ sung CIR (Cost-to-Income Ratio), Vốn chủ sở hữu/Tổng tài sản và chỉ báo vĩ mô (GDP, CPI, lãi suất tái cấp vốn NHNN).",
        ],
    )


# ==============================================================================
# MAIN APP
# ==============================================================================
def main() -> None:
    inject_custom_css()

    # Sidebar Controls
    with st.sidebar:
        st.markdown(
            f'<div style="font-size:12px;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;'
            f'color:{PALETTE["accent"]};margin-bottom:0.25rem;">NHTM Research Lab</div>'
            f'<div style="font-size:18px;font-weight:700;letter-spacing:-0.02em;color:{PALETTE["ink"]};'
            f'margin-bottom:0.9rem;">Nguồn dữ liệu & Bộ lọc</div>',
            unsafe_allow_html=True,
        )

        uploaded = st.file_uploader(
            "Tải tệp dữ liệu mới (.xlsx / .csv)",
            type=["xlsx", "xls", "csv"],
            help="Hỗ trợ tệp Excel có sheet Cleaned_Panel và Data_Audit_Log, hoặc tệp CSV có 7 cột cơ sở.",
        )

        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            file_name = uploaded.name
        else:
            file_bytes = None
            file_name = DEFAULT_EXCEL_PATH.name

        try:
            df_clean, df_audit_sheet, auto_audit_df, audit_summary, sheets, loaded_sheet = load_and_audit_cached(
                file_bytes, file_name, None
            )
        except Exception as exc:
            st.error(f"Lỗi đọc/kiểm toán dữ liệu: {exc}")
            st.stop()

        if len(sheets) > 1 and uploaded is not None:
            picked = st.selectbox("Chọn sheet dữ liệu", sheets, index=sheets.index(loaded_sheet))
            if picked != loaded_sheet:
                df_clean, df_audit_sheet, auto_audit_df, audit_summary, sheets, loaded_sheet = load_and_audit_cached(
                    file_bytes, file_name, picked
                )

        st.divider()
        all_banks = sorted(df_clean["Bank"].unique().tolist())
        sel_banks = st.multiselect("Chọn ngân hàng", all_banks, default=all_banks)
        yr_min, yr_max = int(df_clean["Year"].min()), int(df_clean["Year"].max())
        sel_years = st.slider("Khoảng năm phân tích", yr_min, yr_max, (yr_min, yr_max))
        winsorize = st.toggle("Winsorize ngoại lai (1% – 99%)", value=False, help="Tắt mặc định để khớp tuyệt đối app_and_update_pipeline.py.")

        st.divider()
        st.markdown(
            f'<div style="font-size:12px;font-weight:600;color:{PALETTE["ink_muted"]};margin-bottom:0.35rem;">'
            f'Trạng thái kiểm toán nhanh</div>',
            unsafe_allow_html=True,
        )
        n_crit = sum(1 for f in audit_summary["findings"] if f["Severity"] == "CRITICAL")
        n_warn = sum(1 for f in audit_summary["findings"] if f["Severity"] == "WARNING")
        st.markdown(
            f'<div style="font-size:12.5px;line-height:1.65;color:{PALETTE["ink_secondary"]};font-variant-numeric:tabular-nums;">'
            f'• Nguồn: <strong>{file_name}</strong><br>'
            f'• Sheet: <code>{loaded_sheet}</code><br>'
            f'• Audit Log gốc: {"Có" if audit_summary["has_audit_sheet"] else "Không (dùng live audit)"}<br>'
            f'• Cờ nghiêm trọng: <strong>{n_crit}</strong> · Cảnh báo: <strong>{n_warn}</strong></div>',
            unsafe_allow_html=True,
        )

        st.download_button(
            "Xuất báo cáo kiểm toán (.csv)",
            data=auto_audit_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="audit_report.csv",
            mime="text/csv",
            width="stretch",
        )

    # Filter data
    df_filt = df_clean[
        df_clean["Bank"].isin(sel_banks)
        & (df_clean["Year"] >= sel_years[0])
        & (df_clean["Year"] <= sel_years[1])
    ].copy()
    if len(df_filt) < 10:
        st.warning("Mẫu sau lọc quá nhỏ (< 10 dòng). Vui lòng chọn thêm ngân hàng hoặc mở rộng khoảng năm.")
        st.stop()

    df_feat = BankFeatureEngineer.build_features(df_filt, winsorize=winsorize)

    # Hero Header
    data_badge = (
        '<span class="meta-pill crit">Cảnh báo: Phát hiện dữ liệu giả lập (Cell 25)</span>'
        if audit_summary["synthetic_flag"]
        else '<span class="meta-pill ok">Dữ liệu thực tế / đã nạp</span>'
    )
    audit_badge = (
        '<span class="meta-pill ok">Có sheet Data_Audit_Log</span>'
        if audit_summary["has_audit_sheet"]
        else '<span class="meta-pill warn">Chưa có Data_Audit_Log (Live Audit bật)</span>'
    )
    st.markdown(
        f"""
        <div class="hero-wrap">
            <div class="hero-eyebrow">Empirical Banking &amp; Panel Econometrics</div>
            <h1 class="hero-title">NHTM NIM Research Explorer</h1>
            <p class="hero-sub">
                Khám phá tác động của mất cân đối tăng trưởng tín dụng – huy động (GAP), cấu trúc nguồn vốn,
                phân khúc khách hàng, rủi ro nợ xấu và hiệu quả chi phí lên biên lãi ròng (NIM) bằng dữ liệu bảng
                với kiểm toán minh bạch trực tiếp.
            </p>
            <div class="badge-row">
                <span class="meta-pill">{len(sel_banks)} NHTM · {sel_years[0]}–{sel_years[1]}</span>
                <span class="meta-pill">{len(df_filt)} quan sát sạch</span>
                {audit_badge}
                {data_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Topic Selector (Segmented Control with clean fallback)
    if hasattr(st, "segmented_control"):
        topic = st.segmented_control(
            "Chủ đề nghiên cứu",
            options=TOPIC_OPTIONS,
            default=TOPIC_OPTIONS[0],
            label_visibility="collapsed",
        )
        if topic is None:
            topic = TOPIC_OPTIONS[0]
    else:
        topic = st.radio(
            "Chủ đề nghiên cứu",
            options=TOPIC_OPTIONS,
            horizontal=True,
            label_visibility="collapsed",
        )

    if topic == TOPIC_OPTIONS[0]:
        render_topic_t1(df_feat, audit_summary, df_audit_sheet)
    elif topic == TOPIC_OPTIONS[1]:
        render_topic_t2(df_feat, audit_summary, df_audit_sheet)
    elif topic == TOPIC_OPTIONS[2]:
        render_topic_t3(df_feat, audit_summary, df_audit_sheet)
    else:
        render_topic_t4(df_feat, audit_summary, df_audit_sheet)

    # Footer
    st.markdown(
        f'<div style="margin-top:2.25rem;padding-top:1rem;border-top:1px solid {PALETTE["border"]};'
        f'font-size:12px;color:{PALETTE["ink_muted"]};display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">'
        f'<span>NHTM NIM Research Explorer · PanelOLS (linearmodels) · Plotly</span>'
        f'<span>Cảnh báo phương pháp: luôn kiểm tra tab Kiểm toán trước khi trích dẫn kết quả định lượng.</span></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
