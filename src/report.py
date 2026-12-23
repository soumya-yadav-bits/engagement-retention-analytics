"""Build the downloadable Excel report: one sheet per analysis."""
from __future__ import annotations

import io
import re

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import metrics as M
from .insights import findings

HEADER = PatternFill("solid", fgColor="257DE0")


def _strip_md(s: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", s)


def build_excel(users: pd.DataFrame, activity: pd.DataFrame, quality: pd.DataFrame) -> bytes:
    k = M.kpis(users, activity)
    summary = pd.DataFrame([
        ("Installs", k["installs"]), ("Sign-up rate", k["signup_rate"]),
        ("Activation rate (3+ check-in days in week 1)", k["activation_rate"]),
        ("Week-1 retention", k["w1_retention"]), ("Week-4 retention", k["w4_retention"]),
        ("Paid conversion by day 35", k["paid_conversion"]),
        ("DAU / MAU (last 30 days)", k["dau_mau"]), ("MAU (last 30 days)", k["mau"]),
    ], columns=["metric", "value"])
    notes = pd.DataFrame({"finding": [_strip_md(x) for x in findings(users, activity)]})

    ret, sizes = M.cohort_retention(users, activity)
    ret = sizes.join(ret.rename(columns=lambda c: f"week_{c}"))
    ret.index = ret.index.strftime("%Y-%m-%d")
    ba = M.before_after(users)
    ba_tbl = pd.DataFrame([{k: v for k, v in ba.items() if k != "channel_mix"}])

    sheets = {
        "Summary": summary,
        "Findings": notes,
        "Funnel": M.funnel(users),
        "Funnel by channel": M.funnel_by(users, "acquisition_channel").reset_index(),
        "Funnel by platform": M.funnel_by(users, "platform").reset_index(),
        "Cohort retention": ret.reset_index(),
        "Retention drivers": M.driver_lifts(users),
        "Driver regression": M.driver_regression(users),
        "Onboarding test": ba_tbl,
        "Incident check": M.flag_drops(M.weekly_step_rates(users)),
        "Growth accounting": M.growth_accounting(users, activity),
        "Data quality": quality,
    }
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df = df.copy()
            for c in df.columns:
                if isinstance(df[c].dtype, pd.DatetimeTZDtype):
                    df[c] = df[c].dt.tz_localize(None)
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = HEADER
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            for i, col in enumerate(df.columns, start=1):
                width = min(60, max(10, len(str(col)) + 2,
                                    *(len(str(v)) + 2 for v in df[col].head(50))))
                ws.column_dimensions[get_column_letter(i)].width = width
                pct = any(w in str(col) for w in ("rate", "pct", "retention", "conversion", "share", "week_"))
                if pct and pd.api.types.is_float_dtype(df[col]):
                    for row in ws.iter_rows(min_row=2, min_col=i, max_col=i):
                        row[0].number_format = "0.0%"
            ws.freeze_panes = "A2"
        s = xw.sheets["Summary"]
        for r in range(3, 9):
            s.cell(r, 2).number_format = "0.0%"
    return buf.getvalue()
