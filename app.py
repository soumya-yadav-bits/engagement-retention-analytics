"""
StreakNest: User Engagement & Retention Analytics
Run with:  streamlit run app.py
"""
from __future__ import annotations

import subprocess
import sys

import pandas as pd
import streamlit as st

from src import charts as CH
from src import config as C
from src import metrics as M
from src.insights import findings
from src.pipeline import run_pipeline
from src.report import build_excel

st.set_page_config(page_title="Engagement & Retention Analytics", page_icon="📈", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Cleaning ~676,000 raw events…")
def load():
    if not (C.RAW_DIR / "events.csv").exists():
        subprocess.run([sys.executable, str(C.ROOT / "scripts" / "generate_data.py")], check=True)
    r = run_pipeline(save=False)
    return r["users"], r["activity"], r["log"], r["raw_counts"], len(r["events"])


users_all, activity_all, quality, raw_counts, n_events = load()

# ------------------------------------------------------------------ filters
st.sidebar.header("Filters")
dmin, dmax = users_all["install_date"].min().date(), users_all["install_date"].max().date()
dates = st.sidebar.date_input("Install date", (dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(dates, tuple) and len(dates) == 2:
    d0, d1 = pd.Timestamp(dates[0]), pd.Timestamp(dates[1])
else:
    d0, d1 = pd.Timestamp(dmin), pd.Timestamp(dmax)


def multi(label, col, options):
    return st.sidebar.multiselect(label, options, default=options, format_func=CH.nice)


plats = multi("Platform", "platform", C.PLATFORMS)
chans = multi("Acquisition channel", "acquisition_channel", C.CHANNELS)
tiers = multi("City tier", "city_tier", C.TIERS)
st.sidebar.caption("Every tab uses these filters. Funnel and week-4 numbers only count users "
                   f"with at least {C.MATURE_DAYS} days of data, so recent installs aren't under-counted.")



@st.cache_data(show_spinner=False)
def filtered(d0, d1, plats, chans, tiers):
    u = users_all[users_all["install_date"].between(d0, d1)
                  & users_all["platform"].isin(plats)
                  & users_all["acquisition_channel"].isin(chans)
                  & users_all["city_tier"].isin(tiers)]
    return u, activity_all[activity_all["user_id"].isin(u["user_id"])]


@st.cache_data(show_spinner="Building the Excel report…")
def excel_report(*key):
    u, a = filtered(*key)
    return build_excel(u, a, quality)


FILTER_KEY = (d0, d1, tuple(plats), tuple(chans), tuple(tiers))
users, activity = filtered(*FILTER_KEY)

st.title("User Engagement & Retention Analytics")
st.caption(f"StreakNest, a fictional habit-tracking app · {len(users):,} users · "
           f"installs {d0:%d %b %Y} to {d1:%d %b %Y} · data to {C.DATA_END:%d %b %Y} · synthetic data")

if len(users) < 200 or users["mature"].sum() < 100:
    st.warning("Too few users in this selection. Widen the filters.")
    st.stop()

tabs = st.tabs(["Overview", "Funnel", "Cohorts", "Retention drivers", "Growth", "Data & export"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    k = M.kpis(users, activity)
    c = st.columns(6)
    c[0].metric("Installs", f"{k['installs']:,}")
    c[1].metric("Sign-up rate", f"{k['signup_rate']:.1%}")
    c[2].metric("Activation rate", f"{k['activation_rate']:.1%}", help="Check-ins on 3+ different days in week 1")
    c[3].metric("Week-1 retention", f"{k['w1_retention']:.1%}", help="Opened the app on days 7-13")
    c[4].metric("Week-4 retention", f"{k['w4_retention']:.1%}", help="Opened the app on days 28-34")
    c[5].metric("DAU / MAU", f"{k['dau_mau']:.0%}", help="Average daily users ÷ monthly users, last 30 days")

    st.subheader("Key findings")
    for line in findings(users, activity):
        st.markdown(f"- {line}")

    wk = users.groupby("install_week")
    left, right = st.columns(2)
    left.plotly_chart(CH.weekly_bars(wk.size(), "Installs per week", "Installs"), width="stretch")
    act = users[users["mature_w1"]].groupby("install_week")["activated"].mean()
    right.plotly_chart(CH.weekly_line(act, "Activation rate by install week"), width="stretch")

# ------------------------------------------------------------------ funnel
with tabs[1]:
    f = M.funnel(users)
    st.subheader("Lifecycle funnel")
    st.caption(f"{len(users[users['mature']]):,} users with {C.MATURE_DAYS}+ days of data. "
               "Each stage counts only users who passed every stage before it.")
    st.plotly_chart(CH.funnel_chart(f), width="stretch")
    show = f.assign(pct_of_installs=f["pct_of_installs"].map("{:.1%}".format),
                    step_conversion=f["step_conversion"].map("{:.1%}".format))
    st.dataframe(show, hide_index=True, width="stretch")

    seg = st.radio("Compare the funnel by", ["acquisition_channel", "platform", "city_tier", "onboarding_version"],
                   horizontal=True, format_func=lambda s: s.replace("_", " ").capitalize())
    fb = M.funnel_by(users, seg)
    fb.index = [s.split(" (")[0] for s in fb.index]
    st.plotly_chart(CH.segment_lines(fb, "Share of installs reaching each stage"), width="stretch")

    st.subheader("Incident check: weekly activation by platform")
    st.caption("A week is flagged when its rate falls more than 20% below the median of the "
               "previous 4 weeks for that platform.")
    rates = M.flag_drops(M.weekly_step_rates(users))
    st.plotly_chart(CH.incident_chart(rates, "activation_rate", "Activation rate of onboarded users, by install week"),
                    width="stretch")
    flagged = rates[rates["flagged"]]
    if len(flagged):
        st.error("⚠ Flagged weeks: " + "; ".join(
            f"{CH.nice(r.platform)}, week of {r.install_week:%d %b}: {r.activation_rate:.0%} "
            f"(normal {r.baseline:.0%})" for r in flagged.itertuples()))

    st.subheader("Time to convert")
    st.dataframe(M.time_to_convert(users).round(2), hide_index=True)

# ------------------------------------------------------------------ cohorts
with tabs[2]:
    st.subheader("Weekly cohort retention")
    st.caption("Share of each install-week cohort that opened the app in week N after installing "
               "(W0 = days 0-6). Blank cells: the cohort hasn't had that week yet.")
    ret, sizes = M.cohort_retention(users, activity)
    st.plotly_chart(CH.cohort_heatmap(ret, sizes), width="stretch")
    seg = st.radio("Retention curve by", ["acquisition_channel", "platform", "city_tier", "onboarding_version"],
                   horizontal=True, key="curve", format_func=lambda s: s.replace("_", " ").capitalize())
    st.plotly_chart(CH.retention_curves(M.retention_curve(users, activity, seg), "Week-N retention (weeks since install)"),
                    width="stretch")

# ------------------------------------------------------------------ drivers
with tabs[3]:
    st.subheader("Which early behaviours go with week-4 retention?")
    st.caption("Mature users who finished onboarding. These are correlations, not proof of cause.")
    d = M.driver_lifts(users)
    st.plotly_chart(CH.driver_dumbbell(d), width="stretch")
    st.dataframe(d.drop(columns="column").round(3), hide_index=True, width="stretch")

    st.subheader("Same question, controlling for channel, platform, tier and onboarding version")
    st.caption("Logistic regression. An odds ratio above 1 means higher odds of retaining; "
               "if the bar crosses 1, the effect could be zero.")
    try:
        o = M.driver_regression(users)
        st.plotly_chart(CH.odds_forest(o), width="stretch")
    except Exception as exc:  # e.g. a filter leaves one category only
        st.info(f"Regression needs more variety in the selection ({exc.__class__.__name__}).")

    st.subheader("Onboarding redesign (app 3.3.0, 1 Sep 2026): before vs after")
    b = M.before_after(users)
    c = st.columns(4)
    c[0].metric("Completion before (4 wks)", f"{b['rate_before']:.1%}", help=f"{b['n_before']:,} sign-ups")
    c[1].metric("Completion after (4 wks)", f"{b['rate_after']:.1%}", f"{b['diff_pts']:+.1f} pts",
                help=f"{b['n_after']:,} sign-ups")
    c[2].metric("95% CI of change", f"{b['ci_low_pts']:+.1f} to {b['ci_high_pts']:+.1f} pts")
    c[3].metric("p-value", f"{b['p_value']:.1g}")
    st.caption("Check that the user mix didn't change across the launch (a mix shift could fake an effect):")
    st.dataframe(b["channel_mix"].map("{:.1%}".format), width="content")

# ------------------------------------------------------------------ growth
with tabs[4]:
    st.subheader("Growth accounting: where each week's active users come from")
    g = M.growth_accounting(users, activity)
    st.plotly_chart(CH.growth_chart(g), width="stretch")
    st.caption("Quick ratio = (new + resurrected) ÷ churned. Above 1 means the weekly active base is growing.")
    st.plotly_chart(CH.weekly_line(g.set_index("week")["quick_ratio"], "Quick ratio", pct=False),
                    width="stretch")
    sticky = M.stickiness(users, activity).set_index("date")["dau_mau"]
    st.plotly_chart(CH.weekly_line(sticky, "Stickiness: DAU / MAU (trailing 30 days)", markers=False), width="stretch")

# ------------------------------------------------------------------ data
with tabs[5]:
    st.subheader("Data quality report")
    st.caption(f"Raw export: {raw_counts['events']:,} event rows and {raw_counts['users']:,} user rows. "
               f"After cleaning: {n_events:,} events from {len(users_all):,} users.")
    st.dataframe(quality, hide_index=True, width="stretch", height=36 * (len(quality) + 1) + 3)
    st.subheader("Export")
    st.download_button("Download Excel report (12 sheets)", excel_report(*FILTER_KEY),
                       "engagement_retention_report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    out = users.copy()
    for col in out.select_dtypes("datetimetz"):
        out[col] = out[col].dt.tz_localize(None)
    st.download_button("Download user table (CSV)", out.to_csv(index=False), "user_table.csv", "text/csv")
    st.dataframe(users.head(200), width="stretch")
