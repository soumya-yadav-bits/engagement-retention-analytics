"""
The analysis: KPIs, funnel, cohort retention, drivers of retention,
the onboarding before/after test, the Android incident detector and
weekly growth accounting.

Every function takes the user table (one row per user) and/or the daily
activity table, so the dashboard filters simply pass in a smaller table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def _rate(x: pd.Series) -> float:
    return float(x.mean()) if len(x) else float("nan")


# ------------------------------------------------------------------ KPIs
def kpis(users: pd.DataFrame, activity: pd.DataFrame) -> dict:
    m = users[users["mature"]]
    w1 = users[users["mature_w1"]]
    last30 = activity[activity["event_date"] > C.DATA_END.tz_localize(None).normalize() - pd.Timedelta(days=30)]
    last30 = last30[last30["user_id"].isin(users["user_id"])]
    dau = last30.groupby("event_date")["user_id"].nunique().mean() if len(last30) else 0
    mau = last30["user_id"].nunique()
    return {
        "installs": len(users),
        "signup_rate": _rate(users["signed_up"]),
        "activation_rate": _rate(w1["activated"]),
        "w1_retention": _rate(w1["retained_w1"]),
        "w4_retention": _rate(m["retained_w4"]),
        "paid_conversion": _rate(m["subscribed_by_d35"]),
        "dau_mau": float(dau / mau) if mau else float("nan"),
        "mau": int(mau),
    }


# ------------------------------------------------------------------ funnel
def funnel(users: pd.DataFrame, mature_only: bool = True) -> pd.DataFrame:
    """Strict funnel: a user counts at a stage only if they passed every earlier stage."""
    u = users[users["mature"]] if mature_only else users
    reached = pd.Series(True, index=u.index)
    rows = []
    for label, col in C.FUNNEL_STAGES:
        reached = reached & u[col].astype(bool)
        rows.append((label, int(reached.sum())))
    f = pd.DataFrame(rows, columns=["stage", "users"])
    top = f["users"].iloc[0] or 1
    f["pct_of_installs"] = f["users"] / top
    f["step_conversion"] = f["users"] / f["users"].shift(1)
    f.loc[0, "step_conversion"] = 1.0
    f["lost_at_step"] = (f["users"].shift(1) - f["users"]).fillna(0).astype(int)
    return f


def funnel_by(users: pd.DataFrame, segment: str) -> pd.DataFrame:
    """% of installs reaching each stage, one column per segment value."""
    out = {}
    for val, g in users.groupby(segment):
        f = funnel(g)
        out[val] = f.set_index("stage")["pct_of_installs"]
    return pd.DataFrame(out)


def biggest_drop(f: pd.DataFrame) -> pd.Series:
    return f.iloc[1:].sort_values("lost_at_step", ascending=False).iloc[0]


def time_to_convert(users: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("Install -> sign-up (minutes)", users["minutes_to_signup"]),
        ("Install -> first check-in (hours)", users["hours_to_first_checkin"]),
    ]
    return pd.DataFrame([
        dict(step=n, median=s.median(), p75=s.quantile(0.75), p90=s.quantile(0.90))
        for n, s in rows])


# ------------------------------------------------------------------ cohorts
def cohort_retention(users: pd.DataFrame, activity: pd.DataFrame, max_week: int = 12,
                     by: str = "install_week") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of each install cohort that opened the app in week N after install
    (week 0 = days 0-6). A cell is left blank until every user in the cohort has
    had a full week N, so recent cohorts are never under-counted."""
    a = activity[activity["user_id"].isin(users["user_id"])]
    weeks = (a["days_since_install"] // 7).rename("week_n")
    active = a.assign(week_n=weeks)[["user_id", "week_n"]].drop_duplicates()
    active = active[active["week_n"] <= max_week].merge(users[["user_id", by]], on="user_id")
    sizes = users.groupby(by).size().rename("cohort_size")
    counts = active.groupby([by, "week_n"])["user_id"].nunique().unstack(fill_value=0)
    counts = counts.reindex(columns=range(max_week + 1), fill_value=0).reindex(sizes.index, fill_value=0)
    ret = counts.div(sizes, axis=0)
    min_obs = users.groupby(by)["days_observed"].min()
    for n in ret.columns:
        ret.loc[min_obs < 7 * (n + 1), n] = np.nan
    return ret, sizes.to_frame()


def retention_curve(users: pd.DataFrame, activity: pd.DataFrame, segment: str | None = None,
                    max_week: int = 12) -> pd.DataFrame:
    """Week-N retention per segment, counting only users who have had a full week N."""
    a = activity[activity["user_id"].isin(users["user_id"])]
    act = a.assign(week_n=a["days_since_install"] // 7)[["user_id", "week_n"]].drop_duplicates()
    groups = users.groupby(segment) if segment else [("All users", users)]
    rows = []
    for val, g in groups:
        g_act = act[act["user_id"].isin(g["user_id"])]
        per_week = g_act.groupby("week_n")["user_id"].apply(set)
        for n in range(max_week + 1):
            elig = g[g["days_observed"] >= 7 * (n + 1)]["user_id"]
            if len(elig) < 50:
                continue
            active_ids = per_week.get(n, set())
            rows.append(dict(segment=val, week=n, eligible=len(elig),
                             retention=len(set(elig) & active_ids) / len(elig)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ drivers
DRIVERS = {
    "reminder_set": "Set a reminder in onboarding",
    "first_checkin_day0": "Checked in on day 0",
    "invited_week1": "Invited a friend in week 1",
    "theme_changed": "Changed the colour theme",
}


def driver_lifts(users: pd.DataFrame, outcome: str = "retained_w4") -> pd.DataFrame:
    """Week-4 retention of users who did vs didn't do each early behaviour
    (among mature users who finished onboarding, so everyone had the chance)."""
    u = users[users["mature"] & users["onboarded"]]
    rows = []
    for col, label in DRIVERS.items():
        yes, no = u[u[col]][outcome], u[~u[col]][outcome]
        z, p = two_prop_z(yes.sum(), len(yes), no.sum(), len(no))
        rows.append(dict(behaviour=label, column=col, share_of_users=_rate(u[col]),
                         retention_if_yes=_rate(yes), retention_if_no=_rate(no),
                         difference_pts=(_rate(yes) - _rate(no)) * 100,
                         lift=_rate(yes) / _rate(no) if _rate(no) else np.nan, p_value=p))
    return pd.DataFrame(rows).sort_values("lift", ascending=False)


def driver_regression(users: pd.DataFrame, outcome: str = "retained_w4") -> pd.DataFrame:
    """Logistic regression: the effect of each behaviour on week-4 retention,
    holding channel, platform, city tier and onboarding version fixed.
    Reported as odds ratios with 95% confidence intervals."""
    import statsmodels.api as sm

    u = users[users["mature"] & users["onboarded"]].copy()
    X = u[list(DRIVERS)].astype(float)
    for col in ["acquisition_channel", "platform", "city_tier", "onboarding_version"]:
        X = X.join(pd.get_dummies(u[col], prefix=col, drop_first=True, dtype=float))
    X = sm.add_constant(X)
    model = sm.Logit(u[outcome].astype(float), X).fit(disp=False)
    ci = np.exp(model.conf_int())
    out = pd.DataFrame({"odds_ratio": np.exp(model.params), "ci_low": ci[0], "ci_high": ci[1],
                        "p_value": model.pvalues}).drop(index="const")
    out.index.name = "variable"
    out = out.reset_index()
    base = {"acquisition_channel": "app store search", "platform": "Android",
            "city_tier": "tier 1", "onboarding_version": "new"}

    def label(v):
        if v in DRIVERS:
            return DRIVERS[v]
        for col, ref in base.items():
            if v.startswith(col + "_"):
                val = v[len(col) + 1:].replace("_", " ")
                val = "iOS" if val == "ios" else val
                return f"{col.replace('_', ' ').capitalize()}: {val} (vs {ref})"
        return v
    out["label"] = out["variable"].map(label)
    return out


# ------------------------------------------------------------------ onboarding test
def two_prop_z(x1, n1, x2, n2):
    if min(n1, n2) == 0:
        return np.nan, np.nan
    p1, p2 = x1 / n1, x2 / n2
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return np.nan, np.nan
    z = (p1 - p2) / se
    return float(z), float(2 * stats.norm.sf(abs(z)))


def before_after(users: pd.DataFrame, weeks: int = 4, metric: str = "onboarded",
                 base: str = "signed_up") -> dict:
    """Compare a step's conversion for sign-ups in the N weeks before and after
    the onboarding redesign shipped on 1 Sep 2026."""
    d = C.REDESIGN_DATE
    win = pd.Timedelta(weeks=weeks)
    u = users[users[base]]
    before = u[(u["install_time"] >= d - win) & (u["install_time"] < d)]
    after = u[(u["install_time"] >= d) & (u["install_time"] < d + win)]
    x1, n1 = int(after[metric].sum()), len(after)
    x2, n2 = int(before[metric].sum()), len(before)
    z, p = two_prop_z(x1, n1, x2, n2)
    p1, p2 = x1 / n1, x2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    mix = pd.DataFrame({
        "before": before["acquisition_channel"].value_counts(normalize=True),
        "after": after["acquisition_channel"].value_counts(normalize=True)})
    return dict(metric=metric, n_before=n2, n_after=n1, rate_before=p2, rate_after=p1,
                diff_pts=(p1 - p2) * 100, ci_low_pts=(p1 - p2 - 1.96 * se) * 100,
                ci_high_pts=(p1 - p2 + 1.96 * se) * 100, z=z, p_value=p, channel_mix=mix)


# ------------------------------------------------------------------ incident detection
def weekly_step_rates(users: pd.DataFrame, by: str = "platform") -> pd.DataFrame:
    """Weekly first-check-in and activation rates (of onboarded users) per segment.
    Only users with 7+ days of data are counted."""
    u = users[users["onboarded"] & (users["days_observed"] >= 7)]
    g = u.groupby(["install_week", by])
    out = pd.DataFrame({"onboarded_users": g.size(),
                        "first_checkin_rate": g["first_checkin_7d"].mean(),
                        "activation_rate": g["activated"].mean()}).reset_index()
    return out


def flag_drops(rates: pd.DataFrame, metric: str = "activation_rate", by: str = "platform",
               window: int = 4, threshold: float = 0.20) -> pd.DataFrame:
    """Flag weeks where a segment's rate falls more than `threshold` (relative)
    below the median of its previous `window` weeks."""
    out = []
    for val, g in rates.sort_values("install_week").groupby(by):
        base = g[metric].shift(1).rolling(window, min_periods=window).median()
        drop = 1 - g[metric] / base
        out.append(g.assign(baseline=base, relative_drop=drop, flagged=drop > threshold))
    return pd.concat(out).sort_values(["install_week", by])


# ------------------------------------------------------------------ growth accounting
def growth_accounting(users: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    """For each calendar week (Mon-Sun), split active users into new (first active week), retained and
    resurrected, and count churned users (active last week, not this week).
    Quick ratio = (new + resurrected) / churned; above 1 means the active base grows."""
    a = activity[activity["user_id"].isin(users["user_id"])]
    wk = a["event_date"] - pd.to_timedelta(a["event_date"].dt.weekday, unit="D")
    aw = a.assign(week=wk)[["user_id", "week"]].drop_duplicates()
    weeks = sorted(aw["week"].unique())
    sets = aw.groupby("week")["user_id"].apply(set)
    ever = set()
    rows = []
    prev = set()
    last_full = C.DATA_END.tz_localize(None).normalize() - pd.Timedelta(days=6)
    for w in weeks:
        if w > last_full:
            break
        cur = sets.get(w, set())
        new = cur - ever                       # first week they were ever active
        retained = cur & prev
        resurrected = (cur - prev) & ever      # back after at least a week away
        churned = prev - cur
        rows.append(dict(week=w, active=len(cur), new=len(new), retained=len(retained),
                         resurrected=len(resurrected), churned=len(churned)))
        ever |= cur
        prev = cur
    g = pd.DataFrame(rows)
    g["quick_ratio"] = (g["new"] + g["resurrected"]) / g["churned"].replace(0, np.nan)
    return g


def stickiness(users: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    """Daily DAU / trailing-30-day MAU."""
    a = activity[activity["user_id"].isin(users["user_id"])]
    days = pd.date_range(a["event_date"].min() + pd.Timedelta(days=29), a["event_date"].max())
    by_day = a.groupby("event_date")["user_id"].apply(set)
    rows = []
    for d in days:
        window = by_day[(by_day.index > d - pd.Timedelta(days=30)) & (by_day.index <= d)]
        mau = len(set().union(*window.values)) if len(window) else 0
        dau = len(by_day.get(d, set()))
        rows.append(dict(date=d, dau=dau, mau=mau, dau_mau=dau / mau if mau else np.nan))
    return pd.DataFrame(rows)
