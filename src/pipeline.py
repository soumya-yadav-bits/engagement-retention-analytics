"""
Data pipeline: raw CSV exports -> clean events -> one row per user.

Every cleaning step is logged with the rows before and after, so the
data-quality report can show exactly what was fixed and why.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class QualityLog:
    steps: list = field(default_factory=list)

    def add(self, table: str, step: str, before: int, after: int, note: str = ""):
        self.steps.append(dict(table=table, step=step, rows_before=before,
                               rows_after=after, rows_changed=before - after, note=note))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)


# ---------------------------------------------------------------- loading
def load_raw(raw_dir=C.RAW_DIR):
    users = pd.read_csv(raw_dir / "users.csv", dtype=str)
    events = pd.read_csv(raw_dir / "events.csv", dtype=str, keep_default_na=False,
                         na_values={"user_id": [""]})
    return users, events


# ---------------------------------------------------------------- users
def clean_users(users: pd.DataFrame, log: QualityLog) -> pd.DataFrame:
    u = users.copy()
    n0 = len(u)
    u["acquisition_channel"] = (u["acquisition_channel"].str.strip().str.lower()
                                .str.replace(" ", "_", regex=False))
    u["platform"] = u["platform"].str.strip().str.lower()
    u["city_tier"] = u["city_tier"].str.strip().str.lower()
    log.add("users", "Normalise channel / platform labels", n0, n0,
            "e.g. 'Paid Social', 'PAID_SOCIAL' -> 'paid_social'")

    n = len(u)
    u = u[~u["user_id"].str.startswith("qa_")]
    log.add("users", "Remove internal QA accounts", n, len(u), "user_id starts with 'qa_'")

    n = len(u)
    u = u.drop_duplicates("user_id", keep="first")
    log.add("users", "Drop duplicate user rows", n, len(u))
    return u.reset_index(drop=True)


# ---------------------------------------------------------------- events
def parse_times(s: pd.Series) -> tuple[pd.Series, int]:
    """Modern SDK: '2026-07-03T12:52:10Z' (UTC). Legacy SDK 2.9.x: '2026-07-03 18:22:10'
    (phone's local time, India). Convert both to India time."""
    is_utc = s.str.endswith("Z")
    out = pd.Series(pd.NaT, index=s.index, dtype=f"datetime64[ns, {C.TZ}]")
    out[is_utc] = pd.to_datetime(s[is_utc], format="%Y-%m-%dT%H:%M:%SZ", utc=True).dt.tz_convert(C.TZ)
    out[~is_utc] = pd.to_datetime(s[~is_utc], format="%Y-%m-%d %H:%M:%S").dt.tz_localize(C.TZ)
    return out, int((~is_utc).sum())


def clean_events(events: pd.DataFrame, users: pd.DataFrame, log: QualityLog) -> pd.DataFrame:
    e = events.copy()
    n = len(e)
    e = e.dropna(subset=["user_id"])
    log.add("events", "Drop events with no user_id", n, len(e))

    n = len(e)
    e = e[~e["user_id"].str.startswith("qa_")]
    log.add("events", "Remove internal QA traffic", n, len(e))

    n = len(e)
    e = e.drop_duplicates("event_id")
    log.add("events", "Drop exact duplicates (same event_id, SDK retries)", n, len(e))

    raw_names = e["event_name"]
    e["event_name"] = (raw_names.str.strip().str.lower().str.replace("-", "_", regex=False))
    fixed = int((raw_names != e["event_name"]).sum())
    n = len(e)
    e = e[e["event_name"].isin(C.VALID_EVENTS)]
    log.add("events", "Standardise event names", n, len(e),
            f"{fixed:,} names fixed, e.g. 'Habit_Checkin', ' signup ', 'onboarding-complete'")

    e["event_time"], n_local = parse_times(e["event_time"])
    log.add("events", "Convert timestamps to India time", len(e), len(e),
            f"{n_local:,} legacy-SDK rows had local time with no timezone")

    n = len(e)
    e = e.drop_duplicates(["user_id", "event_name", "event_time"])
    log.add("events", "Drop re-sent duplicates (same user, event and time)", n, len(e))

    plat = e["platform"].str.strip().str.lower().replace("", np.nan)
    missing = int(plat.isna().sum())
    e["platform"] = plat.fillna(e["user_id"].map(users.set_index("user_id")["platform"]))
    log.add("events", "Fix platform labels, fill blanks from user profile", len(e), len(e),
            f"{missing:,} blank platforms filled")

    n = len(e)
    e = e[e["event_time"] <= C.DATA_END]
    log.add("events", "Drop future-dated events (wrong phone clock)", n, len(e))

    n = len(e)
    e = e[e["event_time"] >= C.TRACKING_START]
    log.add("events", "Drop events dated before tracking began (wrong phone clock)", n, len(e))

    installs = (e[e["event_name"] == "app_install"].groupby("user_id")["event_time"].min()
                .rename("install_time"))
    n, n_users = len(e), e["user_id"].nunique()
    e = e[e["user_id"].isin(installs.index) & e["user_id"].isin(users["user_id"])]
    log.add("events", "Drop users with no valid install event or no profile", n, len(e),
            f"{n_users - e['user_id'].nunique():,} users lost their install event to bad data")

    e = e.join(installs, on="user_id")
    n = len(e)
    e = e[e["event_time"] >= e["install_time"] - pd.Timedelta(minutes=1)]
    log.add("events", "Drop events dated before the user installed", n, len(e))

    e["days_since_install"] = ((e["event_time"] - e["install_time"]).dt.total_seconds()
                               // 86400).astype(int)
    e["event_date"] = e["event_time"].dt.tz_localize(None).dt.normalize()
    return e.sort_values(["user_id", "event_time"]).reset_index(drop=True)


# ---------------------------------------------------------------- user table
def build_user_table(e: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    """One row per user with every lifecycle flag the analysis needs."""
    g = e.groupby("user_id")
    t = pd.DataFrame({"install_time": g["install_time"].first()})
    t = t.join(users.set_index("user_id")[["platform", "acquisition_channel", "city_tier"]])
    t["install_date"] = t["install_time"].dt.tz_localize(None).dt.normalize()
    t["install_week"] = t["install_date"] - pd.to_timedelta(t["install_date"].dt.weekday, unit="D")
    t["days_observed"] = ((C.DATA_END - t["install_time"]).dt.total_seconds() // 86400).astype(int) + 1
    t["onboarding_version"] = np.where(t["install_time"] >= C.REDESIGN_DATE, "new (3.3+)", "old")

    def first(name, within=None):
        x = e[e["event_name"] == name]
        if within is not None:
            x = x[x["days_since_install"] < within]
        return x.groupby("user_id")["event_time"].min()

    t["installed"] = True
    t["signed_up"] = t.index.isin(first("signup").index)
    t["onboarded"] = t.index.isin(first("onboarding_complete").index) & t["signed_up"]
    t["reminder_set"] = t.index.isin(first("reminder_set").index)
    t["theme_changed"] = t.index.isin(first("theme_changed").index)
    t["invited_week1"] = t.index.isin(first("invite_sent", within=7).index)

    first_ci = first("habit_checkin")
    t["first_checkin_time"] = first_ci
    t["first_checkin_7d"] = t.index.isin(first("habit_checkin", within=7).index)
    t["first_checkin_day0"] = t.index.isin(first("habit_checkin", within=1).index)

    ci_w1 = (e[(e["event_name"] == "habit_checkin") & (e["days_since_install"] < 7)]
             .groupby("user_id")["days_since_install"].nunique())
    t["checkin_days_week1"] = ci_w1.reindex(t.index).fillna(0).astype(int)
    t["activated"] = t["checkin_days_week1"] >= C.ACTIVATION_MIN_DAYS

    sess = e[e["event_name"] == "session_start"]
    week_n = sess["days_since_install"] // 7
    active_weeks = sess.assign(week_n=week_n).groupby("user_id")["week_n"].agg(set)
    t["retained_w1"] = [1 in active_weeks.get(u, set()) for u in t.index]
    t["retained_w4"] = [4 in active_weeks.get(u, set()) for u in t.index]
    t["active_days"] = sess.groupby("user_id")["event_date"].nunique().reindex(t.index).fillna(0).astype(int)

    sub = first("subscription_started")
    t["subscribed"] = t.index.isin(sub.index)
    sub_day = ((sub - t["install_time"].reindex(sub.index)).dt.total_seconds() // 86400)
    t["subscribed_by_d35"] = t.index.isin(sub_day[sub_day < 35].index)

    t["mature_w1"] = t["days_observed"] >= 14
    t["mature"] = t["days_observed"] >= C.MATURE_DAYS
    t["minutes_to_signup"] = (first("signup") - t["install_time"]).dt.total_seconds() / 60
    t["hours_to_first_checkin"] = (first_ci - t["install_time"]).dt.total_seconds() / 3600
    return t.reset_index().rename(columns={"index": "user_id"})


def daily_activity(e: pd.DataFrame) -> pd.DataFrame:
    """One row per user per day they opened the app."""
    s = e[e["event_name"] == "session_start"]
    return s[["user_id", "event_date", "days_since_install"]].drop_duplicates(["user_id", "event_date"])


def run_pipeline(raw_dir=C.RAW_DIR, save=True):
    log = QualityLog()
    users_raw, events_raw = load_raw(raw_dir)
    users = clean_users(users_raw, log)
    events = clean_events(events_raw, users, log)
    user_table = build_user_table(events, users)
    activity = daily_activity(events)
    if save:
        C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        user_table.to_csv(C.PROCESSED_DIR / "user_table.csv", index=False)
    return dict(events=events, users=user_table, activity=activity, log=log.to_frame(),
                raw_counts=dict(users=len(users_raw), events=len(events_raw)))

