"""
Generate a realistic, deliberately messy event log for a fictional
habit-tracking app called StreakNest.

Why synthetic data?
    Real product analytics data is private. Generating it ourselves means we
    know the "truth" (the effects we planted), so we can check that the
    analysis actually finds them. The planted effects are written to
    data/raw/ground_truth.json.

What gets written
    data/raw/users.csv   one row per user profile (with duplicate rows)
    data/raw/events.csv  one row per event the app sent (messy on purpose)

Planted effects (the analysis should rediscover all of them)
    1. Onboarding redesign on 2026-09-01 (app 3.3.0) raises onboarding
       completion from about 62% to about 75% of sign-ups.
    2. Android app 3.4.0 (5-18 Oct 2026) has a bug that makes most habit
       check-ins fail, so first check-in and activation dip for Android.
    3. Referral users are the most engaged; paid-social users the least.
    4. Setting a reminder during onboarding genuinely raises engagement
       (it is causal in the simulation).
    5. Inviting a friend is only correlated with engagement: engaged users
       invite more, but inviting does not change behaviour.
    6. Changing the colour theme has no effect at all (a decoy).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

IST = timezone(timedelta(hours=5, minutes=30))
FIRST_INSTALL = datetime(2026, 6, 1, tzinfo=IST)
LAST_INSTALL = datetime(2026, 12, 6, tzinfo=IST)
DATA_END = datetime(2026, 12, 6, 23, 59, 59, tzinfo=IST)  # date of the export

REDESIGN_DATE = datetime(2026, 9, 1, tzinfo=IST)
BUG_START = datetime(2026, 10, 5, tzinfo=IST)
BUG_END = datetime(2026, 10, 19, tzinfo=IST)  # fix 3.4.1 released this day

CHANNELS = {  # share of installs, sign-up rate, engagement multiplier
    "organic": (0.30, 0.82, 1.10),
    "app_store_search": (0.22, 0.80, 1.00),
    "paid_social": (0.28, 0.70, 0.72),
    "referral": (0.10, 0.89, 1.45),
    "influencer": (0.10, 0.74, 0.85),
}
TIERS = {"tier_1": (0.50, 1.05), "tier_2": (0.30, 1.00), "tier_3": (0.20, 0.90)}
PLATFORMS = {"android": 0.58, "ios": 0.42}

RELEASES = [  # (date, version)
    (datetime(2026, 5, 20, tzinfo=IST), "3.1.0"),
    (datetime(2026, 7, 15, tzinfo=IST), "3.2.0"),
    (REDESIGN_DATE, "3.3.0"),
    (BUG_START, "3.4.0"),
    (BUG_END, "3.4.1"),
]
LEGACY_VERSION = "2.9.3"  # old SDK on some Android phones: logs local time, no timezone


def version_at(ts: datetime, legacy: bool) -> str:
    if legacy:
        return LEGACY_VERSION
    v = RELEASES[0][1]
    for d, ver in RELEASES:
        if ts >= d:
            v = ver
    return v


def daily_install_counts(rng: np.random.Generator) -> list[tuple[datetime, int]]:
    out = []
    day = FIRST_INSTALL
    i = 0
    while day <= LAST_INSTALL:
        base = 100 * (1 + 0.0015 * i)            # slow growth
        if day.weekday() >= 5:
            base *= 1.25                         # weekends busier
        out.append((day, int(rng.poisson(base))))
        day += timedelta(days=1)
        i += 1
    return out


def simulate(rng: np.random.Generator):
    users, events = [], []
    uid = 100000

    ch_names = list(CHANNELS)
    ch_p = [CHANNELS[c][0] for c in ch_names]
    tier_names = list(TIERS)
    tier_p = [TIERS[t][0] for t in tier_names]

    for day, n in daily_install_counts(rng):
        for _ in range(n):
            uid += 1
            user_id = f"u{uid}"
            channel = rng.choice(ch_names, p=ch_p)
            tier = rng.choice(tier_names, p=tier_p)
            platform = "android" if rng.random() < PLATFORMS["android"] else "ios"
            legacy = platform == "android" and rng.random() < 0.15
            # install time: more in the evening (IST)
            hour = int(np.clip(rng.normal(19, 3.5), 0, 23))
            install = day + timedelta(hours=hour, minutes=int(rng.integers(0, 60)),
                                      seconds=int(rng.integers(0, 60)))
            users.append(dict(user_id=user_id, acquisition_channel=channel,
                              city_tier=tier, platform=platform))

            def ev(name, ts):
                if ts <= DATA_END:
                    events.append((user_id, name, ts, platform, version_at(ts, legacy), legacy))

            ev("app_install", install)

            # 1. sign up
            if rng.random() > CHANNELS[channel][1]:
                continue
            t = install + timedelta(minutes=float(rng.exponential(4)) + 0.5)
            ev("signup", t)

            # 2. onboarding (planted effect 1: redesign)
            p_onb = 0.75 if install >= REDESIGN_DATE else 0.62
            p_onb += 0.03 if platform == "ios" else 0.0
            onboarded = rng.random() < p_onb
            reminder = theme = False
            if onboarded:
                t += timedelta(minutes=float(rng.exponential(3)) + 1)
                reminder = rng.random() < 0.45        # planted effect 4 (causal)
                theme = rng.random() < 0.30           # planted effect 6 (decoy)
                if reminder:
                    ev("reminder_set", t - timedelta(seconds=40))
                if theme:
                    ev("theme_changed", t - timedelta(seconds=20))
                ev("onboarding_complete", t)

            # latent engagement
            u = rng.lognormal(0.0, 0.55) * CHANNELS[channel][2] * TIERS[tier][1]
            if reminder:
                u *= 1.6
            if not onboarded:
                u *= 0.12
            lifetime = rng.exponential(30 * u) + 1      # days until the user quits for good
            p_checkin_day = 0.88

            days_avail = (DATA_END - install).days
            checkin_days = 0
            subscribed = False
            for d in range(0, days_avail + 1):
                if d > lifetime:
                    break
                curve = 0.30 + 0.70 * np.exp(-d / 5)
                p_active = 0.92 if (d == 0 and onboarded) else min(0.95, 0.55 * u * curve)
                if rng.random() >= p_active:
                    continue
                n_sessions = 1 + rng.poisson(0.6 * min(u, 3))
                for s in range(n_sessions):
                    if d == 0:
                        ts = t + timedelta(minutes=2 + 30 * s + float(rng.exponential(5)))
                    else:
                        ts = (install.replace(hour=0, minute=0, second=0) + timedelta(days=d)
                              + timedelta(hours=float(np.clip(rng.normal(20 if s == 0 else 9, 3), 0, 23.9))))
                    ev("session_start", ts)
                    if s == 0 and onboarded:
                        p_ci = p_checkin_day
                        # planted effect 2: Android 3.4.0 check-in bug
                        if (platform == "android" and not legacy and BUG_START <= ts < BUG_END):
                            p_ci = 0.25
                        if rng.random() < p_ci:
                            for k in range(1 + rng.poisson(0.8)):
                                ev("habit_checkin", ts + timedelta(minutes=1 + k))
                            checkin_days += 1
                    # planted effect 5: invites follow engagement (correlation only)
                    if rng.random() < 0.012 * min(u, 3):
                        ev("invite_sent", ts + timedelta(minutes=3))
                # premium subscription
                if not subscribed and d >= 2 and onboarded:
                    p_sub = 0.0012 * min(checkin_days, 15)
                    if rng.random() < p_sub:
                        subscribed = True
                        ev("subscription_started", ts + timedelta(minutes=5))

    return users, events


def make_messy(users, events, rng):
    u = pd.DataFrame(users)
    e = pd.DataFrame(events, columns=["user_id", "event_name", "ts", "platform",
                                      "app_version", "legacy"])
    e = e.sort_values("ts").reset_index(drop=True)
    e.insert(0, "event_id", [f"e{i:08d}" for i in range(1, len(e) + 1)])

    # timestamps: modern SDK sends UTC ISO with Z, legacy SDK sends local IST, no timezone
    utc = e["ts"].map(lambda x: x.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    local = e["ts"].map(lambda x: x.strftime("%Y-%m-%d %H:%M:%S"))
    e["event_time"] = np.where(e["legacy"], local, utc)

    # internal QA accounts that hammer the app
    qa_rows = []
    for q in range(60):
        qid = f"qa_{q:03d}"
        start = FIRST_INSTALL + timedelta(days=int(rng.integers(0, 150)))
        u.loc[len(u)] = dict(user_id=qid, acquisition_channel="organic",
                             city_tier="tier_1", platform=rng.choice(["ios", "android"]))
        for k in range(int(rng.integers(150, 400))):
            ts = start + timedelta(hours=float(rng.uniform(0, 24 * 20)))
            name = rng.choice(["session_start", "habit_checkin", "signup", "app_install",
                               "onboarding_complete", "subscription_started"])
            qa_rows.append(dict(event_id=f"q{q:03d}{k:05d}", user_id=qid, event_name=name,
                                event_time=ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                platform="ios", app_version="3.4.1"))
    e = e.drop(columns=["ts", "legacy"])
    e = pd.concat([e, pd.DataFrame(qa_rows)], ignore_index=True)

    n = len(e)
    # inconsistent event names
    idx = rng.choice(n, size=int(n * 0.03), replace=False)
    e.loc[idx, "event_name"] = e.loc[idx, "event_name"].map(
        lambda s: rng.choice([s.title(), s.upper(), f" {s} ", s.replace("_", "-")]))
    # inconsistent / missing platform labels
    idx = rng.choice(n, size=int(n * 0.05), replace=False)
    variants = {"ios": ["iOS", "IOS", "ios ", ""], "android": ["Android", "ANDROID", " android", ""]}
    e.loc[idx, "platform"] = e.loc[idx, "platform"].map(lambda s: rng.choice(variants.get(s, [s])))
    # missing user ids
    idx = rng.choice(n, size=int(n * 0.002), replace=False)
    e.loc[idx, "user_id"] = np.nan
    # future-dated events (phone clock wrong)
    idx = rng.choice(n, size=150, replace=False)
    e.loc[idx, "event_time"] = [
        (DATA_END + timedelta(days=int(rng.integers(20, 400)))).astimezone(timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%SZ") for _ in idx]
    # events before install (clock skew)
    idx = rng.choice(n, size=200, replace=False)
    e.loc[idx, "event_time"] = [
        (FIRST_INSTALL - timedelta(days=int(rng.integers(30, 900)))).astimezone(timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%SZ") for _ in idx]
    # exact duplicates (SDK retries) and re-sent duplicates with a new id
    dups = e.sample(frac=0.010, random_state=SEED)
    resent = e.sample(frac=0.005, random_state=SEED + 1).copy()
    resent["event_id"] = [f"r{i:08d}" for i in range(len(resent))]
    e = pd.concat([e, dups, resent], ignore_index=True).sample(frac=1, random_state=SEED)

    # users table: duplicated rows with messy channel labels
    du = u.sample(frac=0.02, random_state=SEED).copy()
    du["acquisition_channel"] = du["acquisition_channel"].map(
        lambda s: rng.choice([s.title(), s.replace("_", " "), s.upper()]))
    u = pd.concat([u, du], ignore_index=True).sample(frac=1, random_state=SEED)
    return u, e


def main():
    rng = np.random.default_rng(SEED)
    users, events = simulate(rng)
    u, e = make_messy(users, events, rng)
    RAW.mkdir(parents=True, exist_ok=True)
    u.to_csv(RAW / "users.csv", index=False)
    e.to_csv(RAW / "events.csv", index=False)
    truth = {
        "data_end_ist": DATA_END.isoformat(),
        "installs_from": FIRST_INSTALL.date().isoformat(),
        "installs_to": LAST_INSTALL.date().isoformat(),
        "real_users": len(users),
        "qa_users": 60,
        "planted_effects": {
            "onboarding_redesign": {"date": "2026-09-01", "version": "3.3.0",
                                     "onboarding_rate_before": "about 0.62 (+0.03 iOS)",
                                     "onboarding_rate_after": "about 0.75 (+0.03 iOS)"},
            "android_checkin_bug": {"from": "2026-10-05", "to": "2026-10-18", "version": "3.4.0",
                                     "checkin_success_during_bug": 0.25, "normal": 0.88},
            "channel_engagement_multiplier": {c: v[2] for c, v in CHANNELS.items()},
            "reminder_set": "causal: engagement x1.6",
            "invite_sent": "correlated only, no causal effect",
            "theme_changed": "no effect (decoy)",
        },
    }
    (RAW / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    print(f"users.csv: {len(u):,} rows | events.csv: {len(e):,} rows | real users {len(users):,}")


if __name__ == "__main__":
    main()
