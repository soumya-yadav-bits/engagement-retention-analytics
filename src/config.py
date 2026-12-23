"""Shared settings: paths, dates and the funnel definition."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

TZ = "Asia/Kolkata"
# The moment the data was exported. Anything later is a bad timestamp.
DATA_END = pd.Timestamp("2026-12-06 23:59:59", tz=TZ)
# Event tracking began before the first install in this export; earlier dates are bad clocks
TRACKING_START = pd.Timestamp("2026-05-01", tz=TZ)
# Date the onboarding redesign (app 3.3.0) shipped
REDESIGN_DATE = pd.Timestamp("2026-09-01", tz=TZ)

VALID_EVENTS = {
    "app_install", "signup", "onboarding_complete", "reminder_set", "theme_changed",
    "session_start", "habit_checkin", "invite_sent", "subscription_started",
}
CHANNELS = ["organic", "app_store_search", "paid_social", "referral", "influencer"]
PLATFORMS = ["android", "ios"]
TIERS = ["tier_1", "tier_2", "tier_3"]

# Funnel: each stage needs the one before it. Week 4 = days 28-34 after install,
# so a user needs 35 days of data before we can judge the last stage.
FUNNEL_STAGES = [
    ("Installed", "installed"),
    ("Signed up", "signed_up"),
    ("Completed onboarding", "onboarded"),
    ("First check-in (within 7 days)", "first_checkin_7d"),
    ("Activated (check-ins on 3+ days in week 1)", "activated"),
    ("Retained in week 4", "retained_w4"),
]
MATURE_DAYS = 35
ACTIVATION_MIN_DAYS = 3
