"""Checks that the pipeline cleans correctly and the analysis finds the
effects planted in the synthetic data (see data/raw/ground_truth.json)."""
import subprocess
import sys

import pandas as pd
import pytest

from src import config as C
from src import metrics as M
from src.pipeline import run_pipeline


@pytest.fixture(scope="session")
def r():
    if not (C.ROOT / "data" / "raw" / "events.csv").exists():
        subprocess.run([sys.executable, str(C.ROOT / "scripts" / "generate_data.py")], check=True)
    return run_pipeline(save=False)


def test_no_qa_users_or_duplicates(r):
    e, u = r["events"], r["users"]
    assert not e["user_id"].str.startswith("qa_").any()
    assert u["user_id"].is_unique
    assert not e.duplicated(["user_id", "event_name", "event_time"]).any()


def test_event_names_and_platforms_are_clean(r):
    e = r["events"]
    assert set(e["event_name"]) <= C.VALID_EVENTS
    assert set(e["platform"]) == {"android", "ios"}


def test_timestamps_in_range(r):
    e = r["events"]
    assert e["event_time"].max() <= C.DATA_END
    assert (e["event_time"] >= e["install_time"] - pd.Timedelta(minutes=1)).all()
    assert str(e["event_time"].dt.tz) == C.TZ


def test_funnel_is_monotonic(r):
    f = M.funnel(r["users"])
    assert len(f) == 6
    assert f["users"].is_monotonic_decreasing
    assert f["pct_of_installs"].iloc[0] == 1.0


def test_cohort_cells_censored(r):
    ret, _ = M.cohort_retention(r["users"], r["activity"])
    last = ret.index.max()
    assert ret.loc[last].isna().sum() >= 12      # newest cohort: almost nothing observed yet
    assert ret.iloc[0].notna().all()              # oldest cohort: fully observed
    vals = ret.stack().dropna()
    assert vals.between(0, 1).all()


def test_finds_onboarding_redesign(r):
    b = M.before_after(r["users"])
    assert b["p_value"] < 0.001 and 8 < b["diff_pts"] < 20


def test_finds_android_bug(r):
    fl = M.flag_drops(M.weekly_step_rates(r["users"]))
    hits = fl[fl["flagged"]]
    assert set(hits["platform"]) == {"android"}
    assert pd.Timestamp("2026-10-05") in set(hits["install_week"])


def test_channel_ranking(r):
    m = r["users"][r["users"]["mature"]]
    w4 = m.groupby("acquisition_channel")["retained_w4"].mean()
    assert w4.idxmax() == "referral" and w4.idxmin() == "paid_social"


def test_drivers(r):
    d = M.driver_lifts(r["users"]).set_index("column")
    assert d.loc["reminder_set", "p_value"] < 0.001
    assert d.loc["theme_changed", "p_value"] > 0.05   # the decoy shows nothing


def test_growth_accounting_balances(r):
    g = M.growth_accounting(r["users"], r["activity"])
    assert (g["active"] == g["new"] + g["retained"] + g["resurrected"]).all()
