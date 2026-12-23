"""Turn the numbers into plain-English findings. Nothing is hard-coded:
every sentence is computed from whatever data (and filters) are passed in."""
from __future__ import annotations

import pandas as pd

from . import metrics as M
from .charts import nice


def findings(users: pd.DataFrame, activity: pd.DataFrame) -> list[str]:
    out = []
    f = M.funnel(users)
    if f["users"].iloc[0] < 200:
        return ["Too few mature users in this selection to draw conclusions."]
    drop = M.biggest_drop(f)
    prev = f.loc[f.index[f["stage"] == drop["stage"]][0] - 1, "stage"]
    out.append(f"**Biggest leak:** {drop['lost_at_step']:,} users are lost between "
               f"'{prev}' and '{drop['stage']}' ({1 - drop['step_conversion']:.0%} of those who reached '{prev}').")
    out.append(f"**End to end:** {f['pct_of_installs'].iloc[-1]:.1%} of installs are still active in week 4.")

    if users["acquisition_channel"].nunique() > 1:
        r = users[users["mature"]].groupby("acquisition_channel")["retained_w4"].mean().sort_values()
        out.append(f"**Channels:** {nice(r.index[-1])} users retain best ({r.iloc[-1]:.0%} in week 4), "
                   f"{nice(r.index[0])} worst ({r.iloc[0]:.0%}), a {r.iloc[-1] / r.iloc[0]:.1f}x gap.")

    try:
        b = M.before_after(users)
        if b["p_value"] < 0.05:
            out.append(f"**Onboarding redesign (1 Sep):** completion went from {b['rate_before']:.0%} to "
                       f"{b['rate_after']:.0%} (+{b['diff_pts']:.1f} pts, 95% CI {b['ci_low_pts']:.1f} to "
                       f"{b['ci_high_pts']:.1f}). Before/after, not a randomised test.")
    except ZeroDivisionError:
        pass

    if users["platform"].nunique() > 1:
        fl = M.flag_drops(M.weekly_step_rates(users))
        fl = fl[fl["flagged"]]
        if len(fl):
            plats = ", ".join(sorted({nice(p) for p in fl["platform"]}))
            weeks = ", ".join(f"{w:%d %b}" for w in sorted(fl["install_week"].unique()))
            worst = fl.sort_values("relative_drop").iloc[-1]
            out.append(f"**Incident:** activation fell sharply on {plats} for install weeks {weeks}; "
                       f"worst week {worst['activation_rate']:.0%} vs a normal {worst['baseline']:.0%}.")

    d = M.driver_lifts(users).set_index("column")
    if "reminder_set" in d.index:
        r = d.loc["reminder_set"]
        out.append(f"**Reminders:** users who set one in onboarding retain {r['retention_if_yes']:.0%} vs "
                   f"{r['retention_if_no']:.0%} in week 4. Worth an A/B test of making it the default.")
    return out
