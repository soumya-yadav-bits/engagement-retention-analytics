# User Engagement & Retention Analytics

Funnel, cohort and retention-driver analysis for **StreakNest**, a fictional habit-tracking app,
built in Python (pandas, SciPy, statsmodels) with an interactive Streamlit dashboard.

The pipeline turns a messy raw export of **675,901 events from 23,545 user rows** into a clean
table of **22,969 users and 646,331 events**, then answers the questions a product team asks:

- **Where do users drop off?** A 6-stage lifecycle funnel: install → sign-up → onboarding →
  first check-in → activation → week-4 retention, overall and by channel, platform and city tier.
- **How long do they stay?** Weekly cohort retention (27 cohorts × 13 weeks), with
  recent cohorts censored so they aren't under-counted.
- **What predicts retention?** Week-4 retention for early behaviours, then a logistic
  regression that controls for channel, platform, tier and onboarding version.
- **Did the onboarding redesign work?** A before/after two-proportion z-test with a confidence interval.
- **Did anything break?** An automatic check that flags weekly drops in activation by platform.
- **Is the active base growing?** Weekly growth accounting (new, retained, resurrected,
  churned), quick ratio and DAU/MAU stickiness.
- **One-click export** of a 12-sheet Excel report and the cleaned user table.

> **The data is synthetic.** `scripts/generate_data.py` simulates the app and plants six known
> effects (listed in `data/raw/ground_truth.json`), so every finding can be checked against
> the truth. The tests check that the analysis recovers each one.

## Key findings

| Finding | Number |
|---|---|
| Biggest leak in the funnel | Onboarding: 30% of sign-ups never finish it (4,359 users) |
| End-to-end | 15.4% of installs are still active in week 4 |
| Best vs worst channel | Referral 32% vs paid social 13% week-4 retention (2.5×) |
| Onboarding redesign (1 Sep 2026) | Completion 63.8% → 75.9% (+12.0 pts, 95% CI 9.6–14.5) |
| Android 3.4.0 incident | Activation fell to 17% vs a normal 58% (install week of 5 Oct), flagged automatically |
| Reminder in onboarding | 46% vs 30% week-4 retention; odds ratio 1.88 after controls |
| Theme change (decoy) | No effect (p = 0.62), as planted |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py          # generates the data on the first run (about 15 s)
pytest -q                     # 10 tests
```

On a Mac you can also double-click `Start Dashboard.command`.

## Project structure

```
app.py                   Streamlit dashboard (6 tabs, sidebar filters)
scripts/generate_data.py Simulates the app and writes the messy raw CSVs
src/config.py            Dates, funnel definition, constants
src/pipeline.py          Cleaning (14 logged steps) and the one-row-per-user table
src/metrics.py           KPIs, funnel, cohorts, drivers, before/after test, incident check, growth accounting
src/insights.py          Plain-English findings computed from the numbers
src/charts.py            Plotly charts
src/report.py            Excel report
tests/test_pipeline.py   Cleaning checks and recovery of every planted effect
```

## Definitions

- **Activated:** checked in on 3 or more different days in the first 7 days.
- **Retained in week N:** opened the app on days 7N to 7N+6 after install (week 4 = days 28–34).
- **Mature user:** has 35+ days of data, so week 4 could be observed. Funnel and week-4
  numbers use only mature users.

## Screenshots

| Overview | Funnel |
|---|---|
| ![](docs/screenshots/1_overview.png) | ![](docs/screenshots/2_funnel.png) |

| Cohorts | Retention drivers |
|---|---|
| ![](docs/screenshots/3_cohorts.png) | ![](docs/screenshots/4_retention.png) |
