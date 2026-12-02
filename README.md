# VFGM AI Delay Forecast — MAI 104, Group 4

A working demo of the tool described in our report: two machine learning models
(weather delays and late deliveries) feed a schedule forecast for the pilot
project **Riverside Commons**, shown in an HTML dashboard with sliders, charts,
a simulated assistant and an upload option for new projects.

VFGM Construction Group, Riverside Commons and all data are fictional and synthetic.

## Quick start on a Mac

You need Python 3.10 or newer (`python3 --version`). If you don't have it: `brew install python`.

```bash
cd vfgm_ai_delay_tool                      # the unzipped folder
python3 -m venv .venv            # a private Python for this project
source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh                     # data -> models -> dashboard (about 10 seconds)
python3 serve.py                 # then open http://localhost:8000
```

Stop the server with Ctrl+C. Next time you only need `source .venv/bin/activate` and `python3 serve.py`.

**About the assistant panel.** The assistant answers are simulated: the page writes them from the
current forecast, and no AI service is called. Connecting a GPT model is planned as future work.

**No server at all?** You can also double-click `dashboard/index.html`. Everything
works the same way.

## With Docker instead

```bash
docker build -t vfgm .
docker run --rm -p 8000:8000 vfgm
```

Open http://localhost:8000. The image builds the data and models during `docker build`.

## What is in the folder

| File | What it does |
|---|---|
| `common.py` | Shared assumptions: schedule template (44 activities, 3 milestones, contingency), climate, weather sensitivity by activity type, deliveries, model features |
| `generate_data.py` | Synthetic history: 200 past projects (8,800 activities, 3,800 deliveries, daily weather, hidden site factor, suppliers with hidden reliability) and Riverside Commons at week 28 |
| `weather_model.py` | **Model 1.** Regression (linear vs gradient boosting vs flat allowance) for weather-lost days; classification (logistic vs random forest vs rule) for slips > 3 days; forecast-error test |
| `delivery_model.py` | **Model 2.** Classification (logistic vs random forest vs promised date / supplier rule) for deliveries 5+ days late |
| `forecast.py` | Critical path forecast that uses both models, plus the 500-run completion range |
| `export_dashboard.py` | Exports models and project to the dashboard; completion-date test on the 40 test projects; writes `results/report_tables.md` |
| `check_parity.py` | Confirms the browser engine gives exactly the same results as the Python code (needs Node.js; optional) |
| `dashboard/` | `index.html` (the dashboard), `engine.js` (models + forecast in the browser), `dashboard_data.js/.json` (generated) |
| `serve.py` | Serves the dashboard at http://localhost:8000 (standard library only; optional) |
| `templates/` | CSV templates for uploading a new project, and the sample project Harbourview Offices |
| `results/` | Metrics, coefficient tables, completion test and the **numbers for Tables 5–7** (`report_tables.md`) |

Everything is reproducible: `./run_all.sh` always gives the same numbers (fixed seed).
`python3 generate_data.py --seed 7` gives a different but equally valid history.

## Using the dashboard

* **Sliders, "Next two weeks"**: number of working days with rain, heavy rain, heat, freezing, wind and snow in the 10-day forecast. Days after that use typical weather for the month.
* **Subcontractor performance** and **inspection wait**: simulated inputs (not models), as in the report.
* **Activities at risk**: tick *add* under Protection to test tarps/heating/windbreaks.
* **Material deliveries**: per delivery, keep the model's prediction, confirm it on time, or enter a delay the supplier announced.
* **Charts**: Gantt (plan vs forecast, critical path outlined, status date line), completion-date distribution (500 runs), weather risk of the next exposed activities. Hover for details.
* **Export CSV**: the forecast for every activity and delivery.
* **+ Add project**: upload a schedule CSV (id, name, duration_days, predecessors; type/exposure/trade/status optional) and an optional deliveries CSV, with a start date and a status date. Click *Load the sample project* to try it with Harbourview Offices. Uploaded projects are kept in that browser.

## Suggested demo script (Riverside Commons, end of week 28)

| Step | What to do | What the dashboard shows |
|---|---|---|
| 1 | Open the page | Completion Apr 24, 2028, 4 working days ahead of the Apr 28 plan; 4 of 25 contingency days left; windows 4-6 and cladding 4-6 deliveries flagged Late |
| 2 | Click **Early winter storm** | Roof slab pour moves to Watch, roofing High; completion Apr 28 (contingency used up) |
| 3 | Tick protection for roof slab, roofing and both cladding activities | Completion Apr 13; range narrows |
| 4 | Reset, click **Wet fortnight**, set *Windows levels 4-6* to "20 days late" | Completion May 5, 5 working days late; enclosure moves to Feb 18 |
| 5 | Set the windows to "Confirmed on time" | Back to Apr 25 — shows why a firm supplier date matters |
| 6 | Envelope slider to 15% slower | Completion May 11, 9 days late |
| 7 | Click **Draft the weekly risk report** | The assistant drafts the risk section from the numbers on screen (simulated) |
| 8 | **+ Add project → Load the sample project** | A second project fills the same dashboard |

## Results (test projects never seen in training)

See `results/report_tables.md` for the tables in report format. In short:

* Weather-lost days: gradient boosting MAE 0.47 days vs 1.21 for the flat allowance (61% less error); 0.51 with forecast errors.
* Weather slip warnings: logistic regression recall 59%, precision 76% (rule: 77% / 14%).
* Late deliveries: logistic regression recall 55%, precision 78%; counting Watch too, recall 80%, precision 59%.
* Completion date from the halfway point: average error 6.8 working days, 57% within ±5 (static schedule 13.6 days, 12.5%).

These are on synthetic data built with known patterns, so real-world results would be lower.

## Troubleshooting

* `zsh: permission denied: ./run_all.sh` → `chmod +x run_all.sh` or run `bash run_all.sh`.
* `Address already in use` → another program uses port 8000: `PORT=8001 python3 serve.py`.
* `check_parity.py` skipped → Node.js isn't installed (`brew install node`); it's only a check.
