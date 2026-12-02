"""
Exports everything the dashboard needs into dashboard/dashboard_data.json:
  * the trained models as plain numbers (coefficients and decision trees),
    so the browser can run them with no Python and no internet
  * Riverside Commons in the format the forecast uses
  * the climate, activity types and feature lists (needed for uploaded projects)
  * the test results for the "How the models work" panel

It also runs the completion-date test on the 40 test projects and writes
results/metrics.json and results/report_tables.md (numbers for Section 5).

Run: python export_dashboard.py   (after weather_model.py and delivery_model.py)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import common as C
import forecast as F

ROOT = Path(__file__).parent
DATA, MODELS, RESULTS, DASH = ROOT / "data", ROOT / "models", ROOT / "results", ROOT / "dashboard"


# --------------------------------------------------------------------------
# Models -> JSON
# --------------------------------------------------------------------------
def tree_json(t):
    return {"left": t.children_left.tolist(), "right": t.children_right.tolist(),
            "feature": t.feature.tolist(),
            "threshold": [float(np.float32(x)) for x in t.threshold],
            "value": [float(v) for v in t.value[:, 0, 0]]}


def rf_tree_json(t):
    j = tree_json(t)
    v = t.value[:, 0, :]
    j["value"] = (v[:, 1] / v.sum(axis=1)).tolist()       # share of "late/slip" in each leaf
    return j


def logistic_json(pipe, features):
    sc, lr = pipe[0], pipe[-1]
    return {"kind": "logistic", "features": list(features), "intercept": float(lr.intercept_[0]),
            "coef": lr.coef_[0].tolist(), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist()}


def model_json(m, name, features):
    if name == "linear_regression":
        return {"kind": "linear", "features": list(features), "intercept": float(m.intercept_), "coef": m.coef_.tolist()}
    if name == "gradient_boosting":
        return {"kind": "gb_regressor", "features": list(features), "init": float(m.init_.constant_[0][0]),
                "learning_rate": m.learning_rate, "trees": [tree_json(e[0].tree_) for e in m.estimators_]}
    if name == "logistic_regression":
        return logistic_json(m, features)
    if name == "random_forest":
        return {"kind": "rf_classifier", "features": list(features), "trees": [rf_tree_json(e.tree_) for e in m.estimators_]}
    raise ValueError(name)


def export_models():
    w = joblib.load(MODELS / "weather_model.joblib")
    d = joblib.load(MODELS / "delivery_model.joblib")
    acts = pd.read_csv(DATA / "activities.csv")
    train = acts[~acts.project_id.isin(w["test_projects"])]
    from weather_model import features as wfeat
    reg = w[w["use_reg"]]
    resid = train.weather_lost_days.to_numpy() - np.maximum(reg.predict(wfeat(train)), 0)
    sd = {e: round(float(np.std(resid[(train.exposure == e).to_numpy()])), 3) for e in ("outdoor", "partial", "indoor")}
    return {
        "weather_reg": model_json(reg, w["use_reg"], C.WEATHER_FEATURES),
        "weather_reg_name": w["use_reg"],
        "weather_clf": model_json(w[w["use_clf"]], w["use_clf"], C.WEATHER_FEATURES),
        "weather_clf_name": w["use_clf"],
        "weather_explainer": logistic_json(w["logistic_regression"], C.WEATHER_FEATURES),
        "delivery": model_json(d[d["use"]], d["use"], C.DELIVERY_FEATURES),
        "delivery_name": d["use"],
        "delivery_explainer": logistic_json(d["logistic_regression"], C.DELIVERY_FEATURES),
        "typical_delay": {k: int(v) for k, v in d["typical_delay"].items()},
        "weather_residual_sd": sd,
    }


# --------------------------------------------------------------------------
# Projects -> forecast format
# --------------------------------------------------------------------------
def case_project():
    c = json.loads((DATA / "case_project.json").read_text())
    start = C.date.fromisoformat(c["start_date"])
    deliv = []
    for d in c["deliveries"]:
        month = C.wd_to_date(start, d["promised_day"]).month
        x = C.delivery_feature_row(d["group"], d["custom"], d["supplier_on_time_rate"], d["supplier_history"],
                                   d["order_lead_ratio"], month, d["size"])
        deliv.append({**d, "features": x})
    return {"name": c["name"], "description": c["description"], "start_date": c["start_date"],
            "status_day": c["status_day"], "status_date": c["status_date"],
            "default_forecast": c["default_forecast"], "activities": c["activities"], "deliveries": deliv,
            "weather_so_far": c["weather_so_far"]}


def past_project_at(pid, plans, acts, deliveries, weather, status_day, projects):
    """A finished test project rebuilt as it looked on `status_day`, for the completion-date test."""
    p = plans[pid]
    start = C.date.fromisoformat(p["start_date"])
    a_hist = acts[acts.project_id == pid].set_index("activity_id")
    rows = []
    plan = F.cpm([{"id": a["id"], "preds": a["preds"]} for a in p["activities"]],
                 {a["id"]: a["duration"] for a in p["activities"]},
                 waits={a["id"]: C.INSPECTION_WAIT_DEFAULT for a in p["activities"] if a["inspection"]})
    actual_finish = {}
    for a in p["activities"]:
        r = dict(a)
        r["planned_start"] = plan["es"][a["id"]]
        if a["id"] in a_hist.index:
            h = a_hist.loc[a["id"]]
            s0 = int(h.start_day)
            f0 = int(h.start_day + h.planned_duration + h.weather_lost_days)
            actual_finish[a["id"]] = f0
            if f0 <= status_day:
                r.update(status="done", actual_start=s0, actual_finish=f0)
            elif s0 < status_day:
                r.update(status="in progress", actual_start=s0)
            else:
                r["status"] = "not started"
        else:
            r["status"] = "not started"
        rows.append(r)
    dl = []
    for d in deliveries[deliveries.project_id == pid].itertuples():
        arr = d.promised_day + d.days_late
        x = C.delivery_feature_row(d.group, d.custom, d.supplier_on_time_rate, d.supplier_history,
                                   d.order_lead_ratio, d.month, d.size)
        item = {"id": d.delivery_id, "material": d.material, "group": d.group, "activity": d.activity,
                "promised_day": int(d.promised_day), "features": x}
        if arr < status_day:
            item.update(status="delivered", arrival_day=int(arr))
        else:
            item["status"] = "pending"
        dl.append(item)
    w = weather[weather.project_id == pid].set_index("day")
    nxt = w.loc[status_day:status_day + C.FORECAST_DAYS - 1, C.CONDITIONS].sum()
    return {"start_date": p["start_date"], "status_day": status_day, "activities": rows, "deliveries": dl,
            "default_forecast": {c: int(nxt[c]) for c in C.CONDITIONS}}


def completion_test(models):
    """Forecast the completion date of each test project from its halfway point and compare with what happened."""
    w = joblib.load(MODELS / "weather_model.joblib")
    plans = json.loads((DATA / "past_plans.json").read_text())
    acts = pd.read_csv(DATA / "activities.csv")
    deliveries = pd.read_csv(DATA / "deliveries.csv")
    weather = pd.read_csv(DATA / "weather_daily.csv")
    projects = pd.read_csv(DATA / "past_projects.csv").set_index("project_id")
    rows = []
    for pid in w["test_projects"]:
        status = int(projects.loc[pid, "planned_finish_day"] // 2)
        proj = past_project_at(pid, plans, acts, deliveries, weather, status, projects)
        fc = F.forecast_project(proj, models)
        runs = F.simulate_range(fc, runs=200, seed=1)
        # static schedule: remaining work as planned, deliveries on the promised date, no weather
        static_models = dict(models)
        static_models["weather_reg"] = {"kind": "linear", "intercept": 0.0, "coef": [0.0] * len(C.WEATHER_FEATURES)}
        static_models["delivery"] = {"kind": "linear", "intercept": 0.0, "coef": [0.0] * len(C.DELIVERY_FEATURES)}
        static = F.forecast_project(proj, static_models)
        actual = int(projects.loc[pid, "actual_finish_day"])
        # the static schedule keeps the contingency, so compare the planned finish date when not yet passed
        static_finish = max(static["finish"], projects.loc[pid, "planned_finish_day"])
        rows.append({"project_id": pid, "status_day": status, "actual": actual, "tool": fc["finish"],
                     "tool_p10": F.percentile(runs, 10), "tool_p90": F.percentile(runs, 90),
                     "static": int(static_finish)})
    df = pd.DataFrame(rows)
    df["tool_error"] = df.tool - df.actual
    df["static_error"] = df.static - df.actual
    df["inside_range"] = (df.actual >= df.tool_p10) & (df.actual <= df.tool_p90)
    df.to_csv(RESULTS / "completion_test.csv", index=False)
    return {"projects": len(df), "status": "halfway through each test project (planned duration / 2)",
            "tool_mae_days": round(float(df.tool_error.abs().mean()), 1),
            "tool_within_5_days": round(float((df.tool_error.abs() <= 5).mean()), 3),
            "tool_median_error_days": float(df.tool_error.median()),
            "static_mae_days": round(float(df.static_error.abs().mean()), 1),
            "static_within_5_days": round(float((df.static_error.abs() <= 5).mean()), 3),
            "actual_inside_p10_p90": round(float(df.inside_range.mean()), 3)}


def report_tables(wm, dm, comp):
    r, c, fe = wm["regression"], wm["classification"], wm["forecast_error_test"]
    flat = r["flat_allowance"]["mae_days"]
    best = wm["chosen"]["regression"]
    t = ["# Numbers for Section 5 (generated by export_dashboard.py)", "",
         "## Table 5. Weather-lost days on the test projects", "",
         "| Model | Mean absolute error (days) | Relative error vs. flat allowance |", "|---|---|---|"]
    names = {"flat_allowance": "Flat weather allowance (baseline)", "linear_regression": "Linear regression",
             "gradient_boosting": "Gradient boosting"}
    for k in ("flat_allowance", "linear_regression", "gradient_boosting"):
        t.append(f"| {names[k]} | {r[k]['mae_days']:.2f} | {r[k]['mae_days'] / flat:.2f} |")
    t.append(f"| Best model ({names[best].lower()}) with forecast errors | {fe[best]['mae_days']:.2f} | {fe[best]['mae_days'] / flat:.2f} |")
    t += ["", "## Table 6. Classification results on the test projects", "",
          "| Model | Recall | Precision | AUC |", "|---|---|---|---|"]
    dc = dm["classification"]
    rows = [("Weather slip: rule (baseline)", c["simple_rule"]), ("Weather slip: logistic regression", c["logistic_regression"]),
            ("Weather slip: random forest", c["random_forest"]), ("Late delivery: promised date (baseline)", dc["promised_date"]),
            ("Late delivery: supplier record rule (extra baseline)", dc["supplier_rule"]),
            ("Late delivery: logistic regression", dc["logistic_regression"]),
            ("Late delivery: random forest", dc["random_forest"]),
            ("Late delivery: logistic, late or watch (25%+)", dc["logistic_late_or_watch"])]
    for n, m in rows:
        prec = "–" if m["flagged_share"] == 0 else f"{m['precision']:.2f}"
        auc = "–" if m["auc"] is None else f"{m['auc']:.2f}"
        t.append(f"| {n} | {m['recall']:.2f} | {prec} | {auc} |")
    red = 1 - r[best]["mae_days"] / flat
    dl = dc["logistic_regression"]
    t += ["", "## Table 7. Results against the objectives", "",
          "| Objective | Target | Result | Met |", "|---|---|---|---|",
          f"| Weather delays better than the flat allowance | At least 25% lower error | {red:.0%} lower | {'Yes' if red >= 0.25 else 'No'} |",
          f"| Catch late deliveries | Recall at least 75% | {dl['recall']:.0%} (late group); {dc['logistic_late_or_watch']['recall']:.0%} with watch | {'Yes' if dl['recall'] >= 0.75 else 'Partly' if dc['logistic_late_or_watch']['recall'] >= 0.75 else 'No'} |",
          f"| Keep false alarms low | Precision at least 70% | {dl['precision']:.0%} | {'Yes' if dl['precision'] >= 0.7 else 'No'} |",
          f"| Completion date forecast | Within ±5 working days | {comp['tool_within_5_days']:.0%} of test projects within ±5 days (MAE {comp['tool_mae_days']} days; static schedule {comp['static_within_5_days']:.0%}, MAE {comp['static_mae_days']}) | {'Yes' if comp['tool_mae_days'] <= 5 else 'Partly' if comp['tool_within_5_days'] >= 0.5 else 'No'} |",
          "| Warnings with reasons | 100% | every High/Watch warning shows its reasons | Yes |",
          "| Reporting time with GPT | About 80% less (indicative) | Not measured: the assistant is simulated; GPT connection is future work | Not tested |",
          "", f"Completion test: {comp['status']}; actual finish inside the P10–P90 range for {comp['actual_inside_p10_p90']:.0%} of projects."]
    return "\n".join(t) + "\n"


def main():
    DASH.mkdir(exist_ok=True)
    models = export_models()
    project = case_project()
    fc = F.forecast_project(project, models)
    runs = F.simulate_range(fc)
    wm = json.loads((RESULTS / "weather_metrics.json").read_text())
    dm = json.loads((RESULTS / "delivery_metrics.json").read_text())
    comp = completion_test(models)
    metrics = {"weather": wm, "delivery": dm, "completion": comp}
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS / "report_tables.md").write_text(report_tables(wm, dm, comp))
    meta = {
        "conditions": C.CONDITIONS, "climate": C.CLIMATE,
        "types": {k: list(v[:6]) for k, v in C.TYPES.items()}, "type_labels": {k: v[6] for k, v in C.TYPES.items()},
        "type_names": C.TYPE_NAMES, "type_keywords": C.TYPE_KEYWORDS, "default_exposure": C.DEFAULT_EXPOSURE,
        "exposure_weight": C.EXPOSURE_WEIGHT, "weather_features": C.WEATHER_FEATURES,
        "delivery_features": C.DELIVERY_FEATURES, "material_groups": C.MATERIAL_GROUPS,
        "constants": {"delivery_buffer": C.DELIVERY_BUFFER_DAYS, "late_threshold": C.LATE_THRESHOLD_DAYS,
                      "slip_threshold": C.SLIP_THRESHOLD_DAYS, "inspection_wait": C.INSPECTION_WAIT_DEFAULT,
                      "forecast_days": C.FORECAST_DAYS},
    }
    check = {"finish": fc["finish"], "planned_finish": fc["planned_finish"],
             "p10": F.percentile(runs, 10), "p50": F.percentile(runs, 50), "p90": F.percentile(runs, 90)}
    samples = {p.stem: p.read_text() for p in sorted((ROOT / "templates").glob("*.csv"))}
    out = {"generated_by": "export_dashboard.py", "samples": samples, "models": models, "projects": [project], "meta": meta,
           "metrics": metrics, "python_check": check}
    (DASH / "dashboard_data.json").write_text(json.dumps(out, separators=(",", ":")))
    # a .js copy so index.html also works when opened straight from the folder (file://)
    (DASH / "dashboard_data.js").write_text("window.DASHBOARD_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"Riverside Commons: forecast finish day {fc['finish']} vs plan {fc['planned_finish']}; "
          f"range P10 {check['p10']} / P50 {check['p50']} / P90 {check['p90']}")
    print(f"Completion test: {comp}")
    print(f"Wrote {DASH / 'dashboard_data.json'} ({(DASH / 'dashboard_data.json').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
