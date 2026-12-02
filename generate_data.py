"""
Synthetic data generator for the VFGM AI delay tool.

Creates the "company history" the models learn from, plus the pilot project
Riverside Commons as it stands at the end of week 28.

Outputs (folder data/):
  past_projects.csv   one row per finished project (200)
  activities.csv      one row per activity of those projects (weather model)
  deliveries.csv      one row per material delivery (delivery model)
  weather_daily.csv   the daily weather each project actually had
  case_project.json   Riverside Commons: plan, progress and pending deliveries

Assumptions are written next to the numbers they control. Nothing here is
real Toronto weather or real VFGM data: VFGM is fictional.

Run:  python generate_data.py            (seed 42)
      python generate_data.py --seed 7   (a different but equally valid history)
"""
import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from forecast import cpm, template_activities

ROOT = Path(__file__).parent
DATA = ROOT / "data"

N_PROJECTS = 200
SUPPLIERS_PER_GROUP = 5
SIM_DAYS = 900                       # enough working days for the slowest project
CASE_START = date(2027, 4, 5)        # Riverside Commons, Monday 5 April 2027
CASE_STATUS_DAY = 140                # end of week 28 (days 0..139 are history)
CASE_FORECAST = {"rain": 2, "heavy_rain": 0, "heat": 0, "freezing": 0, "wind": 1, "snow": 0}   # "mostly dry"


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def project_variant(rng, acts):
    """A past project: the same kind of building, with its own durations and protection choices."""
    scale = rng.uniform(0.85, 1.2)                       # bigger or smaller building
    out = []
    for a in acts:
        b = dict(a)
        if a["type"] not in ("milestone", "buffer"):
            b["duration"] = max(1, int(round(a["duration"] * scale * rng.uniform(0.9, 1.1))))
            weather_sensitive = a["exposure"] != "indoor"
            # about a third of exposed activities had protection (tarps, heaters, windbreaks)
            b["protection"] = int(rng.random() < 0.35) if weather_sensitive else 0
        out.append(b)
    return out


def execute(rng, acts, weather, site_factor, trade_mult, insp_wait, arrival):
    """
    Plays the project forward day by day.
      weather:     working-day x condition matrix (0/1)
      site_factor: hidden per-project factor (drainage, crew experience...) the models never see
      trade_mult:  subcontractor performance per trade (1.0 = as planned, 1.15 = 15% slower)
      insp_wait:   activity -> working days waiting for the inspector before it can start
      arrival:     activity -> day its material arrives (it cannot start before)
    Returns actual start, finish, work days and days lost to weather for each activity.
    """
    order = [a["id"] for a in acts]
    by_id = {a["id"]: a for a in acts}
    from forecast import topological
    res = {}
    for i in topological(acts):
        a = by_id[i]
        start = max([res[p]["finish"] for p in a["preds"]], default=0) + insp_wait.get(i, 0)
        start = max(start, arrival.get(i, 0))
        if a["type"] in ("milestone", "buffer"):          # the contingency is reserve time, not work
            res[i] = {"start": start, "finish": start, "work": 0, "lost": 0}
            continue
        work = max(1, int(round(a["duration"] * trade_mult.get(a["trade"], 1.0))))
        done, day, lost = 0.0, start, 0.0
        while done < work - 0.5:          # finished once less than half a day of work is left
            loss = C.daily_loss(weather[day], a["type"], a["exposure"], a["protection"])
            loss = min(1.0, loss * site_factor * rng.uniform(0.5, 1.5))
            done += 1.0 - loss
            lost += loss
            day += 1
        res[i] = {"start": start, "finish": day, "work": work, "lost": day - start - work}
    return res


def window_counts(weather, first, n):
    w = weather[first:first + n]
    return {c: int(w[:, k].sum()) for k, c in enumerate(C.CONDITIONS)}


def late_probability(reliability, custom, ratio, month, size):
    """True (hidden) chance that a delivery is 5+ working days late."""
    z = (-3.8 + reliability + 1.8 * custom + 8.0 * max(0.0, 1.0 - ratio) - 0.6 * max(0.0, ratio - 1.0)
         + 0.5 * (month in (12, 1, 2)) + 0.35 * (size == "large") - 0.3 * (size == "small"))
    return 1 / (1 + np.exp(-z))


def delivery_delay(rng, late):
    if late:
        return int(C.LATE_THRESHOLD_DAYS + rng.geometric(1 / 6) - 1)    # 5 days or more, typically ~10
    return int(0 if rng.random() < 0.6 else rng.integers(1, C.LATE_THRESHOLD_DAYS))


# --------------------------------------------------------------------------
# Main generator
# --------------------------------------------------------------------------
def generate(seed=42):
    rng = np.random.default_rng(seed)
    DATA.mkdir(exist_ok=True)
    base = template_activities()

    # suppliers: hidden reliability on the log-odds scale (positive = more often late)
    suppliers = {}
    for g in C.MATERIAL_GROUPS:
        for k in range(SUPPLIERS_PER_GROUP):
            suppliers[f"{g.upper()}-{k + 1}"] = {"group": g, "reliability": float(rng.normal(0, 2.2))}
    by_group = {g: [s for s, v in suppliers.items() if v["group"] == g] for g in C.MATERIAL_GROUPS}

    # 200 past projects starting between January 2018 and June 2026
    first, last = date(2018, 1, 1), date(2026, 6, 30)
    starts = sorted(first + timedelta(days=int(rng.integers(0, (last - first).days))) for _ in range(N_PROJECTS))
    starts = [d - timedelta(days=d.weekday()) for d in starts]          # projects start on a Monday

    projects = []
    for n, start in enumerate(starts):
        acts = project_variant(rng, base)
        plan = cpm(acts, {a["id"]: a["duration"] for a in acts},
                   waits={a["id"]: C.INSPECTION_WAIT_DEFAULT for a in acts if a["inspection"]})
        projects.append({"id": f"P{n + 1:03d}", "start": start, "acts": acts, "plan": plan,
                         "site_factor": float(rng.lognormal(-0.35, 0.25)),   # good drainage, crew experience...: never seen by the models
                         "trade_mult": {t: float(rng.lognormal(0, 0.06)) for t in ("Earthworks", "Concrete", "Envelope", "MEP", "Finishes")},
                         "insp_wait": {a["id"]: int(rng.choice([0, 1, 1, 1, 2, 2, 3, 4])) for a in acts if a["inspection"]},
                         "weather": C.simulate_weather(rng, start, SIM_DAYS)})

    # deliveries are promised 5 working days before the planned start of the activity that needs them;
    # outcomes are drawn in date order so a supplier's on-time rate only uses earlier deliveries
    deliveries = []
    for p in projects:
        for k, (material, act, lead, custom, size) in enumerate(C.DELIVERIES):
            promised = max(0, p["plan"]["es"][act] - C.DELIVERY_BUFFER_DAYS)
            if rng.random() < 0.2:
                size = rng.choice(C.ORDER_SIZES)
            custom = int(custom if rng.random() > 0.15 else 1 - custom)
            deliveries.append({"project_id": p["id"], "delivery_id": f"{p['id']}-D{k + 1:02d}", "material": material,
                               "group": C.MATERIAL_GROUP[material], "activity": act, "custom": custom, "size": str(size),
                               "supplier": str(rng.choice(by_group[C.MATERIAL_GROUP[material]])),
                               "typical_lead_days": lead, "order_lead_ratio": round(float(rng.uniform(0.6, 1.35)), 2),
                               "promised_day": promised, "promised_date": C.wd_to_date(p["start"], promised)})
    deliveries.sort(key=lambda d: d["promised_date"])
    history = {s: [0, 0] for s in suppliers}                            # on time, total
    for d in deliveries:
        on_time, total = history[d["supplier"]]
        d["supplier_on_time_rate"] = round(C.smoothed_on_time_rate(on_time, total), 4)
        d["supplier_history"] = total
        d["month"] = d["promised_date"].month
        pr = late_probability(suppliers[d["supplier"]]["reliability"], d["custom"], d["order_lead_ratio"], d["month"], d["size"])
        d["true_late_probability_hidden"] = round(float(pr), 4)    # never given to the models
        d["late"] = int(rng.random() < pr)
        d["days_late"] = delivery_delay(rng, d["late"])
        history[d["supplier"]][0] += 1 - d["late"]
        history[d["supplier"]][1] += 1

    # play every project forward
    deliv_by_project = {}
    for d in deliveries:
        deliv_by_project.setdefault(d["project_id"], []).append(d)
    act_rows, proj_rows, weather_rows = [], [], []
    for p in projects:
        arrival = {}
        for d in deliv_by_project[p["id"]]:
            arrival[d["activity"]] = max(arrival.get(d["activity"], 0), d["promised_day"] + d["days_late"])
        res = execute(rng, p["acts"], p["weather"], p["site_factor"], p["trade_mult"], p["insp_wait"], arrival)
        for a in p["acts"]:
            if a["type"] in ("milestone", "buffer"):
                continue
            r = res[a["id"]]
            counts = window_counts(p["weather"], r["start"], r["work"])
            act_rows.append({"project_id": p["id"], "activity_id": a["id"], "name": a["name"], "type": a["type"],
                             "exposure": a["exposure"], "trade": a["trade"], "protection": a["protection"],
                             "planned_duration": r["work"], "start_day": r["start"],
                             "start_month": C.wd_to_date(p["start"], r["start"]).month,
                             **{f"{c}_days": counts[c] for c in C.CONDITIONS},
                             "weather_lost_days": r["lost"], "slipped": int(r["lost"] > C.SLIP_THRESHOLD_DAYS)})
        finish = res["M3"]["finish"]
        proj_rows.append({"project_id": p["id"], "start_date": p["start"].isoformat(),
                          "planned_finish_day": p["plan"]["finish"], "actual_finish_day": finish,
                          "delay_days": finish - p["plan"]["finish"], "site_factor_hidden": round(p["site_factor"], 3),
                          **{f"mult_{t}": round(v, 3) for t, v in p["trade_mult"].items()}})
        for day in range(finish + 5):
            weather_rows.append([p["id"], day, *p["weather"][day]])
        # store the plan with the activities so the forecast can be replayed on past projects
        p["finish"] = finish

    pd.DataFrame(proj_rows).to_csv(DATA / "past_projects.csv", index=False)
    pd.DataFrame(act_rows).to_csv(DATA / "activities.csv", index=False)
    dd = pd.DataFrame(deliveries)
    dd["promised_date"] = dd["promised_date"].astype(str)
    dd.to_csv(DATA / "deliveries.csv", index=False)
    pd.DataFrame(weather_rows, columns=["project_id", "day", *C.CONDITIONS]).to_csv(DATA / "weather_daily.csv", index=False)
    plans = {p["id"]: {"start_date": p["start"].isoformat(),
                       "activities": [{k: a[k] for k in ("id", "name", "phase", "type", "exposure", "duration", "preds", "trade", "protection", "inspection")} for a in p["acts"]]}
             for p in projects}
    (DATA / "past_plans.json").write_text(json.dumps(plans))

    case = build_case(np.random.default_rng(seed + 1), base, suppliers, history, by_group)
    (DATA / "case_project.json").write_text(json.dumps(case, indent=1))

    acts = pd.DataFrame(act_rows)
    exposed = acts[acts.exposure != "indoor"]
    print(f"{len(proj_rows)} projects, {len(act_rows)} activities, {len(deliveries)} deliveries")
    print(f"slipped (>3 days lost): all {acts.slipped.mean():.1%}, outdoor/partial {exposed.slipped.mean():.1%}")
    print(f"late deliveries (5+ days): {dd.late.mean():.1%}")
    pr = pd.DataFrame(proj_rows)
    print(f"project delay vs plan: median {pr.delay_days.median():.0f} working days, "
          f"P90 {pr.delay_days.quantile(0.9):.0f}")
    print(f"Riverside Commons at day {CASE_STATUS_DAY}: "
          f"{sum(a['status'] == 'done' for a in case['activities'])} done, "
          f"{sum(a['status'] == 'in progress' for a in case['activities'])} in progress")
    return case


def build_case(rng, base, suppliers, history, by_group):
    """
    Riverside Commons as recorded at the end of week 28 (the site record). The
    pilot is on plan, as the report describes: small slips so far were recovered
    with Saturday work. The future is not simulated here; predicting it is the
    tool's job.
    """
    acts = [dict(a) for a in base]
    plan = cpm(acts, {a["id"]: a["duration"] for a in acts},
               waits={a["id"]: C.INSPECTION_WAIT_DEFAULT for a in acts if a["inspection"]})
    # small deviations on the site record: activity -> (start shift, finish shift) in working days
    record_shift = {"A03": (0, 2), "A04": (2, 1), "A13": (0, 1), "A14": (1, 0), "A19": (0, 1), "A20": (1, 0)}
    # the case story: suppliers chosen on purpose so the demo has late, watch and on-time items
    picks = {"Windows levels 4-6": ("worst", 0.72), "Cladding panels levels 1-3": ("middle", 1.15),
             "Cladding panels levels 4-6": ("middle", 0.85), "Elevator equipment": ("best", 1.05),
             "Roofing membrane": ("best", 1.1)}
    out_deliv = []
    for k, (material, act, lead, custom, size) in enumerate(C.DELIVERIES):
        g = C.MATERIAL_GROUP[material]
        ranked = sorted(by_group[g], key=lambda s: suppliers[s]["reliability"])
        how, ratio = picks.get(material, ("random", round(float(rng.uniform(0.9, 1.25)), 2)))
        sup = {"worst": ranked[-1], "middle": ranked[len(ranked) // 2], "best": ranked[0]}.get(how, str(rng.choice(ranked)))
        promised = max(0, plan["es"][act] - C.DELIVERY_BUFFER_DAYS)
        on_time, total = history[sup]
        d = {"id": f"D{k + 1:02d}", "material": material, "group": g, "activity": act, "custom": custom,
             "size": size, "supplier": sup, "typical_lead_days": lead, "order_lead_ratio": ratio,
             "supplier_on_time_rate": round(C.smoothed_on_time_rate(on_time, total), 4),
             "supplier_history": total, "promised_day": promised}
        if promised < CASE_STATUS_DAY:
            d.update(status="delivered", arrival_day=promised + (2 if material == "Tower crane" else 0))
        else:
            d["status"] = "pending"
        out_deliv.append(d)
    out_acts = []
    for a in acts:
        i = a["id"]
        row = {k: a[k] for k in ("id", "name", "phase", "type", "exposure", "duration", "trade", "protection", "inspection")}
        row["preds"] = a["preds"]
        row["planned_start"] = plan["es"][i]
        s0, s1 = record_shift.get(i, (0, 0))
        es, ef = plan["es"][i] + s0, plan["ef"][i] + s1
        if a["type"] != "buffer" and ef <= CASE_STATUS_DAY and (a["type"] != "milestone" or es < CASE_STATUS_DAY):
            row.update(status="done", actual_start=es, actual_finish=max(ef, es))
        elif es < CASE_STATUS_DAY and a["type"] not in ("milestone", "buffer"):
            row.update(status="in progress", actual_start=es)
        else:
            row.update(status="not started")
        out_acts.append(row)
    weather = C.simulate_weather(rng, CASE_START, CASE_STATUS_DAY)
    return {"name": "Riverside Commons", "description": "6-storey, 84-unit residential building, cast-in-place concrete (fictional pilot project)",
            "start_date": CASE_START.isoformat(), "status_day": CASE_STATUS_DAY,
            "status_date": C.wd_to_date(CASE_START, CASE_STATUS_DAY - 1).isoformat(),
            "default_forecast": CASE_FORECAST, "activities": out_acts, "deliveries": out_deliv,
            "weather_so_far": {c: int(weather[:, k].sum()) for k, c in enumerate(C.CONDITIONS)}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    generate(ap.parse_args().seed)
