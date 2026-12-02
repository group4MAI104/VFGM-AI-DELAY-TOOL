"""
Schedule forecast for the VFGM AI delay tool.

A standard critical path calculation (forward and backward pass) on working
days, plus the glue that turns model predictions into durations:

  * weather model  -> extra working days per activity (regression)
                      and slip probability with reasons (classification)
  * delivery model -> late / watch / on time per delivery (classification)
  * simulated inputs: subcontractor performance and inspection waits

The same logic is ported to dashboard/engine.js; check_parity.py proves both
give the same answers.
"""
import json
import math
from pathlib import Path

import numpy as np

import common as C

ROOT = Path(__file__).parent


# --------------------------------------------------------------------------
# Critical path method
# --------------------------------------------------------------------------
def topological(acts):
    """acts: list of dicts with 'id' and 'preds'. Returns ids in dependency order."""
    done, order = set(), []
    while len(order) < len(acts):
        progressed = False
        for a in acts:
            if a["id"] not in done and all(p in done for p in a["preds"]):
                done.add(a["id"])
                order.append(a["id"])
                progressed = True
        if not progressed:
            raise ValueError("The schedule has a dependency loop or an unknown predecessor.")
    return order


def cpm(acts, durations, earliest=None, fixed=None, waits=None):
    """
    Forward and backward pass.
      durations: id -> working days
      earliest:  id -> earliest possible start (delivery arrival, status date)
      fixed:     id -> (start, finish) for work that has already happened
      waits:     id -> extra working days before the start (inspection wait)
    Days are 0-based working-day indexes; an activity that starts on day s and
    lasts d days finishes at the end of day s + d - 1 (finish = s + d).
    """
    earliest = earliest or {}
    fixed = fixed or {}
    waits = waits or {}
    by_id = {a["id"]: a for a in acts}
    order = topological(acts)
    es, ef = {}, {}
    for i in order:
        if i in fixed:
            es[i], ef[i] = fixed[i]
            continue
        start = max([ef[p] for p in by_id[i]["preds"]], default=0) + waits.get(i, 0)
        start = max(start, earliest.get(i, 0))
        es[i] = start
        ef[i] = start + durations[i]
    end = max(ef.values())
    succ = {i: [] for i in by_id}
    for a in acts:
        for p in a["preds"]:
            succ[p].append(a["id"])
    lf, ls = {}, {}
    for i in reversed(order):
        lf[i] = min([ls[s] - waits.get(s, 0) for s in succ[i]], default=end)
        ls[i] = lf[i] - (ef[i] - es[i])
    flt = {i: ls[i] - es[i] for i in order}
    return {"es": es, "ef": ef, "ls": ls, "lf": lf, "float": flt, "finish": end,
            "critical": [i for i in order if flt[i] <= 0 and i not in fixed]}


def template_activities():
    acts = []
    for row in C.TEMPLATE:
        a = dict(zip(C.TEMPLATE_KEYS, row))
        a["preds"] = [p for p in a["predecessors"].split(";") if p]
        acts.append(a)
    return acts


# --------------------------------------------------------------------------
# Models exported to JSON (the same file the dashboard reads)
# --------------------------------------------------------------------------
def load_models(path=ROOT / "dashboard" / "dashboard_data.json"):
    return json.loads(Path(path).read_text())["models"]


def _tree_value(tree, x):
    n = 0
    while tree["left"][n] != -1:
        n = tree["left"][n] if np.float32(x[tree["feature"][n]]) <= tree["threshold"][n] else tree["right"][n]
    return tree["value"][n]


def predict_model(m, x):
    """Runs an exported model on one feature list. Returns a number (regression) or a probability."""
    if m["kind"] == "linear":
        return m["intercept"] + sum(c * v for c, v in zip(m["coef"], x))
    if m["kind"] == "logistic":
        z = m["intercept"] + sum(c * (v - mu) / sd for c, v, mu, sd in zip(m["coef"], x, m["mean"], m["scale"]))
        return 1 / (1 + math.exp(-z))
    if m["kind"] == "gb_regressor":
        return m["init"] + m["learning_rate"] * sum(_tree_value(t, x) for t in m["trees"])
    if m["kind"] == "rf_classifier":
        return sum(_tree_value(t, x) for t in m["trees"]) / len(m["trees"])
    raise ValueError(m["kind"])


def logistic_reasons(m, x, names, applies, top=3):
    """Top reasons: coefficient x standardized value, only for inputs that are true in plain terms."""
    contrib = [(c * (v - mu) / sd, f, v) for c, v, mu, sd, f in zip(m["coef"], x, m["mean"], m["scale"], m["features"])]
    contrib.sort(key=lambda t: -t[0])
    out = []
    for c, f, v in contrib:
        if c <= 0 or f not in names or not applies(f, v):
            continue
        out.append(names[f](v))
        if len(out) == top:
            break
    return out


WEATHER_REASON_TEXT = {
    "rain_days": lambda v: f"{v:.0f} rain days" if v >= 1.5 else "rain forecast",
    "heavy_rain_days": lambda v: "heavy rain",
    "freezing_days": lambda v: f"{v:.0f} freezing days" if v >= 1.5 else "freezing temperatures",
    "heat_days": lambda v: "heat above 30°C",
    "wind_days": lambda v: "high wind",
    "snow_days": lambda v: "snow",
    "exposed_rain_days": lambda v: "exposed to rain",
    "exposed_freezing_days": lambda v: "exposed to freezing",
    "exposed_wind_days": lambda v: "exposed to wind",
    "exposed_snow_days": lambda v: "exposed to snow",
    "exposed_heat_days": lambda v: "exposed to heat",
    "exposed_heavy_rain_days": lambda v: "exposed to heavy rain",
    "exposure_outdoor": lambda v: "outdoor work",
    "protection": lambda v: "no protection planned",
    "planned_duration": lambda v: f"long activity ({v:.0f} days)",
}
for _t in C.TYPE_NAMES:
    WEATHER_REASON_TEXT[f"type_{_t}"] = (lambda label: (lambda v: label))(C.TYPES[_t][6])


def weather_applies(f, v):
    if f == "protection":
        return v < 0.5
    if f == "planned_duration":
        return v >= 20
    if f.startswith("type_") or f == "exposure_outdoor":
        return v > 0.5
    return v >= 0.5


DELIVERY_REASON_TEXT = {
    "supplier_on_time_rate": lambda v: f"supplier on time {v:.0%} of the time",
    "order_lead_ratio": lambda v: f"ordered at {v:.0%} of the typical lead time",
    "custom": lambda v: "custom item",
    "few_history": lambda v: "little supplier history",
    "winter": lambda v: "winter delivery",
    "size_large": lambda v: "large order",
}


def delivery_applies(f, v):
    if f == "supplier_on_time_rate":
        return v < 0.8
    if f == "order_lead_ratio":
        return v < 1.0
    return v > 0.5


# --------------------------------------------------------------------------
# Weather counts for an activity window
# --------------------------------------------------------------------------
def expected_counts(project_start, first_day, n_days, forecast_start, forecast_counts):
    """
    Expected number of days with each condition between first_day and
    first_day + n_days - 1. Days inside the 10-day forecast window share the
    forecast counts evenly; later days use the typical weather of their month.
    """
    counts = {c: 0.0 for c in C.CONDITIONS}
    for d in range(int(first_day), int(first_day) + int(n_days)):
        if forecast_start <= d < forecast_start + C.FORECAST_DAYS:
            for c in C.CONDITIONS:
                counts[c] += forecast_counts[c] / C.FORECAST_DAYS
        else:
            p = C.daily_probabilities(C.wd_to_date(project_start, d).month)
            for c in C.CONDITIONS:
                counts[c] += p[c]
    return counts


def in_forecast_share(first_day, n_days, forecast_start):
    if n_days <= 0:
        return 0.0
    overlap = max(0, min(first_day + n_days, forecast_start + C.FORECAST_DAYS) - max(first_day, forecast_start))
    return overlap / n_days


# --------------------------------------------------------------------------
# Full project forecast (mirrors engine.js)
# --------------------------------------------------------------------------
def py_round(x):
    return int(round(x))


def forecast_project(project, models, scenario=None, passes=2):
    """
    project: dict as exported to dashboard_data.json (activities, deliveries, status).
    scenario: forecast counts, delivery overrides, subcontractor performance,
              inspection wait, protection overrides.
    Weather windows depend on start dates, so the pass is repeated (`passes`)
    with the start dates of the previous pass.
    """
    sc = scenario or {}
    start = C.date.fromisoformat(project["start_date"])
    status_day = project["status_day"]
    fc = sc.get("forecast", project["default_forecast"])
    perf = sc.get("performance", {})
    insp_wait = sc.get("inspection_wait", C.INSPECTION_WAIT_DEFAULT)
    prot_over = sc.get("protection", {})
    deliv_over = sc.get("delivery_override", {})
    acts = project["activities"]
    by_id = {a["id"]: a for a in acts}

    # deliveries
    deliv = {}
    for d in project["deliveries"]:
        out = {"id": d["id"], "material": d["material"], "activity": d["activity"], "promised_day": d["promised_day"]}
        if d["status"] == "delivered":
            out.update(group="delivered", probability=None, arrival_day=d["arrival_day"], reasons=[])
        else:
            x = d["features"][:]
            if d["id"] in deliv_over and "supplier_on_time_rate" in deliv_over[d["id"]]:
                x[C.DELIVERY_FEATURES.index("supplier_on_time_rate")] = deliv_over[d["id"]]["supplier_on_time_rate"]
            p = predict_model(models["delivery"], x)
            reasons = logistic_reasons(models["delivery_explainer"], x, DELIVERY_REASON_TEXT, delivery_applies)
            if d["id"] in deliv_over and "extra_days" in deliv_over[d["id"]]:
                extra = deliv_over[d["id"]]["extra_days"]
                group = "late" if extra >= C.LATE_THRESHOLD_DAYS else ("watch" if extra > 0 else "on time")
                arrival = d["promised_day"] + extra
                reasons = ["date entered by the PM"] + reasons[:2]
            else:
                group = "late" if p >= 0.5 else ("watch" if p >= 0.25 else "on time")
                arrival = d["promised_day"] + (models["typical_delay"][d["group"]] if group == "late" else 0)
            out.update(group=group, probability=p, arrival_day=max(arrival, status_day), reasons=reasons)
        deliv[d["id"]] = out
    earliest_deliv = {}
    for d in deliv.values():
        earliest_deliv[d["activity"]] = max(earliest_deliv.get(d["activity"], 0), d["arrival_day"])

    # first pass uses planned starts as the weather windows
    starts = {a["id"]: max(a.get("actual_start", a["planned_start"]), 0) for a in acts}
    result = None
    for _ in range(passes):
        durations, fixed, earliest, waits, info = {}, {}, {}, {}, {}
        for a in acts:
            i = a["id"]
            mult = perf.get(a["trade"], 1.0)
            if a["status"] == "done":
                fixed[i] = (a["actual_start"], a["actual_finish"])
                info[i] = {"lost": 0.0, "p": None, "reasons": [], "remaining": 0}
                continue
            if a["type"] in ("milestone", "buffer"):   # the contingency is reserve, the forecast spends it
                durations[i] = 0
                info[i] = {"lost": 0.0, "p": None, "reasons": [], "remaining": 0}
                continue
            if a["status"] == "in progress":
                remaining = max(a["duration"] - (status_day - a["actual_start"]), 1)
                first = status_day
            else:
                remaining = a["duration"]
                first = max(starts[i], status_day)
            remaining_adj = max(1, py_round(remaining * mult))
            prot = prot_over.get(i, a["protection"])
            counts = expected_counts(start, first, remaining_adj, status_day, fc)
            x = C.weather_feature_row(a["type"], a["exposure"], remaining_adj, prot, counts)
            lost = max(0.0, predict_model(models["weather_reg"], x))
            p = predict_model(models["weather_clf"], x)
            reasons = logistic_reasons(models["weather_explainer"], x, WEATHER_REASON_TEXT, weather_applies) if p >= 0.25 else []
            info[i] = {"lost": lost, "p": p, "reasons": reasons, "remaining": remaining_adj,
                       "forecast_share": in_forecast_share(first, remaining_adj, status_day)}
            dur = remaining_adj + py_round(lost)
            durations[i] = dur
            if a["status"] == "in progress":
                fixed_start = a["actual_start"]
                # in-progress work keeps its start; its finish moves with the remaining time
                fixed[i] = (fixed_start, status_day + dur)
            else:
                earliest[i] = max(status_day, earliest_deliv.get(i, 0))
                if a["inspection"]:
                    waits[i] = insp_wait
        res = cpm(acts, durations, earliest, fixed, waits)
        starts = res["es"]
        result = (res, info)
    res, info = result

    # planned schedule (baseline) for comparison
    plan = cpm(acts, {a["id"]: a["duration"] for a in acts},
               waits={a["id"]: C.INSPECTION_WAIT_DEFAULT for a in acts if a["inspection"]})

    rows = []
    for a in acts:
        i = a["id"]
        p = info[i]["p"]
        risk = "done" if a["status"] == "done" else (a["type"] if a["type"] in ("milestone", "buffer") else
               ("high" if p >= 0.5 else "watch" if p >= 0.25 else "low"))
        reasons = list(info[i]["reasons"])
        if i in res["critical"] and risk in ("high", "watch"):
            reasons.append("on the critical path")
        late_deliv = [d for d in deliv.values() if d["activity"] == i and d["group"] in ("late", "watch")]
        rows.append({
            "id": i, "name": a["name"], "phase": a["phase"], "type": a["type"], "status": a["status"],
            "trade": a["trade"], "planned_start": plan["es"][i], "planned_finish": plan["ef"][i],
            "forecast_start": res["es"][i], "forecast_finish": res["ef"][i],
            "weather_days": round(info[i]["lost"], 2), "slip_probability": p, "risk": risk,
            "reasons": reasons, "float": res["float"][i], "critical": i in res["critical"],
            "waiting_for_delivery": [d["material"] for d in late_deliv],
        })
    milestones = {m: {"planned": plan["ef"][m], "forecast": res["ef"][m]} for m in ("M1", "M2", "M3") if m in by_id}
    sim = {"acts": acts, "info": info, "earliest_deliv": earliest_deliv, "waits": waits, "status_day": status_day,
           "deliv": deliv, "deliv_over": deliv_over, "project": project, "models": models}
    return {"rows": rows, "deliveries": list(deliv.values()), "finish": res["finish"],
            "planned_finish": plan["finish"], "critical": res["critical"], "milestones": milestones, "_sim": sim}


# --------------------------------------------------------------------------
# Completion range: 500 runs with the model's own uncertainty
# --------------------------------------------------------------------------
TRADES = ["Earthworks", "Concrete", "Envelope", "MEP", "Finishes"]


class Mulberry32:
    """Tiny seeded random generator, identical in engine.js, so both give the same range."""
    def __init__(self, seed):
        self.a = seed & 0xFFFFFFFF

    def random(self):
        self.a = (self.a + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.a
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    def normal(self):
        u1 = max(self.random(), 1e-12)
        u2 = self.random()
        return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


def simulate_range(fc, runs=500, seed=2027):
    """
    Each run draws the weather days of every remaining activity from the model's
    prediction plus its typical error (the spread of the model's errors on the
    training projects), and decides each pending delivery late or on time with
    the probability the delivery model gives. Returns the finish day of each run.
    """
    s = fc["_sim"]
    acts, info, status_day = s["acts"], s["info"], s["status_day"]
    sd = s["models"]["weather_residual_sd"]
    typical = s["models"]["typical_delay"]
    rng = Mulberry32(seed)
    by_group = {d["id"]: d for d in s["project"]["deliveries"]}
    finishes = []
    for _ in range(runs):
        # project-level luck the models cannot see: how this site and these crews behave
        site = math.exp(0.3 * rng.normal())
        trade = {t: math.exp(0.06 * rng.normal()) for t in TRADES}
        earliest = {}
        for d in s["deliv"].values():
            if d["group"] == "delivered" or d["id"] in s["deliv_over"] and "extra_days" in s["deliv_over"][d["id"]]:
                arr = d["arrival_day"]
            else:
                late = rng.random() < d["probability"]
                arr = max(d["promised_day"] + (typical[by_group[d["id"]]["group"]] if late else 0), status_day)
            earliest[d["activity"]] = max(earliest.get(d["activity"], 0), arr)
        durations, fixed, est = {}, {}, {}
        for a in acts:
            i = a["id"]
            if a["status"] == "done":
                fixed[i] = (a["actual_start"], a["actual_finish"])
                continue
            if a["type"] in ("milestone", "buffer"):
                durations[i] = 0
                continue
            lost = max(0.0, info[i]["lost"] * site + sd[a["exposure"]] * rng.normal())
            dur = max(1, py_round(info[i]["remaining"] * trade.get(a["trade"], 1.0))) + py_round(lost)
            durations[i] = dur
            if a["status"] == "in progress":
                fixed[i] = (a["actual_start"], status_day + dur)
            else:
                est[i] = max(status_day, earliest.get(i, 0))
        finishes.append(cpm(acts, durations, est, fixed, s["waits"])["finish"])
    return finishes


def percentile(values, q):
    """Nearest-rank percentile (same rule in engine.js)."""
    v = sorted(values)
    return v[min(len(v) - 1, max(0, math.ceil(q / 100 * len(v)) - 1))]
