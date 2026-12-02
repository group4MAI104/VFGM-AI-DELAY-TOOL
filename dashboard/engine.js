/*
 * VFGM AI delay tool - browser engine.
 *
 * Runs the exported models and the schedule forecast in the browser, so the
 * dashboard works offline and the sliders respond instantly. This is a line-by-
 * line port of forecast.py; check_parity.py runs both on the same scenarios and
 * confirms they agree.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Engine = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  let META = null;

  function init(meta) { META = meta; }

  // ------------------------------------------------------------------ calendar
  function parseDate(s) { const [y, m, d] = s.split("-").map(Number); return new Date(Date.UTC(y, m - 1, d)); }
  function isoDate(d) { return d.toISOString().slice(0, 10); }
  function addDays(d, n) { return new Date(d.getTime() + n * 86400000); }
  function wdToDate(start, i) {               // start is a Monday
    const weeks = Math.floor(i / 5), d = i - weeks * 5;
    return addDays(start, weeks * 7 + d);
  }
  function dateToWd(start, d) {
    while (d.getUTCDay() === 0 || d.getUTCDay() === 6) d = addDays(d, 1);
    const delta = Math.round((d - start) / 86400000);
    const weeks = Math.floor(delta / 7), rem = delta - weeks * 7;
    return weeks * 5 + Math.min(rem, 5);
  }
  function mondayOf(d) { const wd = (d.getUTCDay() + 6) % 7; return addDays(d, -wd); }

  // ------------------------------------------------------------------ helpers
  function pyRound(x) {                       // Python's round(): halves go to the even number
    const f = Math.floor(x), diff = x - f;
    if (diff > 0.5) return f + 1;
    if (diff < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }
  function sum(arr) { let s = 0; for (const v of arr) s += v; return s; }

  function dailyProbabilities(month) {
    const m = month - 1, C = META.climate;
    return { rain: C.rain[m], heavy_rain: C.rain[m] * C.heavy_rain[m], heat: C.heat[m],
             freezing: C.freezing[m], wind: C.wind[m], snow: C.snow[m] };
  }

  function guessType(name) {
    const n = name.toLowerCase();
    for (const [t, words] of META.type_keywords) if (words.some(w => n.includes(w))) return t;
    return "interior";
  }

  // ------------------------------------------------------------------ features
  function weatherFeatureRow(type, exposure, duration, protection, counts) {
    const w = META.exposure_weight[exposure];
    const row = { planned_duration: duration, protection: protection,
                  exposure_outdoor: exposure === "outdoor" ? 1 : 0, exposure_partial: exposure === "partial" ? 1 : 0 };
    for (const c of META.conditions) { row[c + "_days"] = counts[c]; row["exposed_" + c + "_days"] = counts[c] * w; }
    for (const t of META.type_names) row["type_" + t] = type === t ? 1 : 0;
    return META.weather_features.map(f => row[f]);
  }

  function deliveryFeatureRow(group, custom, onTimeRate, nHistory, ratio, month, size) {
    const row = { custom: custom, supplier_on_time_rate: onTimeRate, few_history: nHistory < 3 ? 1 : 0,
                  order_lead_ratio: ratio, winter: [12, 1, 2].includes(month) ? 1 : 0,
                  size_large: size === "large" ? 1 : 0, size_small: size === "small" ? 1 : 0 };
    for (const g of META.material_groups) row["group_" + g] = group === g ? 1 : 0;
    return META.delivery_features.map(f => row[f]);
  }

  // ------------------------------------------------------------------ models
  function treeValue(t, x) {
    let n = 0;
    while (t.left[n] !== -1) n = Math.fround(x[t.feature[n]]) <= t.threshold[n] ? t.left[n] : t.right[n];
    return t.value[n];
  }
  function predict(m, x) {
    if (m.kind === "linear") { let s = 0; for (let i = 0; i < m.coef.length; i++) s += m.coef[i] * x[i]; return m.intercept + s; }
    if (m.kind === "logistic") {
      let s = 0;
      for (let i = 0; i < m.coef.length; i++) s += m.coef[i] * (x[i] - m.mean[i]) / m.scale[i];
      return 1 / (1 + Math.exp(-(m.intercept + s)));
    }
    if (m.kind === "gb_regressor") { let s = 0; for (const t of m.trees) s += treeValue(t, x); return m.init + m.learning_rate * s; }
    if (m.kind === "rf_classifier") { let s = 0; for (const t of m.trees) s += treeValue(t, x); return s / m.trees.length; }
    throw new Error(m.kind);
  }

  function reasons(m, x, names, applies, top = 3) {
    const contrib = m.coef.map((c, i) => [c * (x[i] - m.mean[i]) / m.scale[i], m.features[i], x[i]]);
    contrib.sort((a, b) => b[0] - a[0]);
    const out = [];
    for (const [c, f, v] of contrib) {
      if (c <= 0 || !(f in names) || !applies(f, v)) continue;
      out.push(names[f](v));
      if (out.length === top) break;
    }
    return out;
  }

  const pct = v => (v * 100).toFixed(0) + "%";
  function weatherNames() {
    const n = {
      rain_days: v => v >= 1.5 ? `${v.toFixed(0)} rain days` : "rain forecast",
      heavy_rain_days: () => "heavy rain",
      freezing_days: v => v >= 1.5 ? `${v.toFixed(0)} freezing days` : "freezing temperatures",
      heat_days: () => "heat above 30°C",
      wind_days: () => "high wind",
      snow_days: () => "snow",
      exposed_rain_days: () => "exposed to rain",
      exposed_freezing_days: () => "exposed to freezing",
      exposed_wind_days: () => "exposed to wind",
      exposed_snow_days: () => "exposed to snow",
      exposed_heat_days: () => "exposed to heat",
      exposed_heavy_rain_days: () => "exposed to heavy rain",
      exposure_outdoor: () => "outdoor work",
      protection: () => "no protection planned",
      planned_duration: v => `long activity (${v.toFixed(0)} days)`,
    };
    for (const t of META.type_names) n["type_" + t] = () => META.type_labels[t];
    return n;
  }
  function weatherApplies(f, v) {
    if (f === "protection") return v < 0.5;
    if (f === "planned_duration") return v >= 20;
    if (f.startsWith("type_") || f === "exposure_outdoor") return v > 0.5;
    return v >= 0.5;
  }
  const DELIVERY_NAMES = {
    supplier_on_time_rate: v => `supplier on time ${pct(v)} of the time`,
    order_lead_ratio: v => `ordered at ${pct(v)} of the typical lead time`,
    custom: () => "custom item",
    few_history: () => "little supplier history",
    winter: () => "winter delivery",
    size_large: () => "large order",
  };
  function deliveryApplies(f, v) {
    if (f === "supplier_on_time_rate") return v < 0.8;
    if (f === "order_lead_ratio") return v < 1.0;
    return v > 0.5;
  }

  // ------------------------------------------------------------------ critical path
  function topological(acts) {
    const done = new Set(), order = [];
    while (order.length < acts.length) {
      let progressed = false;
      for (const a of acts) {
        if (!done.has(a.id) && a.preds.every(p => done.has(p))) { done.add(a.id); order.push(a.id); progressed = true; }
      }
      if (!progressed) throw new Error("The schedule has a dependency loop or an unknown predecessor.");
    }
    return order;
  }

  function cpm(acts, durations, earliest = {}, fixed = {}, waits = {}) {
    const byId = Object.fromEntries(acts.map(a => [a.id, a]));
    const order = topological(acts);
    const es = {}, ef = {};
    for (const i of order) {
      if (i in fixed) { es[i] = fixed[i][0]; ef[i] = fixed[i][1]; continue; }
      let start = Math.max(0, ...byId[i].preds.map(p => ef[p])) + (waits[i] || 0);
      if (byId[i].preds.length === 0) start = 0 + (waits[i] || 0);
      start = Math.max(start, earliest[i] || 0);
      es[i] = start; ef[i] = start + durations[i];
    }
    const end = Math.max(...Object.values(ef));
    const succ = Object.fromEntries(acts.map(a => [a.id, []]));
    for (const a of acts) for (const p of a.preds) succ[p].push(a.id);
    const lf = {}, ls = {}, flt = {};
    for (const i of [...order].reverse()) {
      lf[i] = succ[i].length ? Math.min(...succ[i].map(s => ls[s] - (waits[s] || 0))) : end;
      ls[i] = lf[i] - (ef[i] - es[i]);
    }
    for (const i of order) flt[i] = ls[i] - es[i];
    return { es, ef, ls, lf, float: flt, finish: end, critical: order.filter(i => flt[i] <= 0 && !(i in fixed)) };
  }

  // ------------------------------------------------------------------ weather windows
  function expectedCounts(start, first, n, fStart, fc) {
    const counts = {};
    for (const c of META.conditions) counts[c] = 0;
    const F = META.constants.forecast_days;
    for (let d = first; d < first + n; d++) {
      if (fStart <= d && d < fStart + F) { for (const c of META.conditions) counts[c] += fc[c] / F; }
      else {
        const p = dailyProbabilities(wdToDate(start, d).getUTCMonth() + 1);
        for (const c of META.conditions) counts[c] += p[c];
      }
    }
    return counts;
  }
  function inForecastShare(first, n, fStart) {
    if (n <= 0) return 0;
    const F = META.constants.forecast_days;
    return Math.max(0, Math.min(first + n, fStart + F) - Math.max(first, fStart)) / n;
  }

  // ------------------------------------------------------------------ forecast
  function forecastProject(project, models, sc = {}, passes = 2) {
    const K = META.constants;
    const start = parseDate(project.start_date);
    const status = project.status_day;
    const fc = sc.forecast || project.default_forecast;
    const perf = sc.performance || {};
    const inspWait = sc.inspection_wait === undefined ? K.inspection_wait : sc.inspection_wait;
    const protOver = sc.protection || {};
    const delivOver = sc.delivery_override || {};
    const acts = project.activities;
    const byId = Object.fromEntries(acts.map(a => [a.id, a]));
    const wNames = weatherNames();

    const deliv = {};
    for (const d of project.deliveries) {
      const out = { id: d.id, material: d.material, activity: d.activity, promised_day: d.promised_day };
      if (d.status === "delivered") Object.assign(out, { group: "delivered", probability: null, arrival_day: d.arrival_day, reasons: [] });
      else {
        const x = d.features.slice();
        const ov = delivOver[d.id] || {};
        if ("supplier_on_time_rate" in ov) x[META.delivery_features.indexOf("supplier_on_time_rate")] = ov.supplier_on_time_rate;
        const p = predict(models.delivery, x);
        let rs = reasons(models.delivery_explainer, x, DELIVERY_NAMES, deliveryApplies);
        let group, arrival;
        if ("extra_days" in ov) {
          const extra = ov.extra_days;
          group = extra >= K.late_threshold ? "late" : (extra > 0 ? "watch" : "on time");
          arrival = d.promised_day + extra;
          rs = ["date entered by the PM"].concat(rs.slice(0, 2));
        } else {
          group = p >= 0.5 ? "late" : (p >= 0.25 ? "watch" : "on time");
          arrival = d.promised_day + (group === "late" ? models.typical_delay[d.group] : 0);
        }
        Object.assign(out, { group, probability: p, arrival_day: Math.max(arrival, status), reasons: rs });
      }
      deliv[d.id] = out;
    }
    const earliestDeliv = {};
    for (const d of Object.values(deliv)) earliestDeliv[d.activity] = Math.max(earliestDeliv[d.activity] || 0, d.arrival_day);

    let starts = {};
    for (const a of acts) starts[a.id] = Math.max(a.actual_start !== undefined && a.actual_start !== null ? a.actual_start : a.planned_start, 0);
    let res = null, info = null, waits = null;
    for (let pass = 0; pass < passes; pass++) {
      const durations = {}, fixed = {}, earliest = {};
      waits = {}; info = {};
      for (const a of acts) {
        const i = a.id, mult = perf[a.trade] === undefined ? 1.0 : perf[a.trade];
        if (a.status === "done") { fixed[i] = [a.actual_start, a.actual_finish]; info[i] = { lost: 0, p: null, reasons: [], remaining: 0 }; continue; }
        if (a.type === "milestone" || a.type === "buffer") { durations[i] = 0; info[i] = { lost: 0, p: null, reasons: [], remaining: 0 }; continue; }
        let remaining, first;
        if (a.status === "in progress") { remaining = Math.max(a.duration - (status - a.actual_start), 1); first = status; }
        else { remaining = a.duration; first = Math.max(starts[i], status); }
        const remAdj = Math.max(1, pyRound(remaining * mult));
        const prot = i in protOver ? protOver[i] : a.protection;
        const counts = expectedCounts(start, first, remAdj, status, fc);
        const x = weatherFeatureRow(a.type, a.exposure, remAdj, prot, counts);
        const lost = Math.max(0, predict(models.weather_reg, x));
        const p = predict(models.weather_clf, x);
        const rs = p >= 0.25 ? reasons(models.weather_explainer, x, wNames, weatherApplies) : [];
        info[i] = { lost, p, reasons: rs, remaining: remAdj, forecast_share: inForecastShare(first, remAdj, status) };
        const dur = remAdj + pyRound(lost);
        durations[i] = dur;
        if (a.status === "in progress") fixed[i] = [a.actual_start, status + dur];
        else { earliest[i] = Math.max(status, earliestDeliv[i] || 0); if (a.inspection) waits[i] = inspWait; }
      }
      res = cpm(acts, durations, earliest, fixed, waits);
      starts = res.es;
    }
    const planWaits = {};
    for (const a of acts) if (a.inspection) planWaits[a.id] = K.inspection_wait;
    const plan = cpm(acts, Object.fromEntries(acts.map(a => [a.id, a.duration])), {}, {}, planWaits);
    const crit = new Set(res.critical);
    const rows = acts.map(a => {
      const i = a.id, p = info[i].p;
      const risk = a.status === "done" ? "done" : ((a.type === "milestone" || a.type === "buffer") ? a.type :
        (p >= 0.5 ? "high" : p >= 0.25 ? "watch" : "low"));
      const rs = info[i].reasons.slice();
      if (crit.has(i) && (risk === "high" || risk === "watch")) rs.push("on the critical path");
      const lateD = Object.values(deliv).filter(d => d.activity === i && (d.group === "late" || d.group === "watch"));
      return { id: i, name: a.name, phase: a.phase, type: a.type, status: a.status, trade: a.trade,
               planned_start: plan.es[i], planned_finish: plan.ef[i], forecast_start: res.es[i], forecast_finish: res.ef[i],
               weather_days: Math.round(info[i].lost * 100) / 100, slip_probability: p, risk, reasons: rs,
               float: res.float[i], critical: crit.has(i), waiting_for_delivery: lateD.map(d => d.material),
               forecast_share: info[i].forecast_share || 0, protection: i in protOver ? protOver[i] : a.protection,
               exposure: a.exposure };
    });
    const milestones = {};
    for (const a of acts) if (a.type === "milestone") milestones[a.id] = { name: a.name, planned: plan.ef[a.id], forecast: res.ef[a.id] };
    return { rows, deliveries: Object.values(deliv), finish: res.finish, planned_finish: plan.finish, critical: res.critical,
             milestones, _sim: { acts, info, waits, status, deliv, delivOver, project, models } };
  }

  // ------------------------------------------------------------------ completion range
  function mulberry32(seed) {
    let a = seed >>> 0;
    const random = () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
      t = (t ^ ((t + (Math.imul(t ^ (t >>> 7), t | 61) >>> 0)) >>> 0)) >>> 0;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const normal = () => {
      const u1 = Math.max(random(), 1e-12), u2 = random();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
    return { random, normal };
  }
  const TRADES = ["Earthworks", "Concrete", "Envelope", "MEP", "Finishes"];

  function simulateRange(fc, runs = 500, seed = 2027) {
    const s = fc._sim, sd = s.models.weather_residual_sd, typical = s.models.typical_delay;
    const rng = mulberry32(seed);
    const groupOf = Object.fromEntries(s.project.deliveries.map(d => [d.id, d.group]));
    const out = [];
    for (let r = 0; r < runs; r++) {
      const site = Math.exp(0.3 * rng.normal());
      const trade = {};
      for (const t of TRADES) trade[t] = Math.exp(0.06 * rng.normal());
      const earliest = {};
      for (const d of Object.values(s.deliv)) {
        let arr;
        if (d.group === "delivered" || (s.delivOver[d.id] && "extra_days" in s.delivOver[d.id])) arr = d.arrival_day;
        else {
          const late = rng.random() < d.probability;
          arr = Math.max(d.promised_day + (late ? typical[groupOf[d.id]] : 0), s.status);
        }
        earliest[d.activity] = Math.max(earliest[d.activity] || 0, arr);
      }
      const durations = {}, fixed = {}, est = {};
      for (const a of s.acts) {
        const i = a.id;
        if (a.status === "done") { fixed[i] = [a.actual_start, a.actual_finish]; continue; }
        if (a.type === "milestone" || a.type === "buffer") { durations[i] = 0; continue; }
        const lost = Math.max(0, s.info[i].lost * site + sd[a.exposure] * rng.normal());
        const tm = trade[a.trade] === undefined ? 1.0 : trade[a.trade];
        const dur = Math.max(1, pyRound(s.info[i].remaining * tm)) + pyRound(lost);
        durations[i] = dur;
        if (a.status === "in progress") fixed[i] = [a.actual_start, s.status + dur];
        else est[i] = Math.max(s.status, earliest[i] || 0);
      }
      out.push(cpm(s.acts, durations, est, fixed, s.waits).finish);
    }
    return out;
  }
  function percentile(values, q) {
    const v = values.slice().sort((a, b) => a - b);
    return v[Math.min(v.length - 1, Math.max(0, Math.ceil(q / 100 * v.length) - 1))];
  }

  // ------------------------------------------------------------------ uploaded projects
  function parseCSV(text) {
    const rows = []; let row = [], cell = "", q = false;
    text = text.replace(/^﻿/, "");
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (q) {
        if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
        else if (ch === '"') q = false;
        else cell += ch;
      } else if (ch === '"') q = true;
      else if (ch === ",") { row.push(cell); cell = ""; }
      else if (ch === "\n" || ch === "\r") {
        if (ch === "\r" && text[i + 1] === "\n") i++;
        row.push(cell); cell = "";
        if (row.some(c => c.trim() !== "")) rows.push(row);
        row = [];
      } else cell += ch;
    }
    row.push(cell);
    if (row.some(c => c.trim() !== "")) rows.push(row);
    if (!rows.length) return [];
    const head = rows[0].map(h => h.trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, ""));
    return rows.slice(1).map(r => Object.fromEntries(head.map((h, k) => [h, (r[k] || "").trim()])));
  }

  const ALIASES = {
    id: ["id", "task_id", "activity_id", "wbs", "unique_id"],
    name: ["name", "task", "task_name", "activity", "activity_name", "description"],
    duration: ["duration_days", "duration", "working_days", "days"],
    predecessors: ["predecessors", "predecessor", "depends_on", "after"],
    type: ["type", "activity_type", "work_type"],
    exposure: ["exposure", "outdoor"],
    trade: ["trade", "subcontractor", "crew"],
    protection: ["protection", "protected"],
    inspection: ["inspection", "needs_inspection"],
    status: ["status", "state"],
    percent: ["percent_complete", "complete", "progress"],
    actual_start: ["actual_start", "started"],
    actual_finish: ["actual_finish", "finished"],
    phase: ["phase", "group", "section"],
  };
  function pick(row, key) { for (const k of ALIASES[key]) if (row[k] !== undefined && row[k] !== "") return row[k]; return ""; }
  function truthy(v) { return ["1", "yes", "y", "true", "x"].includes(String(v).toLowerCase()); }

  /*
   * Builds a project from a schedule CSV (one row per activity) and an optional
   * deliveries CSV. Missing activity types are guessed from the names; missing
   * statuses come from the plan and the status date.
   */
  function projectFromCSV(info, scheduleText, deliveriesText) {
    const warnings = [];
    const rows = parseCSV(scheduleText);
    if (!rows.length) throw new Error("The schedule file has no rows.");
    const start = mondayOf(parseDate(info.start_date));
    const statusDay = Math.max(0, dateToWd(start, addDays(parseDate(info.status_date), 1)));
    const acts = [];
    const seen = new Set();
    rows.forEach((r, k) => {
      const id = pick(r, "id") || `T${k + 1}`;
      const name = pick(r, "name") || id;
      if (seen.has(id)) throw new Error(`Activity id "${id}" appears twice.`);
      seen.add(id);
      const dur = parseFloat(String(pick(r, "duration")).replace(/[^0-9.]/g, ""));
      let type = (pick(r, "type") || "").toLowerCase().replace(/[ -]+/g, "_");
      const isMilestone = type === "milestone" || dur === 0 || /milestone|complete$|completion/i.test(name) && !(dur > 0);
      if (isMilestone) type = "milestone";
      else if (!(type in META.types)) {
        if (type) warnings.push(`"${name}": unknown type "${type}", guessed from the name.`);
        type = guessType(name);
      }
      let exposure = (pick(r, "exposure") || "").toLowerCase();
      if (exposure === "yes" || exposure === "1") exposure = "outdoor";
      if (!(exposure in META.exposure_weight)) exposure = META.default_exposure[type];
      const preds = (pick(r, "predecessors") || "").split(/[;,|]/).map(s => s.trim().replace(/(FS|SS|FF)?([+-]\d+.*)?$/i, "")).filter(Boolean);
      acts.push({ id, name, phase: pick(r, "phase") || "Schedule", type, exposure,
                  duration: isMilestone ? 0 : Math.max(1, Math.round(dur || 1)), preds,
                  trade: pick(r, "trade") || "General", protection: truthy(pick(r, "protection")) ? 1 : 0,
                  inspection: truthy(pick(r, "inspection")) ? 1 : 0,
                  _status: pick(r, "status").toLowerCase(), _percent: parseFloat(pick(r, "percent")) || 0,
                  _as: pick(r, "actual_start"), _af: pick(r, "actual_finish") });
    });
    for (const a of acts) for (const p of a.preds) if (!seen.has(p)) throw new Error(`"${a.name}" depends on "${p}", which is not in the file.`);
    const planWaits = {};
    for (const a of acts) if (a.inspection) planWaits[a.id] = META.constants.inspection_wait;
    const plan = cpm(acts, Object.fromEntries(acts.map(a => [a.id, a.duration])), {}, {}, planWaits);
    let guessed = 0;
    for (const a of acts) {
      a.planned_start = plan.es[a.id];
      let st = a._status;
      if (st.startsWith("done") || st.startsWith("complete") || a._percent >= 100) st = "done";
      else if (st.startsWith("in") || st.startsWith("started") || a._percent > 0) st = "in progress";
      else if (st.startsWith("not")) st = "not started";
      else { st = plan.ef[a.id] <= statusDay ? "done" : plan.es[a.id] < statusDay ? "in progress" : "not started"; guessed++; }
      if (a.type === "milestone" && st === "in progress") st = "not started";
      a.status = st;
      if (st !== "not started") {
        a.actual_start = a._as ? dateToWd(start, parseDate(a._as)) : plan.es[a.id];
        if (st === "done") a.actual_finish = a._af ? dateToWd(start, parseDate(a._af)) + 1 : Math.max(plan.ef[a.id], a.actual_start);
        if (st === "done" && a.actual_finish > statusDay) a.actual_finish = statusDay;
        if (a.actual_start >= statusDay) { a.actual_start = statusDay - 1; }
      }
      delete a._status; delete a._percent; delete a._as; delete a._af;
    }
    // keep the record consistent: work cannot be done before the work it depends on
    const byId = Object.fromEntries(acts.map(a => [a.id, a]));
    let fixedCount = 0;
    for (const i of topological(acts)) {
      const a = byId[i];
      if (a.status === "not started") continue;
      const preds = a.preds.map(p => byId[p]);
      const blocked = preds.some(p => p.status === "not started" && p.type !== "buffer");
      const open = preds.some(p => p.status === "in progress");
      if (blocked || (a.status === "done" && open)) {
        fixedCount++;
        if (blocked || a.type === "milestone") { a.status = "not started"; delete a.actual_start; delete a.actual_finish; }
        else { a.status = "in progress"; delete a.actual_finish; }
      }
    }
    if (fixedCount) warnings.push(`${fixedCount} activities were marked done or started before the work they depend on; their status was adjusted.`);
    if (guessed) warnings.push(`${guessed} activities had no status; it was taken from the plan and the status date.`);
    // done work cannot start after unfinished predecessors finish - keep the record consistent
    const deliveries = [];
    if (deliveriesText && deliveriesText.trim()) {
      parseCSV(deliveriesText).forEach((r, k) => {
        const act = r.activity_id || r.activity || r.needed_for;
        if (!seen.has(act)) { warnings.push(`Delivery "${r.material}" skipped: activity "${act}" not found.`); return; }
        const group = META.material_groups.includes((r.material_group || "").toLowerCase()) ? r.material_group.toLowerCase() : guessGroup(r.material || "");
        const promised = Math.max(0, plan.es[act] - META.constants.delivery_buffer);
        const rate = r.supplier_on_time_rate ? parseFloat(r.supplier_on_time_rate) : 0.8;
        const nHist = r.supplier_deliveries ? parseInt(r.supplier_deliveries) : 0;
        const ratio = r.order_lead_ratio ? parseFloat(r.order_lead_ratio) : 1.0;
        const size = ["small", "medium", "large"].includes((r.size || "").toLowerCase()) ? r.size.toLowerCase() : "medium";
        const custom = truthy(r.custom) ? 1 : 0;
        const month = wdToDate(start, promised).getUTCMonth() + 1;
        const d = { id: r.id || `D${k + 1}`, material: r.material || `Delivery ${k + 1}`, group, activity: act, custom, size,
                    supplier: r.supplier || "", supplier_on_time_rate: rate, supplier_history: nHist, order_lead_ratio: ratio,
                    promised_day: promised, features: deliveryFeatureRow(group, custom, rate > 1 ? rate / 100 : rate, nHist, ratio, month, size) };
        const delivered = (r.status || "").toLowerCase().startsWith("deliver") || (!r.status && promised < statusDay);
        if (delivered) { d.status = "delivered"; d.arrival_day = promised; } else d.status = "pending";
        deliveries.push(d);
      });
    }
    // two-week forecast defaults to the typical weather for the month of the status date
    const p = dailyProbabilities(wdToDate(start, statusDay).getUTCMonth() + 1);
    const def = {};
    for (const c of META.conditions) def[c] = Math.round(p[c] * META.constants.forecast_days);
    return { project: { name: info.name || "Uploaded project", description: info.description || "Uploaded schedule",
                        start_date: isoDate(start), status_day: statusDay, status_date: info.status_date,
                        default_forecast: def, activities: acts, deliveries, uploaded: true }, warnings };
  }
  function guessGroup(material) {
    const m = material.toLowerCase();
    const map = [["rebar", "rebar"], ["window", "windows"], ["glazing", "windows"], ["cladding", "cladding"], ["panel", "cladding"],
                 ["membrane", "membrane"], ["roof", "membrane"], ["elevator", "elevator"], ["switchgear", "electrical"],
                 ["electrical", "electrical"], ["duct", "mechanical"], ["mechanical", "mechanical"], ["hvac", "mechanical"],
                 ["rail", "metalwork"], ["steel", "metalwork"], ["crane", "equipment"], ["formwork", "equipment"]];
    for (const [k, g] of map) if (m.includes(k)) return g;
    return "interior";
  }

  return { init, parseDate, isoDate, wdToDate, dateToWd, pyRound, predict, cpm, forecastProject, simulateRange,
           percentile, parseCSV, projectFromCSV, weatherFeatureRow, deliveryFeatureRow, dailyProbabilities, guessType };
});
