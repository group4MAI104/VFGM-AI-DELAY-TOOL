"""
Checks that the browser engine (dashboard/engine.js) gives exactly the same
forecast as the Python code (forecast.py) on a set of scenarios.
Needs Node.js. Run: python check_parity.py
"""
import json
import subprocess
from pathlib import Path

import forecast as F

ROOT = Path(__file__).parent
SCENARIOS = [
    {},
    {"forecast": {"rain": 5, "heavy_rain": 1, "heat": 0, "freezing": 2, "wind": 2, "snow": 0}},
    {"forecast": {"rain": 8, "heavy_rain": 3, "heat": 0, "freezing": 4, "wind": 4, "snow": 1}, "protection": {"A23": 1, "A28": 1}},
    {"performance": {"Envelope": 1.2, "Concrete": 0.9}, "inspection_wait": 4},
    {"delivery_override": {"D08": {"extra_days": 15}, "D10": {"supplier_on_time_rate": 0.95}}},
    {"forecast": {"rain": 0, "heavy_rain": 0, "heat": 0, "freezing": 10, "wind": 10, "snow": 6}, "performance": {"Finishes": 1.3}},
]

NODE = r"""
const E = require('./dashboard/engine.js');
const D = require('./dashboard/dashboard_data.json');
const S = JSON.parse(require('fs').readFileSync(0, 'utf8'));
E.init(D.meta);
const out = S.map(sc => {
  const fc = E.forecastProject(D.projects[0], D.models, sc);
  const runs = E.simulateRange(fc);
  return {finish: fc.finish, rows: fc.rows.map(r => [r.id, r.forecast_start, r.forecast_finish, r.weather_days, r.slip_probability, r.risk, r.reasons]),
          deliveries: fc.deliveries.map(d => [d.id, d.group, d.probability, d.arrival_day, d.reasons]),
          p: [10, 50, 90].map(q => E.percentile(runs, q))};
});
console.log(JSON.stringify(out));
"""


def main():
    data = json.loads((ROOT / "dashboard" / "dashboard_data.json").read_text())
    js = json.loads(subprocess.run(["node", "-e", NODE], input=json.dumps(SCENARIOS), capture_output=True,
                                   text=True, cwd=ROOT, check=True).stdout)
    problems = 0
    for k, sc in enumerate(SCENARIOS):
        fc = F.forecast_project(data["projects"][0], data["models"], sc)
        runs = F.simulate_range(fc)
        py_rows = [[r["id"], r["forecast_start"], r["forecast_finish"], r["weather_days"], r["slip_probability"], r["risk"], r["reasons"]] for r in fc["rows"]]
        py_del = [[d["id"], d["group"], d["probability"], d["arrival_day"], d["reasons"]] for d in fc["deliveries"]]
        pp = [F.percentile(runs, q) for q in (10, 50, 90)]
        j = js[k]
        for a, b in zip(py_rows + py_del, j["rows"] + j["deliveries"]):
            for x, y in zip(a, b):
                same = abs(x - y) < 1e-9 if isinstance(x, float) and isinstance(y, (int, float)) else x == y
                if not same:
                    problems += 1
                    print(f"scenario {k}: {a[0]} differs: python {x!r} vs browser {y!r}")
        if fc["finish"] != j["finish"] or pp != j["p"]:
            problems += 1
            print(f"scenario {k}: finish/range python {fc['finish']} {pp} vs browser {j['finish']} {j['p']}")
        print(f"scenario {k}: finish day {fc['finish']} (browser {j['finish']}), range {pp} (browser {j['p']})")
    print("PARITY OK - browser and Python agree" if problems == 0 else f"{problems} differences")
    return problems


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
