"""
Shared definitions for the VFGM AI delay tool (MAI 104, Group 4).

Everything the generator, the models, the forecast and the dashboard export
must agree on lives here: the schedule template, the activity types and their
weather sensitivity, the climate profile, the working-day calendar and the
model features. Change an assumption here and re-run the pipeline.
"""
from datetime import date, timedelta

import numpy as np

# --------------------------------------------------------------------------
# Weather conditions and the synthetic climate (a cold climate with warm summers)
# --------------------------------------------------------------------------
CONDITIONS = ["rain", "heavy_rain", "heat", "freezing", "wind", "snow"]

# Chance per working day, by month (Jan..Dec). Heavy rain is a share of rain days.
CLIMATE = {
    "rain":       [0.18, 0.16, 0.22, 0.30, 0.32, 0.30, 0.28, 0.26, 0.28, 0.30, 0.30, 0.22],
    "heavy_rain": [0.10, 0.10, 0.15, 0.20, 0.25, 0.30, 0.30, 0.30, 0.25, 0.20, 0.15, 0.10],
    "heat":       [0.00, 0.00, 0.00, 0.00, 0.03, 0.12, 0.25, 0.20, 0.06, 0.00, 0.00, 0.00],
    "freezing":   [0.85, 0.80, 0.60, 0.20, 0.02, 0.00, 0.00, 0.00, 0.00, 0.10, 0.40, 0.75],
    "wind":       [0.18, 0.16, 0.18, 0.15, 0.10, 0.08, 0.06, 0.06, 0.08, 0.12, 0.16, 0.18],
    "snow":       [0.30, 0.26, 0.16, 0.04, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.08, 0.24],
}


def daily_probabilities(month):
    """Unconditional chance of each condition on a working day of this month (1..12)."""
    m = month - 1
    return {
        "rain": CLIMATE["rain"][m],
        "heavy_rain": CLIMATE["rain"][m] * CLIMATE["heavy_rain"][m],
        "heat": CLIMATE["heat"][m],
        "freezing": CLIMATE["freezing"][m],
        "wind": CLIMATE["wind"][m],
        "snow": CLIMATE["snow"][m],
    }


def simulate_weather(rng, start, n_days):
    """One row per working day: 0/1 for each condition."""
    out = np.zeros((n_days, len(CONDITIONS)), dtype=int)
    for i in range(n_days):
        p = daily_probabilities(wd_to_date(start, i).month)
        rain = rng.random() < p["rain"]
        heavy = rain and rng.random() < CLIMATE["heavy_rain"][wd_to_date(start, i).month - 1]
        freezing = rng.random() < p["freezing"]
        snow = rng.random() < p["snow"]
        out[i] = [rain, heavy, rng.random() < p["heat"], freezing, rng.random() < p["wind"], snow]
    return out


# --------------------------------------------------------------------------
# Working-day calendar (Monday to Friday; holidays ignored)
# --------------------------------------------------------------------------
def wd_to_date(start, i):
    """Date of working day i (0-based) of a project that starts on `start` (a Monday)."""
    weeks, d = divmod(int(i), 5)
    return start + timedelta(days=weeks * 7 + d)


def date_to_wd(start, d):
    """Working-day index of a date (weekends roll forward to Monday)."""
    while d.weekday() >= 5:
        d = d + timedelta(days=1)
    delta = (d - start).days
    weeks, rem = divmod(delta, 7)
    return weeks * 5 + min(rem, 5)


# --------------------------------------------------------------------------
# Activity types: weather sensitivity (share of a day lost per condition day)
# --------------------------------------------------------------------------
TYPES = {
    #                rain  heavy  heat  freeze wind  snow   label
    "earthwork":    (0.35, 0.60, 0.10, 0.25, 0.00, 0.50, "earthwork"),
    "concrete_pour": (0.45, 0.80, 0.30, 0.35, 0.10, 0.60, "concrete pour"),
    "formwork":     (0.25, 0.40, 0.15, 0.20, 0.30, 0.40, "formwork and rebar"),
    "crane_lift":   (0.10, 0.30, 0.05, 0.05, 0.80, 0.30, "crane lift"),
    "roofing":      (0.60, 0.80, 0.25, 0.40, 0.40, 0.70, "roofing"),
    "windows":      (0.20, 0.40, 0.10, 0.15, 0.35, 0.30, "window installation"),
    "cladding":     (0.30, 0.50, 0.15, 0.30, 0.45, 0.50, "cladding"),
    "waterproofing": (0.60, 0.80, 0.10, 0.50, 0.10, 0.70, "waterproofing"),
    "site_works":   (0.40, 0.60, 0.20, 0.35, 0.05, 0.60, "site works"),
    "mep":          (0.02, 0.05, 0.03, 0.05, 0.00, 0.03, "MEP rough-in"),
    "interior":     (0.01, 0.02, 0.03, 0.03, 0.00, 0.02, "interior work"),
    "commissioning": (0.00, 0.00, 0.01, 0.00, 0.00, 0.00, "commissioning"),
    "milestone":    (0.00, 0.00, 0.00, 0.00, 0.00, 0.00, "milestone"),
    "buffer":       (0.00, 0.00, 0.00, 0.00, 0.00, 0.00, "schedule contingency"),
}
TYPE_NAMES = [t for t in TYPES if t not in ("milestone", "buffer")]
EXPOSURE_WEIGHT = {"outdoor": 1.0, "partial": 0.5, "indoor": 0.1}
PROTECTION_FACTOR = {"rain": 0.5, "heavy_rain": 0.6, "heat": 0.7, "freezing": 0.4, "wind": 1.0, "snow": 0.5}

# Keywords used to guess a type from an activity name in uploaded schedules
TYPE_KEYWORDS = [
    ("buffer", ["contingency", "buffer"]),
    ("waterproofing", ["waterproof", "membrane", "damp"]),
    ("concrete_pour", ["pour", "slab", "footing", "foundation wall", "concrete"]),
    ("earthwork", ["excavat", "shoring", "backfill", "grading", "earth", "site prep", "mobiliz"]),
    ("formwork", ["formwork", "rebar", "column", "frame", "framing", "steel erection"]),
    ("crane_lift", ["crane", "rooftop", "hoist", "lift"]),
    ("roofing", ["roof"]),
    ("windows", ["window", "glazing", "curtain wall"]),
    ("cladding", ["cladding", "facade", "brick", "siding", "masonry"]),
    ("site_works", ["landscap", "paving", "site works", "sidewalk", "parking lot"]),
    ("mep", ["mep", "mechanical", "electrical", "plumbing", "duct", "hvac", "elevator", "switchgear", "sprinkler"]),
    ("commissioning", ["commission", "testing", "handover", "inspection", "occupancy"]),
    ("interior", ["drywall", "floor", "paint", "finish", "kitchen", "millwork", "interior", "door", "ceiling"]),
]


def guess_type(name):
    n = name.lower()
    for t, words in TYPE_KEYWORDS:
        if any(w in n for w in words):
            return t
    return "interior"


DEFAULT_EXPOSURE = {
    "earthwork": "outdoor", "concrete_pour": "outdoor", "formwork": "outdoor", "crane_lift": "outdoor",
    "roofing": "outdoor", "windows": "partial", "cladding": "outdoor", "waterproofing": "outdoor",
    "site_works": "outdoor", "mep": "indoor", "interior": "indoor", "commissioning": "indoor",
    "milestone": "indoor",
    "buffer": "indoor",
}


def daily_loss(cond_row, act_type, exposure, protection):
    """Share of one working day lost to the weather on that day."""
    sens = TYPES[act_type]
    w = EXPOSURE_WEIGHT[exposure]
    loss = 0.0
    for k, c in enumerate(CONDITIONS):
        if cond_row[k]:
            s = sens[k] * w
            if protection:
                s *= PROTECTION_FACTOR[c]
            loss += s
    return min(loss, 1.0)


# --------------------------------------------------------------------------
# Schedule template: a six-storey cast-in-place concrete residential building
#   id, name, phase, type, exposure, duration (working days), predecessors,
#   trade (subcontractor), protection planned, needs an inspection before it starts
# --------------------------------------------------------------------------
TEMPLATE = [
    ("A01", "Mobilization and site fencing", "Site preparation", "earthwork", "outdoor", 5, "", "Earthworks", 0, 0),
    ("A02", "Shoring", "Site preparation", "earthwork", "outdoor", 8, "A01", "Earthworks", 0, 0),
    ("A03", "Excavation", "Site preparation", "earthwork", "outdoor", 15, "A02", "Earthworks", 0, 0),
    ("A04", "Footings", "Foundations", "concrete_pour", "outdoor", 10, "A03", "Concrete", 0, 1),
    ("A05", "Foundation walls", "Foundations", "concrete_pour", "outdoor", 12, "A04", "Concrete", 0, 1),
    ("A06", "Foundation waterproofing", "Foundations", "waterproofing", "outdoor", 5, "A05", "Envelope", 0, 0),
    ("A07", "Backfill", "Foundations", "earthwork", "outdoor", 5, "A06", "Earthworks", 0, 0),
    ("A08", "Parking slab pour", "Foundations", "concrete_pour", "outdoor", 5, "A05", "Concrete", 0, 1),
    ("A09", "Tower crane erection", "Superstructure", "crane_lift", "outdoor", 3, "A08", "Concrete", 0, 0),
    ("A10", "Ground floor slab pour", "Superstructure", "concrete_pour", "outdoor", 5, "A09;A07", "Concrete", 0, 1),
    ("A11", "Level 1 columns and formwork", "Superstructure", "formwork", "outdoor", 8, "A10", "Concrete", 0, 0),
    ("A12", "Level 1 slab pour", "Superstructure", "concrete_pour", "outdoor", 3, "A11", "Concrete", 0, 1),
    ("A13", "Level 2 columns and formwork", "Superstructure", "formwork", "outdoor", 8, "A12", "Concrete", 0, 0),
    ("A14", "Level 2 slab pour", "Superstructure", "concrete_pour", "outdoor", 3, "A13", "Concrete", 0, 1),
    ("A15", "Level 3 columns and formwork", "Superstructure", "formwork", "outdoor", 8, "A14", "Concrete", 0, 0),
    ("A16", "Level 3 slab pour", "Superstructure", "concrete_pour", "outdoor", 3, "A15", "Concrete", 0, 1),
    ("A17", "Level 4 columns and formwork", "Superstructure", "formwork", "outdoor", 8, "A16", "Concrete", 0, 0),
    ("A18", "Level 4 slab pour", "Superstructure", "concrete_pour", "outdoor", 3, "A17", "Concrete", 0, 1),
    ("A19", "Level 5 columns and formwork", "Superstructure", "formwork", "outdoor", 8, "A18", "Concrete", 0, 0),
    ("A20", "Level 5 slab pour", "Superstructure", "concrete_pour", "outdoor", 3, "A19", "Concrete", 0, 1),
    ("A21", "Level 6 columns and formwork", "Superstructure", "formwork", "outdoor", 8, "A20", "Concrete", 0, 0),
    ("A22", "Level 6 slab pour", "Superstructure", "concrete_pour", "outdoor", 3, "A21", "Concrete", 0, 1),
    ("A23", "Roof slab pour", "Superstructure", "concrete_pour", "outdoor", 5, "A22", "Concrete", 0, 1),
    ("M1", "Structure topped out", "Milestones", "milestone", "indoor", 0, "A23", "", 0, 0),
    ("A24", "Windows levels 1-3", "Building envelope", "windows", "partial", 20, "A22", "Envelope", 0, 0),
    ("A25", "Windows levels 4-6", "Building envelope", "windows", "partial", 20, "A24;A22", "Envelope", 0, 0),
    ("A26", "Cladding levels 1-3", "Building envelope", "cladding", "outdoor", 20, "A24", "Envelope", 0, 0),
    ("A27", "Cladding levels 4-6", "Building envelope", "cladding", "outdoor", 20, "A26;A25", "Envelope", 0, 0),
    ("A28", "Roofing", "Building envelope", "roofing", "outdoor", 15, "A23", "Envelope", 0, 0),
    ("A29", "Balcony railings", "Building envelope", "cladding", "outdoor", 10, "A27", "Envelope", 0, 0),
    ("M2", "Building enclosed", "Milestones", "milestone", "indoor", 0, "A25;A27;A28", "", 0, 0),
    ("A30", "Tower crane dismantling", "Building envelope", "crane_lift", "outdoor", 3, "A28;A31", "Concrete", 0, 0),
    ("A31", "Rooftop mechanical units", "MEP", "crane_lift", "outdoor", 5, "A28", "MEP", 0, 0),
    ("A32", "MEP rough-in levels P1-2", "MEP", "mep", "indoor", 30, "A14", "MEP", 0, 0),
    ("A33", "MEP rough-in levels 3-4", "MEP", "mep", "indoor", 30, "A32;A18", "MEP", 0, 0),
    ("A34", "MEP rough-in levels 5-6", "MEP", "mep", "indoor", 30, "A33;A23", "MEP", 0, 0),
    ("A35", "Electrical switchgear installation", "MEP", "mep", "indoor", 10, "A32", "MEP", 0, 0),
    ("A36", "Elevator installation", "MEP", "mep", "indoor", 25, "A23", "MEP", 0, 0),
    ("A37", "Drywall levels 1-3", "Interior finishes", "interior", "indoor", 25, "A33;A24", "Finishes", 0, 1),
    ("A38", "Drywall levels 4-6", "Interior finishes", "interior", "indoor", 15, "A37;A34;M2", "Finishes", 0, 1),
    ("A39", "Flooring", "Interior finishes", "interior", "indoor", 12, "A38", "Finishes", 0, 0),
    ("A40", "Kitchens and millwork", "Interior finishes", "interior", "indoor", 12, "A38", "Finishes", 0, 0),
    ("A41", "Painting and finishes", "Interior finishes", "interior", "indoor", 12, "A39;A40", "Finishes", 0, 0),
    ("A42", "Landscaping and paving", "Site works and handover", "site_works", "outdoor", 15, "A30;A29", "Earthworks", 0, 0),
    ("A43", "Commissioning and testing", "Site works and handover", "commissioning", "indoor", 9, "A41;A35;A36;A31", "MEP", 0, 0),
    ("A44", "Occupancy inspection and handover", "Site works and handover", "commissioning", "indoor", 5, "A43;A42", "Finishes", 0, 1),
    # schedule contingency: time the plan keeps in reserve for weather and other delays (not work)
    ("B1", "Schedule contingency", "Site works and handover", "buffer", "indoor", 25, "A44", "", 0, 0),
    ("M3", "Substantial completion", "Milestones", "milestone", "indoor", 0, "B1", "", 0, 0),
]
TEMPLATE_KEYS = ["id", "name", "phase", "type", "exposure", "duration", "predecessors", "trade", "protection", "inspection"]

# Deliveries: material, activity it feeds, typical lead time (working days), custom item, order size
DELIVERIES = [
    ("Rebar (foundations)", "A04", 15, 0, "medium"),
    ("Foundation waterproofing membrane", "A06", 10, 0, "small"),
    ("Tower crane", "A09", 30, 0, "large"),
    ("Formwork system", "A11", 20, 0, "large"),
    ("Rebar (levels 1-3)", "A13", 15, 0, "medium"),
    ("Rebar (levels 4-6)", "A17", 15, 0, "medium"),
    ("Windows levels 1-3", "A24", 60, 1, "large"),
    ("Windows levels 4-6", "A25", 60, 1, "large"),
    ("Cladding panels levels 1-3", "A26", 50, 1, "large"),
    ("Cladding panels levels 4-6", "A27", 50, 1, "large"),
    ("Roofing membrane", "A28", 15, 0, "medium"),
    ("Balcony railings", "A29", 35, 1, "medium"),
    ("Rooftop mechanical units", "A31", 70, 1, "large"),
    ("Ductwork", "A32", 20, 0, "medium"),
    ("Electrical switchgear", "A35", 80, 1, "medium"),
    ("Elevator equipment", "A36", 90, 1, "large"),
    ("Drywall boards", "A37", 10, 0, "large"),
    ("Kitchen cabinets", "A40", 40, 1, "large"),
    ("Flooring", "A39", 25, 0, "medium"),
]
MATERIAL_GROUP = {  # suppliers are shared within a material group
    "Rebar (foundations)": "rebar", "Rebar (levels 1-3)": "rebar", "Rebar (levels 4-6)": "rebar",
    "Foundation waterproofing membrane": "membrane", "Roofing membrane": "membrane",
    "Tower crane": "equipment", "Formwork system": "equipment",
    "Windows levels 1-3": "windows", "Windows levels 4-6": "windows",
    "Cladding panels levels 1-3": "cladding", "Cladding panels levels 4-6": "cladding",
    "Balcony railings": "metalwork", "Rooftop mechanical units": "mechanical", "Ductwork": "mechanical",
    "Electrical switchgear": "electrical", "Elevator equipment": "elevator",
    "Drywall boards": "interior", "Kitchen cabinets": "interior", "Flooring": "interior",
}
MATERIAL_GROUPS = sorted(set(MATERIAL_GROUP.values()))
ORDER_SIZES = ["small", "medium", "large"]
DELIVERY_BUFFER_DAYS = 5          # deliveries are promised 5 working days before the activity starts
LATE_THRESHOLD_DAYS = 5           # "late" = 5 or more working days after the promised date
SLIP_THRESHOLD_DAYS = 3           # an activity "slips" if it loses more than 3 working days to weather
INSPECTION_WAIT_DEFAULT = 1       # planned wait for an inspection, in working days
FORECAST_DAYS = 10                # the short-term forecast covers 2 weeks = 10 working days

# --------------------------------------------------------------------------
# Model features
# --------------------------------------------------------------------------
WEATHER_FEATURES = (
    ["planned_duration", "protection", "exposure_outdoor", "exposure_partial"]
    + [f"{c}_days" for c in CONDITIONS]
    + [f"exposed_{c}_days" for c in CONDITIONS]
    + [f"type_{t}" for t in TYPE_NAMES]
)
DELIVERY_FEATURES = (
    ["custom", "supplier_on_time_rate", "few_history", "order_lead_ratio", "winter", "size_large", "size_small"]
    + [f"group_{g}" for g in MATERIAL_GROUPS]
)


def weather_feature_row(act_type, exposure, duration, protection, counts):
    """counts: dict condition -> number of days (can be fractional for expected values)."""
    w = EXPOSURE_WEIGHT[exposure]
    row = {
        "planned_duration": float(duration),
        "protection": float(protection),
        "exposure_outdoor": 1.0 if exposure == "outdoor" else 0.0,
        "exposure_partial": 1.0 if exposure == "partial" else 0.0,
    }
    for c in CONDITIONS:
        row[f"{c}_days"] = float(counts[c])
        row[f"exposed_{c}_days"] = float(counts[c]) * w
    for t in TYPE_NAMES:
        row[f"type_{t}"] = 1.0 if act_type == t else 0.0
    return [row[f] for f in WEATHER_FEATURES]


def delivery_feature_row(group, custom, on_time_rate, n_history, ratio, month, size):
    row = {
        "custom": float(custom),
        "supplier_on_time_rate": float(on_time_rate),
        "few_history": 1.0 if n_history < 3 else 0.0,
        "order_lead_ratio": float(ratio),
        "winter": 1.0 if month in (12, 1, 2) else 0.0,
        "size_large": 1.0 if size == "large" else 0.0,
        "size_small": 1.0 if size == "small" else 0.0,
    }
    for g in MATERIAL_GROUPS:
        row[f"group_{g}"] = 1.0 if group == g else 0.0
    return [row[f] for f in DELIVERY_FEATURES]


def smoothed_on_time_rate(on_time, n, prior=0.8, weight=2):
    """Supplier's on-time rate from its earlier deliveries only, pulled toward a prior when history is thin."""
    return (on_time + prior * weight) / (n + weight)
