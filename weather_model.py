"""
Weather model.

For each activity, from the weather expected while it runs:
  1. Days lost    (regression):     linear regression vs. gradient boosting
  2. Slip > 3 days (classification): logistic regression vs. random forest

Baselines (no AI):
  - Flat allowance: average weather days lost per month, same for every trade
  - Rain rule: outdoor work with 2+ rain days is "at risk"

Data is split by project: 160 to train, 40 to test.

Run: python weather_model.py   (after generate_data.py)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common as C

ROOT = Path(__file__).parent
DATA, MODELS, RESULTS = ROOT / "data", ROOT / "models", ROOT / "results"
SEED = 42


# ---------- Helpers (also used by delivery_model.py and export_dashboard.py) ----------

def features(df):
    """Turn each activity into a row of model inputs."""
    rows = [C.weather_feature_row(r.type, r.exposure, r.planned_duration, r.protection,
                                  {c: getattr(r, f"{c}_days") for c in C.CONDITIONS})
            for r in df.itertuples()]
    return np.array(rows, dtype=float)


def split_projects(df, seed=SEED):
    """Hold out 1 in 5 projects for testing, so no project is in both sets."""
    ids = np.array(sorted(df.project_id.unique()))
    rng = np.random.default_rng(seed)
    test = set(rng.choice(ids, size=len(ids) // 5, replace=False))
    return df[~df.project_id.isin(test)].copy(), df[df.project_id.isin(test)].copy(), sorted(test)


def class_metrics(y, prob, flag=None):
    """Precision, recall, F1 and AUC. Flags at 50% unless a flag is given."""
    flag = (prob >= 0.5).astype(int) if flag is None else flag
    out = {"precision": precision_score(y, flag, zero_division=0),
           "recall": recall_score(y, flag),
           "f1": f1_score(y, flag),
           "flagged_share": float(flag.mean())}
    out["auc"] = roc_auc_score(y, prob) if len(np.unique(prob)) > 2 else None
    return {k: (round(float(v), 3) if v is not None else None) for k, v in out.items()}


def reg_metrics(pred, y, test):
    """Average error in days, for all work and for exposed work only."""
    pred = np.maximum(pred, 0)
    exposed = (test.exposure != "indoor").to_numpy()
    return {"mae_days": round(float(mean_absolute_error(y, pred)), 2),
            "mae_exposed_days": round(float(mean_absolute_error(y[exposed], pred[exposed])), 2),
            "within_1_day": round(float(np.mean(np.abs(pred - y) <= 1)), 3)}


def rain_rule(df):
    """Baseline: outdoor or partly exposed work with 2+ rain days is at risk."""
    return ((df.exposure != "indoor") & (df.rain_days >= 2)).astype(int).to_numpy()


def forecast_weather(test, weather, seed=SEED):
    """Weather as a forecast would give it: each day ahead has a 4% higher chance
    (up to 60%) of being wrong, and a wrong day becomes a typical day for the month."""
    rng = np.random.default_rng(seed)
    starts = pd.read_csv(DATA / "past_projects.csv").set_index("project_id").start_date.map(C.date.fromisoformat)
    daily = {pid: g[C.CONDITIONS].to_numpy() for pid, g in weather.groupby("project_id")}
    out = test.copy()
    for idx, r in test.iterrows():
        days = daily[r.project_id][r.start_day:r.start_day + r.planned_duration].copy()
        for k in range(len(days)):
            if rng.random() < min(0.6, 0.04 * k):
                start = C.wd_to_date(starts[r.project_id], r.start_day + k)
                days[k] = C.simulate_weather(rng, start, 1)[0]
        for k, c in enumerate(C.CONDITIONS):
            out.at[idx, f"{c}_days"] = int(days[:, k].sum())
    return out


# ---------- Training and testing ----------

def main():
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    # 1. Load and split
    acts = pd.read_csv(DATA / "activities.csv")
    weather = pd.read_csv(DATA / "weather_daily.csv")
    train, test, test_ids = split_projects(acts)
    Xtr, Xte = features(train), features(test)
    ytr_days, yte_days = train.weather_lost_days.to_numpy(), test.weather_lost_days.to_numpy()
    ytr, yte = train.slipped.to_numpy(), test.slipped.to_numpy()
    print(f"train {len(train)} activities from {train.project_id.nunique()} projects, "
          f"test {len(test)} from {test.project_id.nunique()} projects; slip rate {ytr.mean():.1%}")

    # 2. Days lost (regression)
    lin = LinearRegression().fit(Xtr, ytr_days)
    gb = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05,
                                   subsample=0.8, random_state=SEED).fit(Xtr, ytr_days)
    month_rate = (train.weather_lost_days.groupby(train.start_month).sum()
                  / train.planned_duration.groupby(train.start_month).sum())
    flat = test.start_month.map(month_rate).to_numpy() * test.planned_duration.to_numpy()
    reg = {"flat_allowance": reg_metrics(flat, yte_days, test),
           "linear_regression": reg_metrics(lin.predict(Xte), yte_days, test),
           "gradient_boosting": reg_metrics(gb.predict(Xte), yte_days, test)}

    # 3. Slip > 3 days (classification)
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=20,
                                random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    rule = rain_rule(test)
    clf = {"simple_rule": class_metrics(yte, rule.astype(float), rule),
           "logistic_regression": class_metrics(yte, logit.predict_proba(Xte)[:, 1]),
           "random_forest": class_metrics(yte, rf.predict_proba(Xte)[:, 1])}

    # 4. Same test with forecast errors
    noisy = forecast_weather(test, weather)
    Xn = features(noisy)
    rule_n = rain_rule(noisy)
    fe = {"flat_allowance": reg["flat_allowance"],  # the allowance ignores the forecast
          "linear_regression": reg_metrics(lin.predict(Xn), yte_days, test),
          "gradient_boosting": reg_metrics(gb.predict(Xn), yte_days, test),
          "simple_rule": class_metrics(yte, rule_n.astype(float), rule_n),
          "logistic_regression": class_metrics(yte, logit.predict_proba(Xn)[:, 1]),
          "random_forest": class_metrics(yte, rf.predict_proba(Xn)[:, 1])}

    # 5. Choose: the complex model only if clearly better
    better_gb = reg["gradient_boosting"]["mae_days"] < reg["linear_regression"]["mae_days"] - 0.05
    better_rf = clf["random_forest"]["auc"] > clf["logistic_regression"]["auc"] + 0.02
    use_reg = "gradient_boosting" if better_gb else "linear_regression"
    use_clf = "random_forest" if better_rf else "logistic_regression"

    # 6. Print results
    print("\nRegression (test projects):")
    for k, v in reg.items():
        print(f"  {k:20s} MAE {v['mae_days']:.2f} days  (exposed work {v['mae_exposed_days']:.2f})  "
              f"within 1 day {v['within_1_day']:.0%}")
    print("Slip classification (test projects):")
    for k, v in clf.items():
        print(f"  {k:20s} precision {v['precision']:.2f} recall {v['recall']:.2f} F1 {v['f1']:.2f} AUC {v['auc']}")
    print("With forecast error:")
    for k in ("linear_regression", "gradient_boosting"):
        print(f"  {k:20s} MAE {fe[k]['mae_days']:.2f}")
    for k in ("simple_rule", "logistic_regression", "random_forest"):
        print(f"  {k:20s} F1 {fe[k]['f1']:.2f} AUC {fe[k]['auc']}")
    print(f"Tool uses: {use_reg} for days, {use_clf} for slip (logistic regression gives the reasons)")

    # 7. Save models, metrics and the coefficients behind the reasons
    joblib.dump({"linear_regression": lin, "gradient_boosting": gb, "logistic_regression": logit,
                 "random_forest": rf, "use_reg": use_reg, "use_clf": use_clf,
                 "features": C.WEATHER_FEATURES, "test_projects": test_ids,
                 "flat_rate": month_rate.to_dict()},
                MODELS / "weather_model.joblib")
    metrics = {"train_activities": len(train), "test_activities": len(test),
               "slip_rate_train": round(float(ytr.mean()), 3),
               "regression": reg, "classification": clf, "forecast_error_test": fe,
               "chosen": {"regression": use_reg, "classification": use_clf}}
    (RESULTS / "weather_metrics.json").write_text(json.dumps(metrics, indent=2))
    coef = pd.Series(logit[-1].coef_[0], index=C.WEATHER_FEATURES).sort_values(ascending=False)
    coef.round(3).to_csv(RESULTS / "weather_logistic_coefficients.csv", header=["standardized_coefficient"])


if __name__ == "__main__":
    main()
