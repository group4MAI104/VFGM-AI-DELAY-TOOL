"""
Delivery model.

Will a delivery arrive 5+ working days after the promised date? (classification)
Logistic regression vs. random forest.

Inputs: supplier's on-time record (earlier deliveries only), share of the usual
lead time given, custom item, order size, season and material group.

Baselines (no AI):
  - Promised date: trust every date
  - Supplier rule: "late" if the supplier was on time less than 70% of the time

Run: python delivery_model.py   (after generate_data.py)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common as C
from weather_model import class_metrics, split_projects

ROOT = Path(__file__).parent
DATA, MODELS, RESULTS = ROOT / "data", ROOT / "models", ROOT / "results"
SEED = 42
WATCH = 0.25  # 25-50% chance = "Watch"; 50%+ = "Late"


def features(df):
    """Turn each delivery into a row of model inputs."""
    return np.array([C.delivery_feature_row(r.group, r.custom, r.supplier_on_time_rate, r.supplier_history,
                                            r.order_lead_ratio, r.month, r.size)
                     for r in df.itertuples()], dtype=float)


def main():
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    # 1. Load and split
    d = pd.read_csv(DATA / "deliveries.csv")
    train, test, test_ids = split_projects(d)
    Xtr, Xte = features(train), features(test)
    ytr, yte = train.late.to_numpy(), test.late.to_numpy()
    print(f"train {len(train)} deliveries, test {len(test)}; late rate {ytr.mean():.1%}")

    # 2. Train both models
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=20,
                                random_state=SEED, n_jobs=-1).fit(Xtr, ytr)

    # 3. Compare with the baselines
    never = np.zeros(len(test))
    rule = (test.supplier_on_time_rate < 0.7).astype(int).to_numpy()
    p_log = logit.predict_proba(Xte)[:, 1]
    res = {"promised_date": class_metrics(yte, never, never.astype(int)),
           "supplier_rule": class_metrics(yte, rule.astype(float), rule),
           "logistic_regression": class_metrics(yte, p_log),
           "random_forest": class_metrics(yte, rf.predict_proba(Xte)[:, 1]),
           "logistic_late_or_watch": class_metrics(yte, p_log, (p_log >= WATCH).astype(int))}

    # 4. Choose: random forest only if clearly better
    better_rf = res["random_forest"]["auc"] > res["logistic_regression"]["auc"] + 0.02
    use = "random_forest" if better_rf else "logistic_regression"

    # 5. Typical delay when late, per material group (added to the schedule)
    late_train = train[train.late == 1]
    typical = late_train.groupby("group").days_late.median().round().astype(int).to_dict()
    for g in C.MATERIAL_GROUPS:
        typical.setdefault(g, int(late_train.days_late.median()))

    # 6. Print results
    print("\nLate delivery classification (test projects):")
    for k, v in res.items():
        print(f"  {k:20s} precision {v['precision']:.2f} recall {v['recall']:.2f} F1 {v['f1']:.2f} AUC {v['auc']}")
    print(f"Tool uses: {use}; typical delay when late: {typical}")

    # 7. Save model, metrics and the coefficients behind the reasons
    joblib.dump({"logistic_regression": logit, "random_forest": rf, "use": use, "typical_delay": typical,
                 "features": C.DELIVERY_FEATURES, "test_projects": test_ids},
                MODELS / "delivery_model.joblib")
    metrics = {"train_deliveries": len(train), "test_deliveries": len(test),
               "late_rate_train": round(float(ytr.mean()), 3),
               "classification": res, "chosen": use, "typical_delay_days": typical}
    (RESULTS / "delivery_metrics.json").write_text(json.dumps(metrics, indent=2))
    coef = pd.Series(logit[-1].coef_[0], index=C.DELIVERY_FEATURES).sort_values(ascending=False)
    coef.round(3).to_csv(RESULTS / "delivery_logistic_coefficients.csv", header=["standardized_coefficient"])


if __name__ == "__main__":
    main()
