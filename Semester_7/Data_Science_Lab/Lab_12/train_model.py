"""Train and test the bike rental models. Put hour.csv in this folder, then run this file."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
CUTOFF, SEED = 100, 42
FEATURES = ["hr", "weekday", "holiday", "temp_c", "humidity"]

# 1. Investigate and clean
df = pd.read_csv(ROOT / "hour.csv", parse_dates=["dteday"])
df.info()
print("\nMissing values:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
rows_before = len(df)
zero_hum = int((df.hum == 0).sum())
df = df[df.hum > 0].drop_duplicates().sort_values(["dteday", "hr"]).reset_index(drop=True)
print(f"Rows before: {rows_before}, after: {len(df)} (removed {zero_hum} rows with 0% humidity)")

df["temp_c"] = df.temp * 41
df["humidity"] = df.hum * 100
df["alert"] = (df.cnt >= CUTOFF).astype(int)

# 2. Time-ordered split, whole days only
days = df.dteday.drop_duplicates().to_list()
a, b = days[int(len(days) * 0.6)], days[int(len(days) * 0.8)]
train, val, test = df[df.dteday < a], df[(df.dteday >= a) & (df.dteday < b)], df[df.dteday >= b]
for name, part in [("Train", train), ("Validation", val), ("Test", test)]:
    print(name, len(part), part.dteday.min().date(), "to", part.dteday.max().date(),
          "| class counts:", part.alert.value_counts().sort_index().to_dict())
print("\nTraining mean rentals by hour:\n", train.groupby("hr").cnt.mean().round(1).to_string())


def pipeline(model):
    prep = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), ["hr", "weekday"]),
        ("number", StandardScaler(), ["temp_c", "humidity"]),
    ], remainder="passthrough")
    return Pipeline([("prep", prep), ("model", model)])


# 3. Regression against a median baseline
reg = pipeline(LinearRegression()).fit(train[FEATURES], train.cnt)
median = train.cnt.median()
print(f"\nValidation MAE: Linear Regression {mean_absolute_error(val.cnt, reg.predict(val[FEATURES])):.2f}, "
      f"median baseline ({median:.0f}) {mean_absolute_error(val.cnt, [median] * len(val)):.2f} rentals")

# 4. Four classifiers, primary metric = recall
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                            random_state=SEED),
    "SVM": SVC(kernel="rbf", C=1.0),
}
fitted, rows = {}, []
for name, model in models.items():
    fitted[name] = pipeline(model).fit(train[FEATURES], train.alert)
    pred = fitted[name].predict(val[FEATURES])
    rows.append({"classifier": name, "recall": recall_score(val.alert, pred),
                 "precision": precision_score(val.alert, pred), "f1": f1_score(val.alert, pred),
                 "missed": int(((val.alert == 1) & (pred == 0)).sum()),
                 "false_alerts": int(((val.alert == 0) & (pred == 1)).sum())})
table = pd.DataFrame(rows)
print("\n", table.round(3).to_string(index=False))
best = table.sort_values(["recall", "precision"], ascending=False).iloc[0].classifier
clf = fitted[best]
print("Selected classifier:", best)

# 5. Test once with the chosen pipelines
pred = clf.predict(test[FEATURES])
print(f"\nTest MAE: {mean_absolute_error(test.cnt, reg.predict(test[FEATURES])):.2f} rentals")
print(f"Test recall: {recall_score(test.alert, pred):.3f}, precision: {precision_score(test.alert, pred):.3f}, "
      f"F1: {f1_score(test.alert, pred):.3f}")
print("Confusion matrix [[TN, FP], [FN, TP]]:\n", confusion_matrix(test.alert, pred))

(ROOT / "model").mkdir(exist_ok=True)
joblib.dump({"regressor": reg, "classifier": clf, "classifier_name": best, "features": FEATURES,
             "cutoff": CUTOFF, "units": {"temp_c": "°C", "humidity": "%", "target": "rentals per hour"},
             "labels": {0: "Normal demand", 1: "High demand: arrange extra bicycles"}},
            ROOT / "model" / "models.joblib")
print("Saved model/models.joblib")
