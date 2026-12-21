"""Load data, train two regression models, keep the better one."""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["study_hours", "attendance", "previous_score", "assignments_done", "sleep_hours"]
TARGET = "final_score"


def train(path="student_data.csv"):
    df = pd.read_csv(path)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    }
    results = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        pred = m.predict(X_test)
        results[name] = {"R2": r2_score(y_test, pred), "MAE": mean_absolute_error(y_test, pred)}

    best = max(results, key=lambda k: results[k]["R2"])
    return df, models[best], best, results, (y_test, models[best].predict(X_test))


def grade(score):
    for limit, letter in [(85, "A"), (70, "B"), (55, "C"), (40, "D")]:
        if score >= limit:
            return letter
    return "F"


if __name__ == "__main__":
    _, _, best, results, _ = train()
    for name, r in results.items():
        print(f"{name}: R2={r['R2']:.3f}  MAE={r['MAE']:.2f}")
    print("Best model:", best)
