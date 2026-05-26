import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


def infer_target(df: pd.DataFrame) -> str:
    for col in ["species", "Species", "target", "class"]:
        if col in df.columns:
            return col
    raise ValueError("No target found. Use species, Species, target, or class")


def main(data_path: Path, out_dir: Path) -> None:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    target = infer_target(df)
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "svm": (
            Pipeline(steps=[("scaler", StandardScaler()), ("model", SVC(probability=True, random_state=42))]),
            {
                "model__C": [0.1, 1.0, 10.0],
                "model__kernel": ["rbf", "linear"],
            },
        ),
        "rf": (
            Pipeline(steps=[("model", RandomForestClassifier(random_state=42))]),
            {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [None, 5, 10],
            },
        ),
    }

    best_name = None
    best_search = None

    for name, (pipe, grid) in candidates.items():
        search = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        if best_search is None or search.best_score_ > best_search.best_score_:
            best_name = name
            best_search = search

    preds = best_search.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    report = classification_report(y_test, preds)

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_search.best_estimator_, out_dir / "model.joblib")
    with (out_dir / "metrics.txt").open("w", encoding="utf-8") as f:
        f.write(f"best_model: {best_name}\n")
        f.write(f"cv_f1_macro: {best_search.best_score_}\n")
        f.write(f"test_accuracy: {acc}\n")
        f.write(f"test_f1_macro: {f1}\n\n")
        f.write(report)

    print("Iris portfolio pipeline complete")
    print(f"Best model: {best_name}")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test F1-macro: {f1:.4f}")


def cli() -> None:
    parser = argparse.ArgumentParser(description="Portfolio-grade iris classification")
    parser.add_argument("--data", type=Path, default=Path("data/iris.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    main(args.data, args.out)


if __name__ == "__main__":
    cli()
