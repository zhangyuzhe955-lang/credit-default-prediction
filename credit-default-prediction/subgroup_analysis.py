"""Compare classifiers on pooled out-of-fold predictions, by March repayment status."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


def compare(data):
    x = data.drop(columns=["client_id", "defaulted_next_month"])
    y = data["defaulted_next_month"].map({"yes": 1, "no": 0})
    if y.isna().any():
        raise ValueError("Expected yes/no target labels.")
    group = x["repayment_status_mar"].fillna("missing").replace(
        r"^payment_delayed_[1-8]_months?$", "payment_delayed", regex=True
    )
    numerical = x.select_dtypes(include="number").columns
    categorical = x.columns.difference(numerical)
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numerical),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])
    folds = list(StratifiedKFold(8, shuffle=True, random_state=42).split(x, y))
    models = {
        "tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42),
        "forest": RandomForestClassifier(n_estimators=300, criterion="entropy", max_depth=20,
                                         min_samples_leaf=3, max_features="sqrt", random_state=42, n_jobs=-1),
    }
    predictions = {}
    for name, model in models.items():
        probabilities = cross_val_predict(make_pipeline(preprocess, model), x, y, cv=folds,
                                          method="predict_proba")
        predictions[name] = probabilities[:, 1] >= 0.5

    rows = []
    for name in ["overall", *sorted(group.unique())]:
        mask = y.notna() if name == "overall" else group.eq(name)
        row = dict(group=name, samples=int(mask.sum()), defaults=int(y[mask].sum()))
        for model, pred in predictions.items():
            row[model] = f1_score(y[mask], pred[mask]) if row["defaults"] else float("nan")
        row["forest_minus_tree"] = row["forest"] - row["tree"]
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path("development.csv"))
    args = parser.parse_args()
    print(compare(pd.read_csv(args.data)).to_string(index=False, float_format="{:.4f}".format))
