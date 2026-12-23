"""B: original logistic regression and controlled feature-deletion Pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def build_model(features, dropped=()):
    kept = [f for f in features if f not in dropped]
    steps = []
    if dropped:
        steps.append(("select", ColumnTransformer([("keep", "passthrough", kept)], remainder="drop")))
    steps.extend([("scaler", StandardScaler()),
                  ("lr", LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000, random_state=42))])
    return Pipeline(steps)
