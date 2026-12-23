"""D: frozen 400-tree random forest and controlled feature-deletion Pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


def build_model(features, dropped=()):
    classifier = RandomForestClassifier(n_estimators=400, max_depth=16, min_samples_split=2,
        min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample",
        random_state=42, n_jobs=-1)
    steps = []
    if dropped:
        kept = [f for f in features if f not in dropped]
        steps.append(("feature_selector", ColumnTransformer(
            [("keep", "passthrough", kept)], remainder="drop", sparse_threshold=0.0)))
    steps.append(("classifier", classifier))
    return Pipeline(steps)
