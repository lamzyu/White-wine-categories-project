"""C: frozen entropy tree and controlled feature-deletion Pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


def build_model(features, dropped=()):
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=10,
                                  min_samples_leaf=10, min_samples_split=2, random_state=42)
    if not dropped:
        return tree
    kept = [f for f in features if f not in dropped]
    return Pipeline([("select", ColumnTransformer([("keep", "passthrough", kept)], remainder="drop")),
                     ("clf", tree)])
