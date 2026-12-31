"""The models I support, their settings and tuning grids."""

from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import (
    AdaBoostClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def num(default, lo, hi, step=1):
    return dict(type="number", default=default, min=lo, max=hi, step=step)


def pick(*o):
    return dict(type="choice", default=o[0], options=list(o))


C = num(1, 0.01, 100, 0.01)
depth = num(5, 1, 30)
trees = num(100, 10, 300, 10)
knn = dict(n_neighbors=num(5, 1, 30), weights=pick("uniform", "distance"))
svm = dict(C=C, kernel=pick("rbf", "linear", "poly", "sigmoid"), gamma=pick("scale", "auto"))

# task -> name -> (class, fixed args, controls, tuning grid)
MODELS = {
    "classification": {
        "Logistic Regression": (
            LogisticRegression,
            {},
            dict(C=C, max_iter=num(200, 50, 2000, 50)),
            {"C": [0.01, 0.1, 1, 10]},
        ),
        "SVM": (SVC, {}, svm, {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"]}),
        "KNN": (
            KNeighborsClassifier,
            {},
            knn,
            {"n_neighbors": [3, 5, 9, 15], "weights": ["uniform", "distance"]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier,
            {"random_state": 42},
            dict(max_depth=depth, criterion=pick("gini", "entropy")),
            {"max_depth": [2, 4, 8, 16]},
        ),
        "Random Forest": (
            RandomForestClassifier,
            {"random_state": 42},
            dict(n_estimators=trees, max_depth=depth),
            {"n_estimators": [50, 100], "max_depth": [3, 6, 12]},
        ),
        "AdaBoost": (
            AdaBoostClassifier,
            {"random_state": 42},
            dict(n_estimators=num(50, 10, 300, 10), learning_rate=num(1, 0.01, 2, 0.01)),
            {"n_estimators": [25, 50, 100], "learning_rate": [0.1, 1]},
        ),
        "Naive Bayes": (GaussianNB, {}, {}, {"var_smoothing": [1e-9, 1e-6, 1e-3]}),
        "Neural Net": (
            MLPClassifier,
            {"random_state": 42, "max_iter": 1000},
            dict(
                hidden_layer_sizes=dict(type="text", default="32,16"),
                activation=pick("relu", "tanh", "logistic"),
                alpha=num(0.0001, 0.00001, 1, 0.0001),
            ),
            {"alpha": [0.0001, 0.01, 0.1]},
        ),
    },
    "regression": {
        "Linear Regression": (LinearRegression, {}, {}, {"fit_intercept": [True, False]}),
        "Ridge": (Ridge, {}, dict(alpha=num(1, 0.001, 100, 0.1)), {"alpha": [0.01, 0.1, 1, 10]}),
        "SVR": (
            SVR,
            {},
            dict(svm, epsilon=num(0.1, 0.01, 1, 0.01)),
            {"C": [1, 10, 100], "kernel": ["rbf", "linear"]},
        ),
        "KNN": (KNeighborsRegressor, {}, knn, {"n_neighbors": [3, 5, 9, 15]}),
        "Decision Tree": (
            DecisionTreeRegressor,
            {"random_state": 42},
            dict(max_depth=depth),
            {"max_depth": [2, 4, 8, 16]},
        ),
        "Random Forest": (
            RandomForestRegressor,
            {"random_state": 42},
            dict(n_estimators=trees, max_depth=depth),
            {"max_depth": [3, 6, 12]},
        ),
    },
    "clustering": {
        "KMeans": (
            KMeans,
            {"random_state": 42, "n_init": 10},
            dict(
                n_clusters=num(3, 2, 10),
                init=pick("k-means++", "random"),
                max_iter=num(300, 50, 500, 50),
            ),
            None,
        ),
        "DBSCAN": (DBSCAN, {}, dict(eps=num(0.3, 0.05, 2, 0.05), min_samples=num(5, 2, 20)), None),
    },
}


def build_model(task, model, params):
    if model not in MODELS[task]:
        raise ValueError("Unknown model for this task")
    cls, fixed, spec, grid = MODELS[task][model]
    out = dict(fixed)
    for k, v in params.items():
        if k not in spec:
            raise ValueError(f"Unknown parameter: {k}")
        s = spec[k]
        if s["type"] == "number":
            v = float(v)
            if not s["min"] <= v <= s["max"]:
                raise ValueError(f"{k} must be {s['min']} to {s['max']}")
            if isinstance(s["step"], int):
                v = int(v)
        elif s["type"] == "choice" and v not in s["options"]:
            raise ValueError(f"Invalid {k}")
        out[k] = v
    for k, s in spec.items():
        out.setdefault(k, s["default"])
    if "hidden_layer_sizes" in out:
        layers = tuple(int(n) for n in str(out["hidden_layer_sizes"]).split(",") if n.strip())
        if not 1 <= len(layers) <= 4 or not all(1 <= n <= 256 for n in layers):
            raise ValueError("Hidden layers: 1 to 4 sizes from 1 to 256, such as 32,16")
        out["hidden_layer_sizes"] = layers
    return cls(**out), grid
