"""Train, score and (optionally) tune a single run."""

import time

import numpy as np
from sklearn import metrics as M
from sklearn.cluster import DBSCAN
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .datasets import load_data
from .export import to_script
from .models import build_model


def run_experiment(r):
    X, y, names = load_data(r.task, r.dataset, r.noise, r.csv)
    cols = [r.x, r.y]
    if not all(0 <= c < len(names) for c in cols):
        raise ValueError("Feature index out of range")
    features = X if r.all_features else X[:, cols]
    model, grid = build_model(r.task, r.model, r.params)
    pipeline = make_pipeline(StandardScaler(), model) if r.scale else make_pipeline(model)
    start, out = time.time(), {}
    if r.task == "clustering":
        labels = pipeline.fit_predict(features)
        k = len(set(labels) - {-1})
        keep = labels != -1
        out["metrics"] = {"clusters": k, "noise points": int((~keep).sum())}
        if 2 <= k < keep.sum():
            out["metrics"]["silhouette"] = M.silhouette_score(
                pipeline[:-1].transform(features[keep]) if r.scale else features[keep], labels[keep]
            )
        color = labels
    else:
        is_classifier = r.task == "classification"
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            y,
            test_size=r.test_size,
            random_state=42,
            stratify=y if is_classifier else None,
        )
        if r.tune:
            cv = dict(cv=r.folds, scoring="accuracy" if is_classifier else "r2")
            g = {f"{pipeline.steps[-1][0]}__{k}": v for k, v in grid.items()}
            n = int(np.prod([len(v) for v in g.values()]))
            s = (
                RandomizedSearchCV(pipeline, g, n_iter=min(8, n), random_state=42, **cv)
                if r.tune == "random"
                else GridSearchCV(pipeline, g, **cv)
            )
            pipeline = s.fit(X_train, y_train).best_estimator_
            res = s.cv_results_
            out["tuning"] = sorted(
                [
                    {
                        "params": {k.split("__")[1]: v for k, v in p.items()},
                        "score": float(m),
                        "std": float(d),
                    }
                    for p, m, d in zip(res["params"], res["mean_test_score"], res["std_test_score"])
                ],
                key=lambda t: -np.nan_to_num(t["score"], nan=-1e9),
            )
        else:
            pipeline.fit(X_train, y_train)
        p = pipeline.predict(X_test)
        if is_classifier:
            out["metrics"] = {
                "test accuracy": M.accuracy_score(y_test, p),
                "train accuracy": pipeline.score(X_train, y_train),
                "macro F1": M.f1_score(y_test, p, average="macro"),
            }
            out["confusion"] = M.confusion_matrix(y_test, p).tolist()
            color = y
        else:
            out["metrics"] = {
                "test R²": M.r2_score(y_test, p),
                "train R²": pipeline.score(X_train, y_train),
                "RMSE": float(M.mean_squared_error(y_test, p) ** 0.5),
                "MAE": M.mean_absolute_error(y_test, p),
            }
            out["fit"] = np.c_[y_test, p].tolist()
            color = y
    out["points"] = X[:, cols].tolist()
    out["color"] = np.asarray(color).tolist()
    # Decision regions need a model that sees only the two plotted features.
    if r.task != "regression" and not r.all_features and r.model != "DBSCAN":
        lo, hi = features.min(0), features.max(0)
        pad = (hi - lo) * 0.05
        gx, gy = [np.linspace(lo[i] - pad[i], hi[i] + pad[i], 90) for i in (0, 1)]
        xx, yy = np.meshgrid(gx, gy)
        out["grid"] = {
            "z": pipeline.predict(np.c_[xx.ravel(), yy.ravel()]).tolist(),
            "n": 90,
            "box": [gx[0], gx[-1], gy[0], gy[-1]],
        }
    out["names"] = [names[c] for c in cols]
    out["seconds"] = round(time.time() - start, 2)
    out["code"] = to_script(r, pipeline[-1])
    return out
