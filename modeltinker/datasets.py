"""Loading built-in or uploaded data, and summarising it for the preview."""

import io

import numpy as np
import pandas as pd
from sklearn import datasets as ds
from sklearn.preprocessing import LabelEncoder

toy = ["Moons", "Circles", "Blobs", "Gaussian Quantiles"]
DATASETS = {
    "classification": ["Iris", "Wine", "Breast Cancer"] + toy,
    "regression": ["Synthetic", "Diabetes", "California Housing"],
    "clustering": toy + ["Iris"],
}


def load_data(task, name, noise=0.15, csv=None):
    if task not in DATASETS:
        raise ValueError("Unknown task")
    if csv:
        df = pd.read_csv(io.StringIO(csv)).dropna()
        if task == "clustering":
            X, y = df.select_dtypes("number"), None
        else:
            X, y = df.iloc[:, :-1].select_dtypes("number"), df.iloc[:, -1].to_numpy()
        if X.shape[1] < 2 or not 10 <= len(df) <= 5000:
            raise ValueError("CSV needs 2+ numeric feature columns and 10 to 5000 complete rows")
        if task == "classification":
            y = LabelEncoder().fit_transform(y.astype(str))
            if not 2 <= len(set(y)) <= 20:
                raise ValueError("Target needs 2 to 20 classes")
        if task == "regression":
            y = y.astype(float)
        return X.to_numpy(float), y, list(X.columns)
    if name not in DATASETS[task]:
        raise ValueError("Unknown dataset for this task")
    real = {
        "Iris": ds.load_iris,
        "Wine": ds.load_wine,
        "Breast Cancer": ds.load_breast_cancer,
        "Diabetes": ds.load_diabetes,
        "California Housing": ds.fetch_california_housing,
    }
    if name in real:
        d = real[name]()
        X, y, names = d.data, d.target, list(d.feature_names)
        if len(X) > 2000:
            i = np.random.RandomState(0).choice(len(X), 2000, replace=False)
            X, y = X[i], y[i]
        return X, y, names
    if name == "Synthetic":
        X, y = ds.make_regression(300, 2, noise=noise * 100, random_state=42)
    elif name == "Moons":
        X, y = ds.make_moons(300, noise=noise, random_state=0)
    elif name == "Circles":
        X, y = ds.make_circles(300, noise=noise, factor=0.5, random_state=1)
    elif name == "Blobs":
        X, y = ds.make_blobs(300, centers=3, cluster_std=0.3 + noise * 4, random_state=0)
    else:
        X, y = ds.make_gaussian_quantiles(n_samples=300, n_classes=3, random_state=1)
        X = X + np.random.RandomState(1).normal(0, noise, X.shape)
    return X, y, ["x1", "x2"]


def describe(task, name, noise=0.15, csv=None):
    warn = []
    if csv:
        df = pd.read_csv(io.StringIO(csv))
        if df.empty:
            raise ValueError("The CSV has no data rows")
        feats = df if task == "clustering" else df.iloc[:, :-1]
        target = None if task == "clustering" else df.columns[-1]
        used = list(feats.select_dtypes("number").columns)
        skipped = [str(c) for c in feats.columns if c not in used]
        if skipped:
            warn.append("Non-numeric columns are not used: " + ", ".join(skipped))
        lost = int(df.isna().any(axis=1).sum())
        if lost:
            warn.append(f"{lost} rows have missing values and will be dropped")
        try:
            load_data(task, name, noise, csv)
        except (ValueError, TypeError) as e:
            warn.append(f"Training will fail: {e}")
    else:
        X, y, used = load_data(task, name, noise)
        df = pd.DataFrame(X, columns=used)
        target = None if task == "clustering" else "target"
        if target:
            df[target] = y
    cells = lambda d: d.astype(object).where(d.notna(), None).values.tolist()
    stats = []
    for c in df.columns:
        s, row = df[c], {
            "column": str(c),
            "type": str(df[c].dtype),
            "missing": int(df[c].isna().sum()),
            "unique": int(df[c].nunique()),
        }
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            row.update({k: float(f"{getattr(s, k)():.4g}") for k in ("min", "mean", "max")})
        stats.append(row)
    classes = None
    if task == "classification":
        classes = {str(k): int(v) for k, v in df[target].value_counts().head(20).items()}
    return {
        "rows": len(df),
        "columns": [str(c) for c in df.columns],
        "head": cells(df.head(50)),
        "features": [str(c) for c in used],
        "target": None if target is None else str(target),
        "stats": stats,
        "classes": classes,
        "duplicates": int(df.duplicated().sum()),
        "warnings": warn,
    }
