"""Turn a finished run into a Python script that repeats it."""


def to_script(run, estimator):
    name = type(estimator).__name__
    # Import from the public module, e.g. sklearn.linear_model rather than a private one.
    module = type(estimator).__module__.split("._")[0]
    clustering = run.task == "clustering"

    imports = [f"from {module} import {name}", "from sklearn.pipeline import make_pipeline"]
    if run.scale:
        imports.append("from sklearn.preprocessing import StandardScaler")
    if clustering:
        imports.append("from sklearn.metrics import silhouette_score")
    else:
        imports.append("from sklearn.model_selection import train_test_split")

    if run.csv:
        imports.insert(0, "from pathlib import Path")
        load = (
            'csv = Path("your_data.csv").read_text()  # put your file path here\n'
            f"X, y, names = load_data({run.task!r}, None, csv=csv)"
        )
    else:
        load = f"X, y, names = load_data({run.task!r}, {run.dataset!r}, noise={run.noise})"
    if not run.all_features:
        load += f"\nX = X[:, [{run.x}, {run.y}]]"

    scaler = "StandardScaler(), " if run.scale else ""
    model = f"model = make_pipeline({scaler}{estimator!r})"

    if clustering:
        scaled = "model[:-1].transform(X[keep])" if run.scale else "X[keep]"
        train = (
            "labels = model.fit_predict(X)\n"
            "keep = labels != -1\n"
            "if 2 <= len(set(labels[keep])) < keep.sum():\n"
            f'    print("silhouette:", silhouette_score({scaled}, labels[keep]))'
        )
    else:
        stratify = ", stratify=y" if run.task == "classification" else ""
        train = (
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            f"    X, y, test_size={run.test_size}, random_state=42{stratify}\n"
            ")\n"
            "model.fit(X_train, y_train)\n"
            'print("test score:", model.score(X_test, y_test))'
        )

    header = '"""Exported from ModelTinker. Run this from the project folder."""'
    imports.append("\nfrom modeltinker.datasets import load_data")
    return "\n\n".join([header, "\n".join(imports), load, model, train]) + "\n"
