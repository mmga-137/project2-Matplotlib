"""The course's fixed Iris split and model settings, shared by runs and checks."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_data():
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, validation = train_test_split(np.arange(len(y)), test_size=0.3,
                                        stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    return iris, X, y, train, validation, scaler


def fit_classifiers(X, y, train, scaler):
    models = {
        "logistic": LogisticRegression(max_iter=500),
        "forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    for model in models.values():
        model.fit(scaler.transform(X[train]), y[train])
    return models


def fit_binary(iris):
    mask = iris.target > 0
    X, y = iris.data[mask][:, [1, 2, 3]], iris.target[mask]
    model = LogisticRegression(max_iter=1000).fit(X, y)
    return model, X, y


def probe_grid(scaler):
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    raw = np.column_stack((xx.ravel(), yy.ravel()))
    return {"xx": xx, "yy": yy, "raw": raw, "standardized": scaler.transform(raw)}
