import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from tools.pamap2 import ACTIVITIES


def build_models():
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150, class_weight="balanced", random_state=42
        ),
    }


def predict_loso(models, features, labels, subjects):
    splits = list(LeaveOneGroupOut().split(features, labels, subjects))
    if any(set(labels[train]) != set(ACTIVITIES) for train, _ in splits):
        raise ValueError("В обучающей части каждого фолда нужны все четыре класса")
    return {
        name: cross_val_predict(model, features, labels, cv=splits)
        for name, model in models.items()
    }


def macro_scores(labels, predictions):
    return {
        name: f1_score(labels, predicted, labels=list(ACTIVITIES), average="macro")
        for name, predicted in predictions.items()
    }


def forest_progress(features, labels, subjects, tree_counts):
    class_ids = np.unique(labels)
    probabilities = np.empty((len(tree_counts), len(labels), len(class_ids)))
    folds = LeaveOneGroupOut().split(features, labels, subjects)
    for train, test in folds:
        weights = compute_class_weight("balanced", classes=class_ids, y=labels[train])
        forest = build_models()["random_forest"].set_params(
            warm_start=True, class_weight=dict(zip(class_ids, weights))
        )
        for index, count in enumerate(tree_counts):
            forest.set_params(n_estimators=count)
            forest.fit(features[train], labels[train])
            probabilities[index, test] = forest.predict_proba(features[test])
    return {
        "Log loss": [log_loss(labels, values, labels=class_ids) for values in probabilities],
        "Accuracy": [accuracy_score(labels, class_ids[values.argmax(axis=1)])
                     for values in probabilities],
    }
