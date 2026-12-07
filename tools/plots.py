import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score

from tools.pamap2 import ACTIVITIES


MODEL_NAMES = {
    "logistic_regression": "Логистическая регрессия",
    "random_forest": "Случайный лес",
}


def plot_window_counts(labels, subjects, all_subjects):
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    bottom = np.zeros(len(all_subjects), dtype=int)
    for code, activity in ACTIVITIES.items():
        counts = [np.count_nonzero((subjects == subject) & (labels == code))
                  for subject in all_subjects]
        ax.bar(all_subjects, counts, bottom=bottom, label=activity)
        bottom += counts
    ax.set(ylabel="Пригодные окна")
    ax.tick_params(axis="x", labelrotation=25)
    ax.legend(ncols=2)
    return fig


def plot_f1(labels, predictions, scores):
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    positions = np.arange(len(ACTIVITIES) + 1)
    width = 0.8 / len(predictions)
    for index, (name, predicted) in enumerate(predictions.items()):
        by_class = f1_score(labels, predicted, labels=list(ACTIVITIES), average=None)
        offset = (index - (len(predictions) - 1) / 2) * width
        bars = ax.bar(positions + offset, [*by_class, scores[name]], width,
                      label=MODEL_NAMES[name])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    ax.set_xticks(positions, [*ACTIVITIES.values(), "Macro-F1"], rotation=15)
    ax.set(ylim=(0, 1.08), ylabel="F1")
    ax.legend(loc="lower left")
    return fig


def plot_confusion(labels, predicted, name):
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    display = ConfusionMatrixDisplay.from_predictions(
        labels, predicted, labels=list(ACTIVITIES), display_labels=list(ACTIVITIES.values()),
        normalize="true", values_format=".2f", xticks_rotation=25, colorbar=False, ax=ax,
    )
    display.im_.set_clim(0, 1)
    ax.set(title=MODEL_NAMES[name], xlabel="Предсказанный класс", ylabel="Истинный класс")
    return fig


def plot_subject_scores(labels, predictions, subjects):
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    for name, predicted in predictions.items():
        scores = []
        for subject in np.unique(subjects):
            mask = subjects == subject
            scores.append(f1_score(labels[mask], predicted[mask], average="macro",
                                   labels=np.unique(labels[mask]), zero_division=0))
        ax.plot(np.unique(subjects), scores, marker="o", label=MODEL_NAMES[name])
    ax.set(ylabel="Macro-F1 по классам участника", ylim=(0, 1.05))
    ax.legend(loc="lower left")
    return fig


def plot_common_errors(labels, predictions):
    fig = Figure(figsize=(9, 5), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    class_ids = list(ACTIVITIES)
    for ax, (name, predicted) in zip(axes, predictions.items()):
        matrix = confusion_matrix(labels, predicted, labels=class_ids)
        np.fill_diagonal(matrix, 0)
        top_indices = np.argsort(matrix, axis=None)[-3:]
        pairs = list(zip(*np.unravel_index(top_indices, matrix.shape)))
        counts = [matrix[actual, guess] for actual, guess in pairs]
        captions = [f"{ACTIVITIES[class_ids[actual]]} → {ACTIVITIES[class_ids[guess]]}"
                    for actual, guess in pairs]
        bars = ax.barh(captions, counts)
        ax.bar_label(bars, padding=4)
        ax.set_title(MODEL_NAMES[name], loc="left")
        ax.margins(x=0.15)
    axes[-1].set_xlabel("Число ошибочных предсказаний")
    return fig


def plot_forest_progress(tree_counts, metrics):
    fig = Figure(figsize=(9, 3.8), layout="constrained")
    for ax, (name, values) in zip(fig.subplots(1, 2), metrics.items()):
        ax.plot(tree_counts, values, marker="o")
        ax.set(xlabel="Число деревьев", ylabel=name)
        ax.grid(alpha=0.25)
    return fig
