from pathlib import Path

import numpy as np


ACTIVITIES = {4: "Ходьба", 5: "Бег", 12: "Подъём по лестнице", 13: "Спуск по лестнице"}
WINDOW_SIZE = 200
MAX_TIME_GAP = 0.015
DEFAULT_PROTOCOL = (
    Path(__file__).resolve().parents[1]
    / "pamap2+physical+activity+monitoring"
    / "PAMAP2_Dataset"
    / "PAMAP2_Dataset"
    / "Protocol"
)
# Zero-based columns: timestamp, label, ankle ±16 g acceleration and gyroscope.
COLUMNS = (0, 1, 38, 39, 40, 44, 45, 46)


def read_recording(path):
    return np.loadtxt(path, usecols=COLUMNS, ndmin=2)


def time_breaks(timestamps):
    intervals = np.diff(timestamps)
    return (intervals <= 0) | (intervals > MAX_TIME_GAP) | ~np.isfinite(intervals)


class WindowFeatures:
    @staticmethod
    def transform(windows):
        return np.concatenate(
            (
                windows.mean(axis=1),
                windows.std(axis=1),
                np.ptp(windows, axis=1),
                np.sqrt(np.mean(np.square(windows), axis=1)),
            ),
            axis=1,
        )


class Pamap2Dataset:
    def __init__(self, protocol: Path):
        self.files = sorted(protocol.glob("subject*.dat"))
        if not self.files:
            raise ValueError(f"В {protocol} нет файлов subject*.dat")

    def windows(self):
        for path in self.files:
            recording = read_recording(path)
            timestamps, labels = recording[:, :2].T
            cuts = np.flatnonzero((labels[1:] != labels[:-1]) | time_breaks(timestamps)) + 1
            for segment in np.split(recording, cuts):
                if len(segment) < WINDOW_SIZE or segment[0, 1] not in ACTIVITIES:
                    continue
                count = len(segment) // WINDOW_SIZE
                windows = segment[:count * WINDOW_SIZE].reshape(count, WINDOW_SIZE, 8)
                valid = np.isfinite(windows).all(axis=(1, 2))
                yield path.stem, int(segment[0, 1]), windows[valid, :, 2:]

    def load(self):
        features, labels, subjects = [], [], []
        for subject, label, windows in self.windows():
            if len(windows):
                features.append(WindowFeatures.transform(windows))
                labels.extend([label] * len(windows))
                subjects.extend([subject] * len(windows))
        if not features:
            raise ValueError("Нет пригодных двухсекундных окон")
        return np.concatenate(features), np.array(labels), np.array(subjects)
