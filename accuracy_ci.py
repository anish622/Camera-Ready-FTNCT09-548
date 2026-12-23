import pandas as pd
import numpy as np
from pathlib import Path

folder = Path("grouped_results_revised")
rng = np.random.default_rng(42)

models = [
    "MobileNetV2",
    "ResNet50",
    "DenseNet121",
    "EfficientNetB0",
    "Xception",
    "InceptionV3"
]

results = []

for model in models:
    df = pd.read_csv(folder / model / "predictions.csv")

    df["correct"] = (df["label"] == df["prediction"]).astype(int)

    grouped = df.groupby("group").agg(
        correct=("correct", "sum"),
        total=("correct", "size")
    )

    hits = grouped["correct"].to_numpy()
    counts = grouped["total"].to_numpy()
    n = len(grouped)

    draws = rng.integers(n, size=(10000, n))

    scores = (
        hits[draws].sum(axis=1) /
        counts[draws].sum(axis=1)
    )

    low, high = np.percentile(scores, [2.5, 97.5])

    results.append({
        "Model": model,
        "Accuracy": df["correct"].mean() * 100,
        "CI_Lower": low * 100,
        "CI_Upper": high * 100,
        "Groups": n
    })

result = pd.DataFrame(results)

print(result.round(2).to_string(index=False))

result.to_csv(
    folder / "accuracy_confidence_intervals.csv",
    index=False
)