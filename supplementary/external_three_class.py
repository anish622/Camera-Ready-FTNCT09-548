from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

folder = Path("external_evaluation_results")
results = []

for file in sorted(folder.glob("*/predictions.csv")):

    data = pd.read_csv(file)

    # Exclude Yellow leaf ground-truth images
    data = data[data["label"].isin([2, 3, 5])]

    assert len(data) == 70

    y_true = data["label"]
    y_pred = data["prediction"]

    results.append({
        "Model": file.parent.name,
        "Images": len(data),
        "Accuracy (%)": accuracy_score(
            y_true, y_pred
        ) * 100,
        "Macro-F1 (%)": f1_score(
            y_true, y_pred,
            labels=[2, 3, 5],
            average="macro",
            zero_division=0
        ) * 100
    })

results = pd.DataFrame(results)

results.to_csv(
    folder / "three_class_results.csv",
    index=False
)

print(results.round(2).to_string(index=False))