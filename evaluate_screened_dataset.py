from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

from tensorflow.keras.applications import (
    resnet50, xception, inception_v3,
    densenet, mobilenet_v2, efficientnet
)

# ================= PATHS =================

DATASET = Path(
    r"C:\Users\ASUS\OneDrive\avearge.java\final_screened_test_dataset"
)

PROJECT = Path(__file__).resolve().parent

MODEL_DIR = PROJECT / "grouped_results_revised"
OUTPUT_DIR = PROJECT / "screened_test_results"

OUTPUT_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# ================= CLASS MAPPING =================

CLASS_NAMES = [
    "Bud borer",
    "Healthy foot",
    "Healthy leaf",
    "Healthy nut",
    "Healthy trunk",
    "Mahali Koleroga",
    "Stem cracking",
    "Stem bleeding",
    "Yellow leaf disease"
]

EXPECTED_COUNTS = {
    2: 19,
    3: 47,
    4: 113,
    5: 208,
    6: 61,
    8: 182
}

TEST_CLASSES = list(EXPECTED_COUNTS.keys())

# ================= MODELS =================

MODELS = {
    "ResNet50": resnet50.preprocess_input,
    "Xception": xception.preprocess_input,
    "InceptionV3": inception_v3.preprocess_input,
    "DenseNet121": densenet.preprocess_input,
    "MobileNetV2": mobilenet_v2.preprocess_input,
    "EfficientNetB0": efficientnet.preprocess_input
}

# ================= LOAD DATASET =================

paths = []
labels = []

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

print("\nDATASET VERIFICATION")
print("=" * 60)

for label, expected in EXPECTED_COUNTS.items():

    folder = DATASET / str(label)

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    images = sorted([
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ])

    print(f"{CLASS_NAMES[label]}: {len(images)} images")

    if len(images) != expected:
        raise ValueError(
            f"Class {label}: Expected {expected}, "
            f"found {len(images)}"
        )

    for image in images:
        paths.append(str(image))
        labels.append(label)

y_true = np.array(labels)

assert len(paths) == 630

print(f"\nTotal test images: {len(paths)}")

# Verify all saved models exist

for name in MODELS:
    model_path = MODEL_DIR / name / f"{name}_final.keras"

    if not model_path.exists():
        raise FileNotFoundError(model_path)

# ================= PREPROCESSING =================

def make_dataset(preprocess):

    ds = tf.data.Dataset.from_tensor_slices(paths)

    def load_image(path):

        image = tf.io.read_file(path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(image, IMG_SIZE)

        return preprocess(image)

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return ds.batch(BATCH_SIZE).prefetch(
        tf.data.AUTOTUNE
    )

# ================= EVALUATION =================

results = []
class_results = []

for name, preprocess in MODELS.items():

    print("\n" + "=" * 60)
    print(f"TESTING: {name}")
    print("=" * 60)

    tf.keras.backend.clear_session()

    model_path = MODEL_DIR / name / f"{name}_final.keras"

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    dataset = make_dataset(preprocess)

    probabilities = model.predict(dataset, verbose=1)

    assert probabilities.shape == (630, 9)
    assert np.isfinite(probabilities).all()

    # Preserve all nine output classes
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=TEST_CLASSES,
            zero_division=0
        )
    )

    correct = int(np.sum(y_true == y_pred))

    results.append({
        "Model": name,
        "Images": len(y_true),
        "Correct": correct,
        "Accuracy (%)": accuracy * 100,
        "Macro Precision (%)": precision.mean() * 100,
        "Macro Recall (%)": recall.mean() * 100,
        "Macro F1 (%)": f1.mean() * 100
    })

    # ================= CLASS-WISE RESULTS =================

    for i, label in enumerate(TEST_CLASSES):

        mask = y_true == label

        hits = int(np.sum(y_pred[mask] == label))
        total = int(mask.sum())

        ci = binomtest(
            hits, total
        ).proportion_ci(
            confidence_level=0.95,
            method="exact"
        )

        class_results.append({
            "Model": name,
            "Class ID": label,
            "Class": CLASS_NAMES[label],
            "Support": total,
            "Correct": hits,
            "Precision (%)": precision[i] * 100,
            "Recall (%)": recall[i] * 100,
            "F1 (%)": f1[i] * 100,
            "Recall CI Lower (%)": ci.low * 100,
            "Recall CI Upper (%)": ci.high * 100
        })

    # ================= SAVE PREDICTIONS =================

    model_output = OUTPUT_DIR / name
    model_output.mkdir(exist_ok=True)

    predictions = pd.DataFrame({
        "path": paths,
        "label": y_true,
        "prediction": y_pred,
        "actual_class": [
            CLASS_NAMES[i] for i in y_true
        ],
        "predicted_class": [
            CLASS_NAMES[i] for i in y_pred
        ],
        "confidence": probabilities.max(axis=1),
        "correct": y_true == y_pred
    })

    for c in range(9):
        predictions[f"probability_{c}"] = probabilities[:, c]

    predictions.to_csv(
        model_output / "predictions.csv",
        index=False
    )

    # ================= CONFUSION MATRIX =================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(9))
    )

    # Six actual classes, nine predicted classes
    cm = cm[TEST_CLASSES, :]

    pd.DataFrame(
        cm,
        index=[CLASS_NAMES[i] for i in TEST_CLASSES],
        columns=CLASS_NAMES
    ).to_csv(model_output / "confusion_matrix.csv")

    plt.figure(figsize=(12, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=[
            CLASS_NAMES[i] for i in TEST_CLASSES
        ]
    )

    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title(f"{name} - Screened Test Dataset")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        model_output / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print(f"\nCorrect: {correct}/{len(y_true)}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro-F1: {f1.mean() * 100:.2f}%")

    # Save results after each model
    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "screened_results.csv",
        index=False
    )

    pd.DataFrame(class_results).to_csv(
        OUTPUT_DIR / "screened_class_results.csv",
        index=False
    )

    del model

# ================= FINAL RESULTS =================

summary = pd.DataFrame(results)

summary = summary.sort_values(
    "Accuracy (%)",
    ascending=False
)

summary.to_csv(
    OUTPUT_DIR / "screened_results.csv",
    index=False
)

print("\n" + "=" * 100)
print("FINAL SCREENED DATASET EVALUATION")
print("=" * 100)

print(summary.round(2).to_string(index=False))

print(f"\nResults saved to: {OUTPUT_DIR}")

print(
    "\nNote: Supplementary six-class evaluation "
    "using nine-class model outputs. "
    "Independent collection provenance is unverified."
)