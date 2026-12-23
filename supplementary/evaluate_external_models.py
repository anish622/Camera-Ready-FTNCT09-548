from pathlib import Path
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.applications import (
    resnet50, xception, inception_v3,
    densenet, mobilenet_v2, efficientnet
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix
)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# Paths
MODEL_DIR = Path("grouped_results_revised")

TEST_CSV = Path(
    "external_verification/final_external_test.csv"
)

OUTPUT = Path("external_evaluation_results")
OUTPUT.mkdir(exist_ok=True)

# Original nine classes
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

# Classes represented in external dataset
EXTERNAL_LABELS = [2, 3, 5, 8]

MODELS = {
    "ResNet50": resnet50.preprocess_input,
    "Xception": xception.preprocess_input,
    "InceptionV3": inception_v3.preprocess_input,
    "DenseNet121": densenet.preprocess_input,
    "MobileNetV2": mobilenet_v2.preprocess_input,
    "EfficientNetB0": efficientnet.preprocess_input
}

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# Load external test records
data = pd.read_csv(TEST_CSV)

paths = data["image_path"].astype(str).tolist()
y_true = data["label"].to_numpy(dtype=int)

assert len(data) == 120
assert set(y_true) == set(EXTERNAL_LABELS)
assert data["image_path"].is_unique

print("\n========== EXTERNAL EVALUATION ==========")
print("Test images:", len(data))
print("Represented classes:", len(EXTERNAL_LABELS))

# Load images
def load_image(path):
    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)

    return image


raw_images = np.stack([
    load_image(path).numpy()
    for path in paths
])

results = []
class_results = []

# Evaluate all six saved models
for name, preprocess in MODELS.items():

    print(f"\n========== {name} ==========")

    tf.keras.backend.clear_session()

    model_path = MODEL_DIR / name / f"{name}_final.keras"

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # Original model-specific preprocessing
    X = preprocess(raw_images.copy())

    probabilities = model.predict(
        X,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    assert probabilities.shape == (len(data), 9)
    assert np.isfinite(probabilities).all()

    # Retain all nine possible predictions
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=EXTERNAL_LABELS,
        average="macro",
        zero_division=0
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=EXTERNAL_LABELS,
            zero_division=0
        )
    )

    outside_classes = int(
        np.sum(~np.isin(y_pred, EXTERNAL_LABELS))
    )

    results.append({
        "model": name,
        "test_images": len(y_true),
        "correct": int(np.sum(y_true == y_pred)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "outside_class_predictions": outside_classes
    })

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro-F1: {macro_f1 * 100:.2f}%")
    print(f"Correct: {np.sum(y_true == y_pred)}/{len(y_true)}")

    # Class-wise results
    for i, label in enumerate(EXTERNAL_LABELS):

        class_results.append({
            "model": name,
            "label": label,
            "class_name": CLASS_NAMES[label],
            "precision": precision[i],
            "recall": recall[i],
            "f1": f1[i],
            "support": support[i]
        })

    # Model output folder
    model_output = OUTPUT / name
    model_output.mkdir(exist_ok=True)

    # Save individual predictions
    predictions = data.copy()

    predictions["prediction"] = y_pred

    predictions["predicted_class"] = [
        CLASS_NAMES[i] for i in y_pred
    ]

    predictions["confidence"] = np.max(
        probabilities, axis=1
    )

    predictions["correct"] = y_true == y_pred

    predictions.to_csv(
        model_output / "predictions.csv",
        index=False
    )

    # Confusion matrix: 4 actual classes, 9 predictions
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(9))
    )

    cm = cm[EXTERNAL_LABELS, :]

    plt.figure(figsize=(12, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=[
            CLASS_NAMES[i] for i in EXTERNAL_LABELS
        ]
    )

    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title(f"{name} - External Evaluation")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        model_output / "confusion_matrix.png",
        dpi=200
    )

    plt.close()

    del model

# Save final results
summary = pd.DataFrame(results)

summary.to_csv(
    OUTPUT / "external_results.csv",
    index=False
)

pd.DataFrame(class_results).to_csv(
    OUTPUT / "external_class_results.csv",
    index=False
)

print("\n========== FINAL EXTERNAL RESULTS ==========")

display = summary[
    ["model", "correct", "accuracy", "macro_f1"]
].copy()

display["accuracy"] *= 100
display["macro_f1"] *= 100

print(display.to_string(index=False))

print("\nResults saved to:", OUTPUT.resolve())
print("External evaluation completed.")