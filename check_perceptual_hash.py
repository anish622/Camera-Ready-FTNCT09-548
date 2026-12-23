
import os
import hashlib
import imagehash
import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

TRAIN = r"C:\Users\ASUS\Downloads\archive (5)\dataset\train"
TEST = r"C:\Users\ASUS\Downloads\archive (5)\dataset\test"

OUT_DIR = "revision_results"
THRESHOLD = 6

os.makedirs(OUT_DIR, exist_ok=True)

records = []
seen_hashes = set()

classes = sorted(os.listdir(TRAIN))

# 1. Reconstruct the original dataset
for label, class_name in enumerate(classes):
    for base in (TRAIN, TEST):
        folder = os.path.join(base, class_name)

        if not os.path.isdir(folder):
            continue

        for filename in sorted(os.listdir(folder)):
            path = os.path.join(folder, filename)

            with open(path, "rb") as f:
                md5 = hashlib.md5(f.read()).hexdigest()

            if md5 in seen_hashes:
                continue

            seen_hashes.add(md5)

            if "_original_" in filename:
                source = filename.split(
                    "_original_"
                )[1].split(".jpg")[0]
            else:
                source = filename

            records.append({
                "path": path,
                "class": class_name,
                "label": label,
                "group": f"{class_name}::{source}"
            })

df = pd.DataFrame(records)

print("Unique images:", len(df))
print("Original source groups:", df["group"].nunique())

# 2. Reconstruct the original held-out split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

dev_idx, test_idx = next(
    splitter.split(
        df["path"],
        df["label"],
        df["group"]
    )
)

df["partition"] = "development"
df.loc[test_idx, "partition"] = "held_out_test"

print("Development images:", len(dev_idx))
print("Held-out test images:", len(test_idx))

df.to_csv(
    os.path.join(OUT_DIR, "original_split.csv"),
    index=False
)

# 3. Generate perceptual hashes
# Include rotated and mirrored versions

print("\nGenerating perceptual hashes...")

hashes = []

for i, row in df.iterrows():

    with Image.open(row["path"]) as img:
        img = img.convert("RGB")

        variants = []

        for angle in (0, 90, 180, 270):
            rotated = img.rotate(angle, expand=True)

            variants.append(imagehash.phash(rotated))
            variants.append(
                imagehash.phash(ImageOps.mirror(rotated))
            )

        hashes.append(variants)

    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1}/{len(df)} images")

# 4. Compare images belonging to different groups

print("\nChecking visually similar images...")

matches = []

for i in range(len(df)):
    for j in range(i + 1, len(df)):

        if df.at[i, "group"] == df.at[j, "group"]:
            continue

        distance = min(
            hashes[i][0] - h
            for h in hashes[j]
        )

        if distance <= THRESHOLD:

            matches.append({
                "image_1": df.at[i, "path"],
                "image_2": df.at[j, "path"],
                "class_1": df.at[i, "class"],
                "class_2": df.at[j, "class"],
                "group_1": df.at[i, "group"],
                "group_2": df.at[j, "group"],
                "partition_1": df.at[i, "partition"],
                "partition_2": df.at[j, "partition"],
                "hash_distance": distance,
                "cross_partition": (
                    df.at[i, "partition"]
                    != df.at[j, "partition"]
                )
            })

    if (i + 1) % 100 == 0:
        print(f"Compared {i + 1}/{len(df)} images")

# 5. Save results

columns = [
    "image_1", "image_2",
    "class_1", "class_2",
    "group_1", "group_2",
    "partition_1", "partition_2",
    "hash_distance", "cross_partition"
]

results = pd.DataFrame(matches, columns=columns)

results.to_csv(
    os.path.join(OUT_DIR, "perceptual_hash_matches.csv"),
    index=False
)

cross = results[results["cross_partition"] == True]

cross.to_csv(
    os.path.join(OUT_DIR, "cross_partition_matches.csv"),
    index=False
)

print("\n" + "=" * 50)
print("PERCEPTUAL HASH ANALYSIS RESULTS")
print("=" * 50)

print("Total unique images:", len(df))
print("Source groups:", df["group"].nunique())
print("Hash distance threshold:", THRESHOLD)
print("Potential similar pairs:", len(results))
print("Cross-partition candidate pairs:", len(cross))

print("\nResults saved in:", OUT_DIR)
print("Analysis completed.")
