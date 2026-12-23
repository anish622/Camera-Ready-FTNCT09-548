from pathlib import Path
import pandas as pd

FOLDER = Path("external_verification")

images = pd.read_csv(
    FOLDER / "provisional_external_images.csv"
)

duplicates = pd.read_csv(
    FOLDER / "external_duplicate_candidates.csv"
)

# Track related images
parent = {
    path: path for path in images["image_path"]
}


def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]


def union(a, b):
    root_a = find(a)
    root_b = find(b)

    if root_a != root_b:
        parent[root_b] = root_a


# Group potential near-duplicates
for _, row in duplicates.iterrows():

    a = row["image_1"]
    b = row["image_2"]

    if a in parent and b in parent:
        union(a, b)


images["source_group"] = images["image_path"].apply(find)

# Identify groups with conflicting class labels
conflicting_groups = (
    images.groupby("source_group")["label"]
    .nunique()
)

conflicting_groups = conflicting_groups[
    conflicting_groups > 1
].index

# Exclude ambiguous groups
valid = images[
    ~images["source_group"].isin(conflicting_groups)
].copy()

# Keep one representative per group
final = (
    valid.sort_values("image_path")
    .drop_duplicates(subset="source_group")
    .reset_index(drop=True)
)

# Save final external test set
final.to_csv(
    FOLDER / "final_external_test.csv",
    index=False
)

print("\n========== FINAL EXTERNAL DATASET ==========")

print("Initial matching-class images: 200")
print("Provisional eligible images:", len(images))
print("Conflicting groups:", len(conflicting_groups))
print("Additional images excluded:", len(images) - len(final))
print("Final external test images:", len(final))

print("\n========== FINAL CLASS COUNTS ==========")

for name, count in final["class_name"].value_counts().items():
    print(f"{name}: {count}")

print("\nSaved: external_verification/final_external_test.csv")