
import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

CSV_PATH = "revision_results/perceptual_hash_matches.csv"
OUT_DIR = "revision_results/visual_verification"

os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Prioritize cross-partition matches
df = df.sort_values(
    ["cross_partition", "hash_distance"],
    ascending=[False, True]
).reset_index(drop=True)

for i, row in df.iterrows():

    with Image.open(row["image_1"]) as img:
        img1 = ImageOps.exif_transpose(img).convert("RGB")

    with Image.open(row["image_2"]) as img:
        img2 = ImageOps.exif_transpose(img).convert("RGB")

    fig, axes = plt.subplots(1, 2, figsize=(10, 6))

    axes[0].imshow(img1)
    axes[0].set_title(
        f"Group: {row['group_1']}\n"
        f"Partition: {row['partition_1']}"
    )
    axes[0].axis("off")

    axes[1].imshow(img2)
    axes[1].set_title(
        f"Group: {row['group_2']}\n"
        f"Partition: {row['partition_2']}"
    )
    axes[1].axis("off")

    cross = str(row["cross_partition"]).lower() == "true"

    status = (
        "CROSS-PARTITION MATCH"
        if cross else
        "WITHIN-PARTITION MATCH"
    )

    fig.suptitle(
        f"Pair {i + 1} | Class {row['class_1']}\n"
        f"Hash Distance: {row['hash_distance']}\n"
        f"{status}",
        fontsize=14,
        color="red" if cross else "black"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.85])

    filename = f"pair_{i + 1:02d}.png"

    plt.savefig(
        os.path.join(OUT_DIR, filename),
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Generated: {filename}")

print("\nVisual verification completed.")
print("Total image pairs:", len(df))
print("Saved in:", OUT_DIR)
