from pathlib import Path
from PIL import Image, ImageOps
import imagehash
import hashlib
import csv
from collections import Counter

# Dataset paths
ORIGINAL = Path(
    r"C:\Users\ASUS\Downloads\archive (5)\dataset"
)

EXTERNAL = Path(
    r"C:\Users\ASUS\OneDrive\Desktop\web design #gowda\ARECANUT-DATASET-main"
)

# Matching classes
CLASS_MAP = {
    "HEALTHY LEAF": 2,
    "HEALTHY NUT": 3,
    "KOLEROGA": 5,
    "YELLOW LEAF": 8
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THRESHOLD = 6

OUTPUT = Path("external_verification")
OUTPUT.mkdir(exist_ok=True)


def get_images(folder):
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


def md5_hash(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def perceptual_hashes(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")

        hashes = []

        for angle in [0, 90, 180, 270]:
            rotated = img.rotate(angle, expand=True)

            hashes.append(imagehash.phash(rotated))
            hashes.append(
                imagehash.phash(ImageOps.mirror(rotated))
            )

        return hashes


# Verify paths
if not ORIGINAL.is_dir():
    raise FileNotFoundError(f"Original dataset missing: {ORIGINAL}")

if not EXTERNAL.is_dir():
    raise FileNotFoundError(f"External dataset missing: {EXTERNAL}")

for folder in CLASS_MAP:
    if not (EXTERNAL / folder).is_dir():
        raise FileNotFoundError(f"Missing class folder: {folder}")


print("\n========== EXTERNAL DATASET COUNTS ==========")

for folder in sorted(EXTERNAL.iterdir()):
    if folder.is_dir():
        print(f"{folder.name}: {len(get_images(folder))}")


# Process original dataset
print("\nProcessing original dataset...")

original_records = []
original_md5 = {}
corrupted_original = []

for path in get_images(ORIGINAL):
    try:
        digest = md5_hash(path)

        if digest in original_md5:
            continue

        hashes = perceptual_hashes(path)

        original_md5[digest] = path
        original_records.append((path, hashes[0]))

    except Exception:
        corrupted_original.append(str(path))

if not original_records:
    raise RuntimeError("No valid original images found.")

print("Unique original images:", len(original_records))
print("Unreadable original images:", len(corrupted_original))


# Verify external images
print("\nChecking external images...")

eligible = []
overlaps = []
internal_candidates = []
corrupted = []

external_md5 = {}
external_records = []

counts = Counter()
exact_overlap = 0
near_overlap = 0
internal_duplicates = 0

for folder, label in CLASS_MAP.items():

    print(f"\nChecking {folder}...")

    for path in get_images(EXTERNAL / folder):

        counts[folder] += 1

        try:
            digest = md5_hash(path)
            hashes = perceptual_hashes(path)

        except Exception:
            corrupted.append(str(path))
            continue

        # Exact overlap with original dataset
        if digest in original_md5:
            exact_overlap += 1

            overlaps.append([
                str(path),
                str(original_md5[digest]),
                "Exact MD5",
                0
            ])

            continue

        # Near-duplicate overlap with original dataset
        best_distance = 65
        best_match = None

        for original_path, original_hash in original_records:

            distance = min(
                h - original_hash for h in hashes
            )

            if distance < best_distance:
                best_distance = distance
                best_match = original_path

        if best_distance <= THRESHOLD:

            near_overlap += 1

            overlaps.append([
                str(path),
                str(best_match),
                "Perceptual hash candidate",
                best_distance
            ])

            continue

        # Exact duplicates within external dataset
        if digest in external_md5:

            internal_duplicates += 1

            internal_candidates.append([
                str(path),
                str(external_md5[digest]),
                "Exact MD5",
                0
            ])

            continue

        # Near-duplicates within external dataset
        for previous_path, previous_hash in external_records:

            distance = min(
                h - previous_hash for h in hashes
            )

            if distance <= THRESHOLD:

                internal_candidates.append([
                    str(path),
                    str(previous_path),
                    "Perceptual hash candidate",
                    distance
                ])

        external_md5[digest] = path
        external_records.append((path, hashes[0]))

        eligible.append([str(path), label, folder])


# Save CSV reports
def save_csv(filename, headers, rows):
    with open(
        OUTPUT / filename,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


save_csv(
    "provisional_external_images.csv",
    ["image_path", "label", "class_name"],
    eligible
)

save_csv(
    "original_overlap_candidates.csv",
    ["external_image", "original_image", "type", "distance"],
    overlaps
)

save_csv(
    "external_duplicate_candidates.csv",
    ["image_1", "image_2", "type", "distance"],
    internal_candidates
)

save_csv(
    "corrupted_images.csv",
    ["image_path"],
    [[p] for p in corrupted]
)


# Final summary
print("\n========== VERIFICATION SUMMARY ==========")

print("Matching-class images:", sum(counts.values()))
print("Exact overlap with original:", exact_overlap)
print("Near-overlap candidates:", near_overlap)
print("Internal exact duplicates:", internal_duplicates)
print("Internal duplicate candidate pairs:", len(internal_candidates))
print("Corrupted external images:", len(corrupted))
print("Provisional eligible images:", len(eligible))

print("\n========== ELIGIBLE CLASS COUNTS ==========")

eligible_counts = Counter(row[2] for row in eligible)

for folder in CLASS_MAP:
    print(
        f"{folder}: "
        f"{eligible_counts[folder]} / {counts[folder]}"
    )

print("\nReports saved to:", OUTPUT.resolve())
print("Verification completed.")