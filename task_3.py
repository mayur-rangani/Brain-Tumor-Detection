
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

# Dataset path
BASE = Path("archive (2)/brisc2025")



classes = ["glioma", "meningioma", "pituitary", "no_tumor"]

counts = []

for category in classes:

    folder = BASE / "classification_task/train" / category

    count = len(list(folder.glob("*")))

    counts.append(count)

print("CLASS COUNTS:")
print(pd.Series(counts, index=classes))

plt.bar(classes, counts)
plt.title("Class Frequencies")
plt.ylabel("Number of Images")
plt.savefig("class_counts.png")
plt.show()




mask_folder = BASE / "segmentation_task"

masks = []

for file in mask_folder.rglob("*.png"):

    if "mask" in str(file).lower():
        masks.append(file)

print("Total Masks:", len(masks))




areas = []

for file in masks:

    mask = np.array(Image.open(file).convert("L"))

    area = np.sum(mask > 0) / mask.size * 100

    areas.append(area)

print("Average Tumor Area:", np.mean(areas) if areas else 0)

if areas:

    plt.hist(areas, bins=20)
    plt.title("Tumor Mask Area")
    plt.xlabel("Tumor Area (%)")
    plt.ylabel("Frequency")
    plt.savefig("mask_area.png")
    plt.show()




images = []

for file in mask_folder.rglob("*"):

    if file.suffix.lower() in [".jpg", ".jpeg"]:
        if "mask" not in str(file).lower():
            images.append(file)

intensities = []

for file in images:

    img = np.array(Image.open(file).convert("L"))

    intensities.append(img.mean())

print("Average Intensity:", np.mean(intensities) if intensities else 0)

if intensities:

    plt.hist(intensities, bins=20)
    plt.title("MRI Intensity Distribution")
    plt.xlabel("Mean Intensity")
    plt.ylabel("Frequency")
    plt.savefig("intensity.png")
    plt.show()




if images and masks:

    img = np.array(Image.open(images[0]).convert("L"))
    mask = np.array(Image.open(masks[0]).convert("L"))

    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap="gray")
    plt.title("MRI Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Tumor Mask")
    plt.axis("off")

  

empty_masks = 0
large_masks = 0

for file in masks:

    mask = np.array(Image.open(file).convert("L"))

    area = np.sum(mask > 0) / mask.size

    if area == 0:
        empty_masks += 1

    if area > 0.95:
        large_masks += 1

print("\nANNOTATION CHECK")
print("Empty Masks:", empty_masks)
print("Large Masks:", large_masks)




manifest = BASE / "manifest.csv"

if manifest.exists():

    df = pd.read_csv(manifest)

    print("\nMANIFEST COLUMNS:")
    print(df.columns.tolist())

    scanner = [
        col for col in df.columns
        if "scanner" in col.lower()
        or "manufacturer" in col.lower()
    ]

    print("Scanner Information:", scanner)

    if not scanner:
        print("Scanner details not available.")

print("\nWEEK 03 COMPLETED")
