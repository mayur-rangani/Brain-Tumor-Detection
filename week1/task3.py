
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

dataset_path = os.path.join("archive (2)", "brisc2025")

# Load manifest
df = pd.read_csv(os.path.join(dataset_path, "manifest.csv"))

print("WEEK 01 - FINAL VERIFICATION")
print("============================")



print("\n1. PATIENT ID VERIFICATION")

patient_columns = []

for col in df.columns:
    if "patient" in col.lower():
        patient_columns.append(col)

if len(patient_columns) > 0:
    print("Patient ID columns found:", patient_columns)
    print(df[patient_columns].head())
else:
    print("Patient ID column not available in manifest.")
    print("Patient-level verification cannot be completed.")



print("\n2. MRI AND MASK VISUAL INSPECTION")

segmentation = df[df["task"] == "segmentation"].copy()

segmentation["is_mask"] = (
    segmentation["is_mask"].astype(str).str.lower() == "true"
)

masks = segmentation[segmentation["is_mask"] == True]

categories = ["glioma", "meningioma", "pituitary"]

results = []

for category in categories:

    sample = masks[masks["tumor_label"] == category]

    if sample.empty:
        print(category, "- No mask found")
        continue

    row = sample.iloc[0]

    image_path = os.path.join(
        dataset_path, str(row["linked_image"])
    )

    mask_path = os.path.join(
        dataset_path, str(row["relative_path"])
    )

    if not os.path.exists(image_path) or not os.path.exists(mask_path):
        print(category, "- Missing image or mask")
        continue

    image = np.array(
        Image.open(image_path).convert("L")
    )

    mask = np.array(
        Image.open(mask_path).convert("L")
    )

    if image.shape != mask.shape:
        print(category, "- Dimension mismatch")
        results.append([category, "Failed", "Not inspected"])
        continue

    tumor_region = mask > 0

    tumor_pixels = np.count_nonzero(tumor_region)

    total_pixels = mask.size

    tumor_percentage = (
        tumor_pixels / total_pixels
    ) * 100

    print("\nCategory:", category)
    print("MRI Dimensions:", image.shape)
    print("Mask Dimensions:", mask.shape)
    print("Mask Values:", np.unique(mask))
    print("Tumor Pixels:", tumor_pixels)
    print("Tumor Region Percentage:", round(tumor_percentage, 2), "%")

    plt.figure(figsize=(13, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image, cmap="gray")
    plt.title(category + " - MRI")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Segmentation Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image, cmap="gray")
    plt.imshow(
        np.ma.masked_where(
            ~tumor_region, tumor_region
        ),
        cmap="Reds",
        alpha=0.5
    )
    plt.title("MRI + Mask Overlay")
    plt.axis("off")

    plt.tight_layout()

    
    output_path = category + "_alignment.png"
    plt.savefig(output_path, dpi=150)
    plt.show()

    results.append([
        category,
        "Pass - Dimensions Match",
        "Visual inspection required"
    ])


result_df = pd.DataFrame(
    results,
    columns=[
        "Tumor Category",
        "Dimension Check",
        "Visual Alignment Status"
    ]
)

result_df.to_csv(
    "week01_visual_verification.csv",
    index=False
)

print("\n3. VERIFICATION SUMMARY")
print(result_df)

print("\nReport saved successfully!")
print("Week 01 verification script completed.")
