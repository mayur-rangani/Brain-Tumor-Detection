
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

dataset_path = os.path.join("archive (2)", "brisc2025")

manifest_path = os.path.join(dataset_path, "manifest.csv")
df = pd.read_csv(manifest_path)

segmentation = df[df["task"] == "segmentation"].copy()

segmentation["is_mask"] = (
    segmentation["is_mask"].astype(str).str.lower() == "true"
)

masks = segmentation[segmentation["is_mask"] == True]

categories = ["glioma", "meningioma", "pituitary"]

print("MRI AND MASK ALIGNMENT CHECK")
print("============================")

for category in categories:

    sample = masks[masks["tumor_label"] == category]

    if sample.empty:
        print(category, "- No mask found")
        continue

    row = sample.iloc[0]

    mask_path = os.path.join(
        dataset_path,
        str(row["relative_path"])
    )

    image_path = os.path.join(
        dataset_path,
        str(row["linked_image"])
    )

    if not os.path.exists(image_path) or not os.path.exists(mask_path):
        print(category, "- Image or mask file missing")
        continue

    image = np.array(Image.open(image_path).convert("L"))
    mask = np.array(Image.open(mask_path).convert("L"))

    print("\nTumor Category:", category)
    print("MRI Shape:", image.shape)
    print("Mask Shape:", mask.shape)
    print("Mask Values:", np.unique(mask))
    print("Tumor Pixels:", np.count_nonzero(mask))

    if image.shape != mask.shape:
        print("Alignment Check: FAILED - Different dimensions")
        continue

    print("Alignment Check: Dimensions match")

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image, cmap="gray")
    plt.title(category + " - MRI Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Segmentation Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image, cmap="gray")
    plt.imshow(
        np.ma.masked_where(mask == 0, mask),
        cmap="Reds",
        alpha=0.5
    )
    plt.title("MRI + Mask Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
