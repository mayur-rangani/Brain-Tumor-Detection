
import os
import random
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.model_selection import train_test_split


DATA_PATH = r"C:\Users\MAYUR\OneDrive\Desktop\Brain Tumor Detection\archive (2)\brisc2025"

MANIFEST_PATH = os.path.join(DATA_PATH, "manifest.csv")

OUTPUT_PATH = r"C:\Users\MAYUR\OneDrive\Desktop\Brain Tumor Detection\week2\output"

IMAGE_SIZE = (224, 224)
RANDOM_STATE = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

os.makedirs(OUTPUT_PATH, exist_ok=True)



df = pd.read_csv(MANIFEST_PATH)

df["is_mask"] = (
    df["is_mask"].astype(str).str.lower().isin(["true", "1", "yes"])
)

images = df[df["is_mask"] == False].copy()

images = images.dropna(subset=["relative_path", "split", "tumor_label"])

images["relative_path"] = images["relative_path"].astype(str).str.replace("\\", "/", regex=False)

print("\nDATASET INFORMATION")

print("Total image records:", len(images))
print(images["task"].value_counts())



official_train = images[
    images["split"].astype(str).str.lower() == "train"
].copy()

test_data = images[
    images["split"].astype(str).str.lower() == "test"
].copy()

try:
    train_data, validation_data = train_test_split(
        official_train,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=official_train["tumor_label"]
    )

except ValueError:
    print("\nWarning: Stratification not possible. Using random split.")

    train_data, validation_data = train_test_split(
        official_train,
        test_size=0.15,
        random_state=RANDOM_STATE
    )

train_data = train_data.copy()
validation_data = validation_data.copy()
test_data = test_data.copy()

train_data["new_split"] = "train"
validation_data["new_split"] = "validation"
test_data["new_split"] = "test"

train_data.to_csv(
    os.path.join(OUTPUT_PATH, "train_manifest.csv"), index=False
)

validation_data.to_csv(
    os.path.join(OUTPUT_PATH, "validation_manifest.csv"), index=False
)

test_data.to_csv(
    os.path.join(OUTPUT_PATH, "test_manifest.csv"), index=False
)

print("\nSPLIT INFORMATION")
print("Training images:", len(train_data))
print("Validation images:", len(validation_data))
print("Testing images:", len(test_data))

print("\nPatient-disjoint splitting cannot be verified because patient IDs are absent from the manifest.")



mask_data = df[df["is_mask"] == True].copy()

mask_map = {}

for _, row in mask_data.iterrows():

    mask_name = os.path.splitext(
        os.path.basename(str(row["relative_path"]).replace("\\", "/"))
    )[0]

    mask_map[mask_name] = row["relative_path"]

    linked = row.get("linked_image")

    if pd.notna(linked):
        linked_name = os.path.splitext(
            os.path.basename(str(linked).replace("\\", "/"))
        )[0]

        mask_map[linked_name] = row["relative_path"]




def get_path(relative_path):

    relative_path = str(relative_path).replace("\\", "/")

    return os.path.join(DATA_PATH, relative_path)


def load_image(path):

    image = Image.open(path).convert("L")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    return np.array(image, dtype=np.float32)


def load_mask(path):

    mask = Image.open(path).convert("L")

    mask = mask.resize(
        IMAGE_SIZE,
        Image.Resampling.NEAREST
    )

    return np.array(mask, dtype=np.uint8)




pixel_sum = 0
pixel_square_sum = 0
pixel_count = 0

for i, (_, row) in enumerate(train_data.iterrows()):

    path = get_path(row["relative_path"])

    image = load_image(path)

    pixel_sum += np.sum(image)
    pixel_square_sum += np.sum(image ** 2)
    pixel_count += image.size

    if (i + 1) % 500 == 0:
        print("Normalization images processed:", i + 1)

mean = pixel_sum / pixel_count

variance = (pixel_square_sum / pixel_count) - (mean ** 2)

std = np.sqrt(max(variance, 0))

if std == 0:
    std = 1

print("Training Mean:", mean)
print("Training Standard Deviation:", std)

normalization = {
    "mean": float(mean),
    "std": float(std),
    "image_size": IMAGE_SIZE,
    "random_state": RANDOM_STATE
}

with open(
    os.path.join(OUTPUT_PATH, "normalization.json"), "w"
) as file:

    json.dump(normalization, file, indent=4)



def augment_image(image, mask=None):

    if random.random() > 0.5:

        image = np.fliplr(image)

        if mask is not None:
            mask = np.fliplr(mask)

    if random.random() > 0.5:

        image = np.flipud(image)

        if mask is not None:
            mask = np.flipud(mask)

    if random.random() > 0.5:

        image = np.rot90(image)

        if mask is not None:
            mask = np.rot90(mask)

    image = np.ascontiguousarray(image)

    if mask is not None:
        mask = np.ascontiguousarray(mask)

    return image, mask




def process_data(data, split_name):

    image_folder = os.path.join(
        OUTPUT_PATH, split_name, "images"
    )

    mask_folder = os.path.join(
        OUTPUT_PATH, split_name, "masks"
    )

    os.makedirs(image_folder, exist_ok=True)
    os.makedirs(mask_folder, exist_ok=True)

    for i, (_, row) in enumerate(data.iterrows()):

        image_path = get_path(row["relative_path"])

        try:

            image = load_image(image_path)

            normalized_image = (image - mean) / std

            file_name = os.path.splitext(
                os.path.basename(row["relative_path"])
            )[0]

            np.save(
                os.path.join(image_folder, file_name + ".npy"),
                normalized_image.astype(np.float32)
            )

            mask_path = mask_map.get(file_name)

            mask = None

            if mask_path is not None and row["task"] == "segmentation":

                full_mask_path = get_path(mask_path)

                if os.path.exists(full_mask_path):

                    mask = load_mask(full_mask_path)

                    np.save(
                        os.path.join(mask_folder, file_name + ".npy"),
                        mask
                    )

            if split_name == "train":

                augmented_image, augmented_mask = augment_image(
                    normalized_image.copy(),
                    mask.copy() if mask is not None else None
                )

                np.save(
                    os.path.join(
                        image_folder,
                        file_name + "_aug.npy"
                    ),
                    augmented_image.astype(np.float32)
                )

                if augmented_mask is not None:

                    np.save(
                        os.path.join(
                            mask_folder,
                            file_name + "_aug.npy"
                        ),
                        augmented_mask
                    )

            if (i + 1) % 500 == 0:

                print(
                    split_name,
                    "processed:",
                    i + 1,
                    "/",
                    len(data)
                )

        except Exception as error:

            print("Error:", row["relative_path"], error)




print("\nPROCESSING TRAINING DATA")
process_data(train_data, "train")

print("\nPROCESSING VALIDATION DATA")
process_data(validation_data, "validation")

print("\nPROCESSING TEST DATA")
process_data(test_data, "test")




sample_rows = train_data.head(5)

fig, axes = plt.subplots(2, 5, figsize=(15, 6))

for i, (_, row) in enumerate(sample_rows.iterrows()):

    original_path = get_path(row["relative_path"])

    original = load_image(original_path)

    file_name = os.path.splitext(
        os.path.basename(row["relative_path"])
    )[0]

    processed_path = os.path.join(
        OUTPUT_PATH, "train", "images", file_name + ".npy"
    )

    processed = np.load(processed_path)

    axes[0, i].imshow(original, cmap="gray")
    axes[0, i].set_title("Before")

    axes[1, i].imshow(processed, cmap="gray")
    axes[1, i].set_title("After")

    axes[0, i].axis("off")
    axes[1, i].axis("off")

plt.tight_layout()

grid_path = os.path.join(
    OUTPUT_PATH, "before_after_grid.png"
)

plt.savefig(grid_path)
plt.close()




print("\nWEEK 02 PREPROCESSING COMPLETED")

print("Train:", len(train_data))
print("Validation:", len(validation_data))
print("Test:", len(test_data))

print("Normalization Mean:", mean)
print("Normalization Std:", std)

print("\nOutput folder:", OUTPUT_PATH)
print("Before/After grid:", grid_path)

print("\nNOTE:")
print("Patient-disjoint splitting is not verified because patient IDs are unavailable.")
