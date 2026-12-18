
import os
import pandas as pd
from PIL import Image

dataset_path = r"archive (2)\brisc2025"

manifest_path = os.path.join(dataset_path, "manifest.csv")
df = pd.read_csv(manifest_path)

df["relative_path"] = df["relative_path"].str.replace("\\", os.sep)

df["linked_image"] = df["linked_image"].fillna("")

# Add new columns
df["patient_id"] = "Not Available"
df["slice_count"] = 1
df["file_exists"] = False
df["dimension_check"] = "Not Checked"

all_paths = set(df["relative_path"])


exclusions = []

for index, row in df.iterrows():

    file_path = os.path.join(
        dataset_path, row["relative_path"]
    )

    if not os.path.exists(file_path):

        exclusions.append({
            "file_path": row["relative_path"],
            "reason": "File not found"
        })

        continue

    df.at[index, "file_exists"] = True

    try:
        with Image.open(file_path) as img:

            actual_width, actual_height = img.size

            if (
                actual_width == row["width"]
                and actual_height == row["height"]
            ):
                df.at[index, "dimension_check"] = "Pass"

            else:
                df.at[index, "dimension_check"] = "Mismatch"

                exclusions.append({
                    "file_path": row["relative_path"],
                    "reason": "Dimension mismatch"
                })

    except Exception as e:

        df.at[index, "dimension_check"] = "Unreadable"

        exclusions.append({
            "file_path": row["relative_path"],
            "reason": "Unreadable image"
        })

for index, row in df.iterrows():

    if row["task"] == "segmentation" and row["is_mask"]:

        linked_path = row["linked_image"]

        if not linked_path:

            exclusions.append({
                "file_path": row["relative_path"],
                "reason": "Missing image link"
            })

        elif linked_path not in all_paths:

            exclusions.append({
                "file_path": row["relative_path"],
                "reason": "Linked image not found in manifest"
            })

        else:

            linked_row = df[
                df["relative_path"] == linked_path
            ].iloc[0]

            if (
                row["width"] != linked_row["width"]
                or row["height"] != linked_row["height"]
            ):

                exclusions.append({
                    "file_path": row["relative_path"],
                    "reason": "Image-mask dimension mismatch"
                })

df.to_csv("week01_final_manifest.csv", index=False)

summary = df.groupby(
    ["task", "split", "tumor_label", "is_mask"]
).size().reset_index(name="file_count")

summary.to_csv(
    "week01_category_summary.csv", index=False
)

exclusion_df = pd.DataFrame(
    exclusions,
    columns=["file_path", "reason"]
)

exclusion_df.to_csv(
    "week01_exclusions.csv", index=False
)

with open("week01_dataset_audit.txt", "w") as f:

    f.write("WEEK 01 - DATASET AUDIT\n")
    f.write("========================\n\n")

    f.write("Total manifest records: " + str(len(df)) + "\n")
    f.write("Existing files: " + str(df["file_exists"].sum()) + "\n")

    f.write(
        "Missing files: " +
        str((~df["file_exists"]).sum()) + "\n"
    )

    f.write(
        "Dimension verified: " +
        str((df["dimension_check"] == "Pass").sum()) + "\n"
    )

    f.write(
        "Dimension mismatch: " +
        str((df["dimension_check"] == "Mismatch").sum()) + "\n"
    )

    f.write(
        "Unreadable files: " +
        str((df["dimension_check"] == "Unreadable").sum()) + "\n"
    )

    f.write(
        "Exclusion records: " + str(len(exclusion_df)) + "\n\n"
    )

    f.write("CATEGORY SUMMARY\n")
    f.write(summary.to_string(index=False))

    f.write("\n\nEXCLUSION DETAILS\n")
    f.write(exclusion_df.to_string(index=False))

print("\nWEEK 01 DATASET AUDIT")
print("========================")

print("Total records:", len(df))
print("Existing files:", df["file_exists"].sum())
print("Missing files:", (~df["file_exists"]).sum())

print("\nDimension verification:")
print(df["dimension_check"].value_counts())

print("\nCategory Summary:")
print(summary.to_string(index=False))

print("\nTotal exclusion records:", len(exclusion_df))

print("\nAll reports generated successfully!")
