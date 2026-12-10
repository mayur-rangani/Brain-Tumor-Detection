
import pandas as pd
import os

classification_path = "classification_task"
segmentation_path = "segmentation_task"

df = pd.read_csv("archive (2)/brisc2025/manifest.csv")
print("TOTAL RECORDS:", len(df))

print("\nMANIFEST COLUMNS:")
print(df.columns.tolist())

patient_columns = []

for col in df.columns:
    if "patient" in col.lower():
        patient_columns.append(col)

if len(patient_columns) > 0:
    print("\nPatient columns:", patient_columns)
else:
    print("\nPatient ID is not available in manifest.")

for folder in [classification_path, segmentation_path]:

    print("\nFOLDER:", folder)

    for root, dirs, files in os.walk(folder):

        image_count = 0

        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                image_count += 1

        if image_count > 0:
            print(root, ":", image_count, "images")
