import joblib
import gzip
import shutil
import os


INPUT_FILE = "rf_tomorrow.pkl"
OUTPUT_FILE = "rf_tomorrow_compressed.pkl"


print("Loading Random Forest model...")

with open(INPUT_FILE, "rb") as f:

    model_data = f.read()


print(
    f"Original size: "
    f"{len(model_data) / (1024 * 1024):.2f} MB"
)


print("Compressing model...")


with gzip.open(
    OUTPUT_FILE,
    "wb",
    compresslevel=9
) as f:

    f.write(model_data)


compressed_size = os.path.getsize(
    OUTPUT_FILE
)


print(
    f"Compressed size: "
    f"{compressed_size / (1024 * 1024):.2f} MB"
)


print()
print("Compression complete!")
print()
print(
    "Created:",
    OUTPUT_FILE
)