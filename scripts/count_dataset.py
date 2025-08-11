import os
import yaml
import datetime

# Supported image file extensions (converted to lowercase for comparison)
VALID_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

def count_images_in_folder(folder):
    """Counts the number of image files in the given folder and its subdirectories."""
    count = 0
    for root, _, files in os.walk(folder):
        count += sum(1 for file in files if os.path.splitext(file)[1].lower() in VALID_EXTS)
    return count

# Path to the YAML configuration file (update with the actual path used)
yaml_path = "../data/cfg/dataset_lpr.yaml"

# Set the directory and file path for storing logs
log_dir = "logs/dataset_logs"  # Directory to store logs
# os.makedirs(log_dir, exist_ok=True)  # Create the folder if it does not exist

# Record the current date and time
timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # Avoid colons for filename safety

# Generate a log file name based on the current timestamp
log_file = os.path.join(log_dir, f"dataset_log_{timestamp}.txt")
print("--log_file: ", log_file)
# Load the YAML configuration file
with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)

# Retrieve dataset paths separately for train and val
train_paths = config.get("train", [])
val_paths = config.get("val", [])

if not train_paths and not val_paths:
    print("❌ 'train' or 'val' entries were not found in the YAML file.")
else:
    train_images = 0
    val_images = 0
    folder_image_counts = {}

    # Prepare log content
    log_lines = [f"\n📅 Log Time: {timestamp}\n"]

    # Count the number of images in each training folder
    for path in train_paths:
        if os.path.exists(path):
            num_images = count_images_in_folder(path)
            folder_image_counts[path] = num_images
            train_images += num_images
        else:
            folder_image_counts[path] = "Path not found"

    # Count the number of images in each validation folder
    for path in val_paths:
        if os.path.exists(path):
            num_images = count_images_in_folder(path)
            folder_image_counts[path] = num_images
            val_images += num_images
        else:
            folder_image_counts[path] = "Path not found"

    total_images = train_images + val_images

    # Print and log train dataset counts
    print("\n📊 **Image Count per Folder**")
    log_lines.append("\n📂 **Training Dataset (train) Images**")
    for folder, count in folder_image_counts.items():
        if folder in train_paths:
            log_line = f"{folder}: {count} images"
            print(log_line)
            log_lines.append(log_line)

    # Print and log validation dataset counts
    log_lines.append("\n📂 **Validation Dataset (val) Images**")
    for folder, count in folder_image_counts.items():
        if folder in val_paths:
            log_line = f"{folder}: {count} images"
            print(log_line)
            log_lines.append(log_line)

    # Calculate percentages
    train_percentage = (train_images / total_images) * 100 if total_images > 0 else 0
    val_percentage = (val_images / total_images) * 100 if total_images > 0 else 0

    # Log and print total counts
    train_log = f"\n📌 Total Training Images: {train_images} images ({train_percentage:.2f}%)"
    val_log = f"📌 Total Validation Images: {val_images} images ({val_percentage:.2f}%)"
    total_log = f"📌 Grand Total Images: {total_images} images"

    print(train_log)
    print(val_log)
    print(total_log)

    log_lines.append(train_log)
    log_lines.append(val_log)
    log_lines.append(total_log)

    # Write the log content to a file
    with open(log_file, "w", encoding="utf-8") as log_f:
        log_f.write("\n".join(log_lines))

    print(f"✅ Log saved successfully: {log_file}")
