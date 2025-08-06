import os
import shutil
import random
from pathlib import Path

def re_split_dataset(root_dir="data", train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    # Define destination directories
    train_images_dir = Path(root_dir) / "train" / "images"
    train_labels_dir = Path(root_dir) / "train" / "labels"
    val_images_dir = Path(root_dir) / "val" / "images"
    val_labels_dir = Path(root_dir) / "val" / "labels"
    test_images_dir = Path(root_dir) / "test" / "images"
    test_labels_dir = Path(root_dir) / "test" / "labels"

    # List of common image extensions
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

    # Collect all image-label pairs from existing split directories and backup directories
    print("Collecting all images and labels from existing splits and backup directories...")

    all_data_pairs = []

    # Directories to scan for images and labels
    source_split_dirs = [
        ("train", "train"), 
        ("val", "val"), 
        ("test", "test"),
        ("train_backup_20250518_161353", "train_backup_20250518_161353"),
        ("val_backup_20250518_161409", "val_backup_20250518_161409"),
        ("test_backup_20250518_161413", "test_backup_20250518_161413")
    ]

    for original_split_name, backup_dir_name in source_split_dirs:
        current_images_path = Path(root_dir) / backup_dir_name / "images"
        current_labels_path = Path(root_dir) / backup_dir_name / "labels"

        if current_images_path.exists():
            print(f"Scanning {current_images_path} for images...")

            for img_path in current_images_path.iterdir():
                if img_path.is_file() and img_path.suffix.lower() in image_extensions:
                    label_path = current_labels_path / (img_path.stem + ".txt")

                    # print(f"  Processing image: {img_path.name}, looking for label: {label_path.name}")

                    if label_path.exists():
                        all_data_pairs.append((img_path, label_path))
                    else:
                        print(f"  Warning: No corresponding label found for image {img_path.name} in {current_labels_path}. Skipping image {img_path.name}.")
                elif img_path.is_file():
                    # print(f"  Info: Skipping file {img_path.name} (unsupported extension).")
                    pass # Skip unsupported extensions silently
                else:
                    # print(f"  Info: Skipping non-file entry {img_path.name} in {current_images_path}.")
                    pass # Skip non-file entries silently
        else:
            print(f"Directory {current_images_path} does not exist for {backup_dir_name} split. Skipping.")

    print(f"Found {len(all_data_pairs)} image-label pairs in total.")

    # Shuffle the data pairs
    random.shuffle(all_data_pairs)

    # Calculate split sizes
    total_samples = len(all_data_pairs)
    num_train = int(total_samples * train_ratio)
    num_val = int(total_samples * val_ratio)
    num_test = total_samples - num_train - num_val # Ensure all samples are used

    print(f"Splitting into: Train {num_train} | Val {num_val} | Test {num_test} samples.")

    # Clean previous destination directories
    print("Cleaning previous split directories...")
    for path_parent_dir in [train_images_dir.parent, val_images_dir.parent, test_images_dir.parent]:
        if path_parent_dir.exists():
            shutil.rmtree(str(path_parent_dir)) # Remove old split directories
        path_parent_dir.mkdir(parents=True, exist_ok=True)
        (path_parent_dir / "images").mkdir(parents=True, exist_ok=True)
        (path_parent_dir / "labels").mkdir(parents=True, exist_ok=True)
    print("Previous split directories cleaned and recreated.")

    # Distribute files to new splits
    train_data = all_data_pairs[:num_train]
    val_data = all_data_pairs[num_train : num_train + num_val]
    test_data = all_data_pairs[num_train + num_val :]

    splits = {
        "train": (train_data, train_images_dir, train_labels_dir),
        "val": (val_data, val_images_dir, val_labels_dir),
        "test": (test_data, test_images_dir, test_labels_dir)
    }

    for split_name, (data_list, img_dest_dir, label_dest_dir) in splits.items():
        print(f"Moving {len(data_list)} samples to {split_name}...")
        for img_path, label_path in data_list:
            # Move the image and label file to the new destination
            shutil.move(str(img_path), str(img_dest_dir / img_path.name))
            shutil.move(str(label_path), str(label_dest_dir / label_path.name))
    
    # Clean up backup directories after successful re-splitting
    print("Cleaning up backup directories...")
    for backup_dir_name in ["train_backup_20250518_161353", "val_backup_20250518_161409", "test_backup_20250518_161413"]:
        backup_path = Path(root_dir) / backup_dir_name
        if backup_path.exists():
            shutil.rmtree(str(backup_path))
            print(f"Removed {backup_path}.")
    print("Backup directories cleaned.")

    print("Dataset re-splitting complete.")

if __name__ == "__main__":
    re_split_dataset() 