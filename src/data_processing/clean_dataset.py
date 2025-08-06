import os
import shutil
import hashlib
from datetime import datetime
from pathlib import Path

def create_backup(source_dir, backup_base_dir="data"):
    """创建指定目录的备份"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = Path(backup_base_dir) / f"{source_dir.name}_backup_{timestamp}"
    
    if source_dir.exists():
        print(f"创建备份: {source_dir} -> {backup_dir}")
        shutil.copytree(str(source_dir), str(backup_dir))
    return backup_dir

def get_file_hash(filepath):
    """计算文件的MD5哈希值"""
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read()
        hasher.update(buf)
    return hasher.hexdigest()

def clean_dataset_v2(root_dir="data"):
    print("--- 数据集清理脚本 v2 开始 ---")
    
    splits = ["train", "val", "test"]
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff'] # 常见图片扩展名

    # 1. 备份现有数据
    print("\n--- 备份现有数据集 --- ")
    backup_dirs = {}
    for split_name in splits:
        current_split_path = Path(root_dir) / split_name
        if current_split_path.exists():
            backup_dirs[split_name] = create_backup(current_split_path, root_dir)
        else:
            print(f"警告: 分割目录 {current_split_path} 不存在，跳过备份。")

    # 2. 清理每个数据集分割
    for split_name in splits:
        images_dir = Path(root_dir) / split_name / "images"
        labels_dir = Path(root_dir) / split_name / "labels"
        
        print(f"\n--- 清理 {split_name} 分割 --- ")

        if not images_dir.exists() or not labels_dir.exists():
            print(f"错误: {split_name} 的图片或标签目录不存在。跳过清理。")
            continue

        # 2.1 移除重复图片 (仅在图片和标签都存在的情况下处理)
        print(f"  2.1 检查并移除重复图片...")
        image_hashes = {}
        images_to_remove_duplicates = set()
        
        current_images = list(images_dir.iterdir())
        current_labels = list(labels_dir.iterdir())

        for img_path in current_images:
            if img_path.is_file() and img_path.suffix.lower() in image_extensions:
                label_path = labels_dir / (img_path.stem + ".txt")
                if label_path.exists():
                    file_hash = get_file_hash(img_path)
                    if file_hash in image_hashes:
                        print(f"    发现重复图片: {img_path.name} (与 {image_hashes[file_hash].name} 重复)")
                        images_to_remove_duplicates.add(img_path)
                        images_to_remove_duplicates.add(image_hashes[file_hash]) # 也要删除原重复文件
                        
                        # 删除与image_hashes[file_hash]相关的标签文件
                        if (labels_dir / (image_hashes[file_hash].stem + ".txt")).exists():
                            os.remove(str(labels_dir / (image_hashes[file_hash].stem + ".txt")))
                            print(f"    删除重复图片标签: {(image_hashes[file_hash].stem + ".txt")}")

                    else:
                        image_hashes[file_hash] = img_path
                else:
                    # 如果没有对应的标签文件，暂时不认为是重复图片，留给2.2处理
                    pass

        for img_path in images_to_remove_duplicates:
            if img_path.exists():
                os.remove(str(img_path))
                print(f"    删除重复图片文件: {img_path.name}")
            label_path = labels_dir / (img_path.stem + ".txt")
            if label_path.exists():
                os.remove(str(label_path))
                print(f"    删除重复图片对应的标签文件: {label_path.name}")
        print(f"  重复图片检查完成。移除了 {len(images_to_remove_duplicates)} 个重复图片样本。")

        # 重新获取文件列表，因为重复文件可能已被删除
        current_images = list(images_dir.iterdir())
        current_labels = list(labels_dir.iterdir())

        # 2.2 移除没有对应标签的图片
        print(f"  2.2 检查并移除没有对应标签的图片...")
        images_without_labels_count = 0
        for img_path in current_images:
            if img_path.is_file() and img_path.suffix.lower() in image_extensions:
                label_path = labels_dir / (img_path.stem + ".txt")
                if not label_path.exists():
                    os.remove(str(img_path))
                    print(f"    删除图片 (无标签): {img_path.name}")
                    images_without_labels_count += 1
        print(f"  移除了 {images_without_labels_count} 张没有对应标签的图片。")

        # 重新获取图片列表，因为图片可能已被删除
        current_images = list(images_dir.iterdir())

        # 2.3 移除没有对应图片的标签文件
        print(f"  2.3 检查并移除没有对应图片的标签文件...")
        labels_without_images_count = 0
        for label_path in current_labels:
            if label_path.is_file() and label_path.suffix.lower() == ".txt":
                img_found = False
                for ext in image_extensions:
                    img_path = images_dir / (label_path.stem + ext)
                    if img_path.exists() and img_path.is_file():
                        img_found = True
                        break
                if not img_found:
                    os.remove(str(label_path))
                    print(f"    删除标签 (无图片): {label_path.name}")
                    labels_without_images_count += 1
        print(f"  移除了 {labels_without_images_count} 个没有对应图片的标签文件。")
        
        # 重新获取标签列表，因为标签可能已被删除
        current_labels = list(labels_dir.iterdir())

        # 2.4 移除空标签文件及其对应的图片
        print(f"  2.4 检查并移除空标签文件及其对应图片...")
        empty_labels_count = 0
        for label_path in current_labels:
            if label_path.is_file() and label_path.suffix.lower() == ".txt":
                if os.path.getsize(str(label_path)) == 0:
                    os.remove(str(label_path))
                    print(f"    删除空标签文件: {label_path.name}")
                    empty_labels_count += 1

                    # 删除对应的图片文件
                    for ext in image_extensions:
                        img_path = images_dir / (label_path.stem + ext)
                        if img_path.exists() and img_path.is_file():
                            os.remove(str(img_path))
                            print(f"    删除空标签对应的图片: {img_path.name}")
                            break
        print(f"  移除了 {empty_labels_count} 个空标签文件及其对应的图片。")

    print("\n--- 数据集清理脚本 v2 完成 ---")

if __name__ == "__main__":
    clean_dataset_v2() 