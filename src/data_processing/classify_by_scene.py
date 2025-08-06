import os
import shutil
import pandas as pd

# 配置路径
img_dir = 'data/test/images'
csv_path = 'scene_labels.csv'

# 读取CSV
df = pd.read_csv(csv_path)

# 遍历每一行，按场景分类复制图片
for _, row in df.iterrows():
    filename = row['filename']
    scene = str(row['scene']).strip()
    if not scene or scene.lower() == 'nan':
        continue  # 跳过未标注的图片
    src_path = os.path.join(img_dir, filename)
    dst_dir = os.path.join(img_dir, scene)
    dst_path = os.path.join(dst_dir, filename)
    os.makedirs(dst_dir, exist_ok=True)
    if os.path.exists(src_path):
        shutil.copy2(src_path, dst_path)
        print(f'已复制 {filename} 到 {scene}/')
    else:
        print(f'未找到图片: {filename}')

print('分类完成！') 