import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 设置中文字体
# plt.rcParams['font.sans-serif'] = ['SimHei']
# plt.rcParams['axes.unicode_minus'] = False

def load_image(image_path):
    """加载图像"""
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def apply_augmentations(image):
    """应用数据增强"""
    h, w = image.shape[:2]
    augmented_images = []
    
    # 1. 水平翻转
    flipped = cv2.flip(image, 1)
    augmented_images.append(('Horizontal Flip', flipped))
    
    # 2. 亮度和对比度调整
    alpha = 1.2  # 对比度
    beta = 10    # 亮度
    adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    augmented_images.append(('Brightness and Contrast Adjustment', adjusted))
    
    # 3. 色调调整
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv[:,:,0] = (hsv[:,:,0] + 10) % 180
    hue_adjusted = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    augmented_images.append(('Hue Adjustment', hue_adjusted))
    
    # 4. 随机裁剪
    crop_size = int(min(h, w) * 0.8)
    x = np.random.randint(0, w - crop_size)
    y = np.random.randint(0, h - crop_size)
    cropped = image[y:y+crop_size, x:x+crop_size]
    cropped = cv2.resize(cropped, (w, h))
    augmented_images.append(('Random Crop', cropped))
    
    # 5. 随机旋转
    angle = 10
    center = (w//2, h//2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h))
    augmented_images.append(('Random Rotation', rotated))
    
    return augmented_images

def main():
    """主函数"""
    # 使用测试集中的一张图片
    image_path = "data/train/images/WEB11799.jpg"
    
    if not Path(image_path).exists():
        print(f"Error: Image file not found {image_path}")
        return
    
    # 加载原始图像
    original_img = load_image(image_path)
    
    # 应用数据增强
    augmented_images = apply_augmentations(original_img)
    
    # 创建图像网格
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('YOLOv8 Training Data Augmentation Effects', fontsize=16)
    
    # 显示原始图像
    axes[0, 0].imshow(original_img)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # 显示增强后的图像
    row, col = 0, 1
    for title, img in augmented_images:
        axes[row, col].imshow(img)
        axes[row, col].set_title(title)
        axes[row, col].axis('off')
        
        col += 1
        if col > 2:
            col = 0
            row += 1
    
    # 保存结果
    plt.tight_layout()
    plt.savefig('augmentation_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Data augmentation visualization results saved to: augmentation_results.png")

if __name__ == "__main__":
    main() 