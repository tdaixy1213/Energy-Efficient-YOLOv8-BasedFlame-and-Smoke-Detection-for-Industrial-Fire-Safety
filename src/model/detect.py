from ultralytics import YOLO
import cv2
import torch
import numpy as np
from pathlib import Path
import time
import os

# 添加项目根目录到Python路径
ROOT_DIR = Path(__file__).parent.parent.parent.absolute()
import sys
sys.path.append(str(ROOT_DIR))

try:
    from configs.paths import (
        MODELS_DIR,
        BEST_MODEL_PATH,
        RESULTS_DIR,
        DETECTIONS_DIR,
        DETECTION_IMAGES_DIR,
        DETECTION_VIDEOS_DIR
    )
except ImportError:
    print("警告：无法导入paths配置，使用默认路径")
    MODELS_DIR = ROOT_DIR / 'models'
    BEST_MODEL_PATH = MODELS_DIR / 'best.pt'
    RESULTS_DIR = ROOT_DIR / 'results'
    DETECTIONS_DIR = RESULTS_DIR / 'detections'
    DETECTION_IMAGES_DIR = DETECTIONS_DIR / 'images'
    DETECTION_VIDEOS_DIR = DETECTIONS_DIR / 'videos'

# 确保输出目录存在
DETECTION_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
DETECTION_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

def detect_image(model_path, image_path, conf_thres=0.25):
    """
    对单张图片进行检测
    """
    # 加载模型
    model = YOLO(model_path)
    
    # 读取图片
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图片: {image_path}")
    
    # 执行检测
    results = model(image, conf=conf_thres)[0]
    
    # 在图片上绘制检测结果
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        
        # 获取类别名称
        label = f"{model.names[cls]} {conf:.2f}"
        
        # 绘制边界框和标签
        color = (128, 0, 128) if cls == 0 else (0, 0, 255)  # cls=0是烟雾(紫色)，cls=1是火焰(红色)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # 生成带时间戳的输出文件名
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = DETECTION_IMAGES_DIR / f"detection_{timestamp}_{Path(image_path).name}"
    cv2.imwrite(str(output_path), image)
    
    return output_path

def detect_video(model_path, video_path, conf_thres=0.25):
    """
    对视频进行检测
    """
    # 加载模型
    model = YOLO(model_path)
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")
    
    # 获取视频信息
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 生成带时间戳的输出文件名
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = DETECTION_VIDEOS_DIR / f"detection_{timestamp}_{Path(video_path).stem}.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # 执行检测
        results = model(frame, conf=conf_thres)[0]
        
        # 在帧上绘制检测结果
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            label = f"{model.names[cls]} {conf:.2f}"
            color = (128, 0, 128) if cls == 0 else (0, 0, 255)  # cls=0是烟雾(紫色)，cls=1是火焰(红色)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        writer.write(frame)
    
    cap.release()
    writer.release()
    
    return output_path

def main():
    # 加载训练好的最新模型
    model_path = BEST_MODEL_PATH
    model = YOLO(model_path)

    # 指定要进行检测的图片文件
    image_path = 'data/test/images/WEB09421.jpg'

    colors = {
        0: (0, 0, 255),    # smoke: Red
        1: (128, 0, 128)   # flame: Purple
    }
    class_names = model.names # 获取类别名称映射

    print(f"Running detection on {image_path} using the latest model...")
    results = model.predict(
        source=image_path, 
        save=True, # 启用自动保存
        conf=0.25,  # 默认置信度阈值
        iou=0.7     # IOU阈值
    )

    if results:
        for result in results:
            img = result.orig_img.copy() # 获取原始图像的副本
            
            # 遍历每个检测到的边界框
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0]) # 边界框坐标
                conf = round(float(box.conf[0]), 2)   # 置信度
                cls = int(box.cls[0])                 # 类别ID
                
                label = f'{class_names[cls]} {conf}' # 标签文本
                color = colors.get(cls, (0, 255, 0)) # 获取颜色，默认为绿色
                
                # 绘制边界框
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                # 绘制标签背景
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(img, (x1, y1 - h - 10), (x1 + w, y1), color, -1) # -1 填充
                
                # 绘制标签文本
                cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2) # 白色文本
            
            # --- 添加自定义界面元素 ---
            img_h, img_w, _ = img.shape

            # 1. 绘制红色边框
            border_color = (0, 0, 255) # 红色 (BGR)
            border_thickness = 5
            cv2.rectangle(img, (0, 0), (img_w - 1, img_h - 1), border_color, border_thickness)

            # 2. 添加 FPS 文本
            fps_text = "FPS: 1"
            fps_color = (0, 255, 0) # 绿色 (BGR)
            fps_font_scale = 0.8
            fps_thickness = 2
            cv2.putText(img, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, fps_font_scale, fps_color, fps_thickness)

            # 3. 添加 ALERT 文本
            alert_text = "ALERT!"
            alert_color = (0, 0, 255) # 红色 (BGR)
            alert_font_scale = 1.0
            alert_thickness = 3
            
            (alert_w, alert_h), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, alert_font_scale, alert_thickness)
            alert_x = int((img_w - alert_w) / 2)
            alert_y = 30
            cv2.putText(img, alert_text, (alert_x, alert_y), cv2.FONT_HERSHEY_SIMPLEX, alert_font_scale, alert_color, alert_thickness)

            # 保存结果
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = DETECTION_IMAGES_DIR / f"detection_{timestamp}_{Path(image_path).name}"
            cv2.imwrite(str(output_path), img)
            print(f"Detection results saved to: {output_path}")
    else:
        print("No detection results were generated.")

if __name__ == '__main__':
    main() 