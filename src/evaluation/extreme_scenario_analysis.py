#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extreme Scenario Analysis for Fire and Smoke Detection
分析模型在极端场景下的适应性
"""

import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO
import pandas as pd
from datetime import datetime

# 添加项目根目录到Python路径
ROOT_DIR = Path(__file__).parent.parent.parent.absolute()
import sys
sys.path.append(str(ROOT_DIR))

try:
    from configs.paths import (
        MODELS_DIR,
        BEST_MODEL_PATH,
        TEST_IMAGES_DIR,
        RESULTS_DIR,
        EXTREME_SCENARIO_DIR,
        EXTREME_SCENARIO_REPORT_PATH,
        EXTREME_SCENARIO_VIS_PATH
    )
except ImportError:
    print("警告：无法导入paths配置，使用默认路径")
    MODELS_DIR = ROOT_DIR / 'models'
    BEST_MODEL_PATH = MODELS_DIR / 'best.pt'
    TEST_IMAGES_DIR = ROOT_DIR / 'data' / 'test' / 'images'
    RESULTS_DIR = ROOT_DIR / 'results'
    EXTREME_SCENARIO_DIR = RESULTS_DIR / 'analysis' / 'extreme_scenarios'
    EXTREME_SCENARIO_REPORT_PATH = EXTREME_SCENARIO_DIR / 'extreme_scenario_analysis_report.json'
    EXTREME_SCENARIO_VIS_PATH = EXTREME_SCENARIO_DIR / 'extreme_scenario_analysis.png'

# 确保结果目录存在
EXTREME_SCENARIO_DIR.mkdir(parents=True, exist_ok=True)

class ExtremeScenarioAnalyzer:
    def __init__(self, model_path='runs/detect/yolov8n_energy_efficient/weights/best.pt', data_path='data'):
        # 尝试加载能效模型，如果不存在则使用备用模型
        model_paths = [
            'runs/detect/yolov8n_energy_efficient/weights/best.pt',  # 能效模型
            'runs/detect/yolov8n_energy_efficient/weights/last.pt',
            'runs/detect/train10/weights/best.pt',
            'runs/detect/train10/weights/last.pt',
            'runs/train82/weights/best.pt',
            'runs/train82/weights/last.pt',
            'best.pt',
            'yolov8n.pt'
        ]
        
        actual_model_path = None
        for path in model_paths:
            if os.path.exists(path):
                actual_model_path = path
                break
        
        if actual_model_path is None:
            raise FileNotFoundError("No model file found!")
        
        print(f"使用模型: {actual_model_path}")
        self.model = YOLO(actual_model_path)
        self.data_path = Path(data_path)
        self.results = {}
        
    def categorize_scenarios(self):
        """直接按子文件夹分类"""
        base_dir = self.data_path / 'test' / 'images'
        scenarios = {
            'normal': [],
            'occlusion': [],
            'complex_background': [],
            'weather_affected': [],
            'small_targets': []
        }
        
        # 检查并打印目录结构
        print(f"基础目录: {base_dir}")
        if not base_dir.exists():
            print(f"警告: 基础目录不存在: {base_dir}")
            return scenarios
            
        for scenario in scenarios.keys():
            scenario_dir = base_dir / scenario
            if scenario_dir.exists():
                print(f"处理场景 {scenario}, 目录: {scenario_dir}")
                for ext in ('*.jpg', '*.png', '*.jpeg'):
                    files = list(scenario_dir.glob(ext))
                    scenarios[scenario].extend(files)
                print(f"找到 {len(scenarios[scenario])} 张图片")
            else:
                print(f"警告: 场景目录不存在: {scenario_dir}")
        
        return scenarios
    
    def get_label_path(self, img_path):
        """获取对应的标签文件路径"""
        # 将images替换为labels，保持目录结构
        label_path = str(img_path).replace('images', 'labels').replace(img_path.suffix, '.txt')
        label_path = Path(label_path)
        if not label_path.exists():
            # 尝试在父目录的labels文件夹中查找
            alt_label_path = img_path.parent.parent.parent / 'labels' / f"{img_path.stem}.txt"
            if alt_label_path.exists():
                return alt_label_path
        return label_path
    
    def evaluate_scenario(self, scenario_name, image_paths):
        """评估单个场景的性能"""
        if not image_paths:
            print(f"警告: {scenario_name} 场景没有图片")
            return {
                'total_images': 0,
                'detection_results': [],
                'image_characteristics': [],
                'performance_metrics': {
                    'total_detections': 0,
                    'detection_rate': 0,
                    'avg_confidence': 0,
                    'TP': 0,
                    'FP': 0,
                    'FN': 0
                }
            }
        
        print(f"\n评估场景: {scenario_name} ({len(image_paths)} 张图片)")
        
        scenario_results = {
            'total_images': len(image_paths),
            'detection_results': [],
            'image_characteristics': [],
            'performance_metrics': {}
        }
        
        total_detections = 0
        total_TP = 0
        total_FP = 0
        total_FN = 0
        all_confidences = []
        
        for img_path in image_paths:
            print(f"处理图片: {img_path.name}")
            
            # 读取图片
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"警告: 无法读取图片: {img_path}")
                continue
                
            # 获取图片尺寸
            img_h, img_w = img.shape[:2]
            
            # 获取标签文件路径
            label_path = self.get_label_path(img_path)
            
            # 读取真实标签
            true_boxes = []
            if label_path.exists():
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            cls, x, y, w, h = map(float, parts)
                            # 转换为像素坐标
                            x1 = (x - w/2) * img_w
                            y1 = (y - h/2) * img_h
                            x2 = (x + w/2) * img_w
                            y2 = (y + h/2) * img_h
                            true_boxes.append([x1, y1, x2, y2])
            
            # 模型检测
            results = self.model(img)
            detections = []
            pred_boxes = []
            
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        cls = int(box.cls[0].cpu().numpy())
                        pred_boxes.append([x1, y1, x2, y2])
                        detections.append({
                            'bbox': [x1, y1, x2, y2],
                            'confidence': conf,
                            'class': cls
                        })
                        all_confidences.append(conf)
            
            # 计算TP、FP、FN
            matched_true = [False] * len(true_boxes)
            matched_pred = [False] * len(pred_boxes)
            
            # 计算所有预测框和真实框之间的IOU
            for pred_idx, pred_box in enumerate(pred_boxes):
                max_iou = 0
                max_idx = -1
                for true_idx, true_box in enumerate(true_boxes):
                    if not matched_true[true_idx]:
                        iou = self.iou(pred_box, true_box)
                        if iou > 0.5 and iou > max_iou:  # IOU阈值0.5
                            max_iou = iou
                            max_idx = true_idx
                
                if max_idx != -1:
                    matched_true[max_idx] = True
                    matched_pred[pred_idx] = True
                    total_TP += 1
                else:
                    total_FP += 1
            
            # 计算FN
            total_FN += sum(not x for x in matched_true)
            
            # 更新检测结果
            total_detections += len(detections)
            scenario_results['detection_results'].append({
                'image': img_path.name,
                'detections': detections
            })
            
            # 分析图像特征
            characteristics = self.analyze_image_characteristics(img_path)
            scenario_results['image_characteristics'].append(characteristics)
        
        # 计算性能指标
        avg_confidence = float(np.mean(all_confidences)) if all_confidences else 0.0
        detection_rate = total_detections / len(image_paths) if image_paths else 0
        precision = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0
        recall = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0
        
        scenario_results['performance_metrics'] = {
            'total_detections': total_detections,
            'detection_rate': detection_rate,
            'avg_confidence': avg_confidence,
            'TP': total_TP,
            'FP': total_FP,
            'FN': total_FN,
            'precision': precision,
            'recall': recall
        }
        
        print(f"场景 {scenario_name} 评估完成:")
        print(f"- 检测数: {total_detections}")
        print(f"- TP: {total_TP}, FP: {total_FP}, FN: {total_FN}")
        print(f"- 准确率: {precision:.3f}, 召回率: {recall:.3f}")
        
        return scenario_results
    
    def analyze_image_characteristics(self, img_path):
        """分析图像特征"""
        img = cv2.imread(str(img_path))
        if img is None:
            return {}
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 亮度分析
        brightness = np.mean(gray)
        
        # 对比度分析
        contrast = np.std(gray)
        
        # 模糊度分析
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 目标大小分析（基于检测结果）
        results = self.model(img)
        target_sizes = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    area = (x2 - x1) * (y2 - y1)
                    target_sizes.append(area)
        
        return {
            'brightness': brightness,
            'contrast': contrast,
            'blur': laplacian_var,
            'target_count': len(target_sizes),
            'avg_target_size': np.mean(target_sizes) if target_sizes else 0,
            'min_target_size': np.min(target_sizes) if target_sizes else 0
        }
    
    def iou(self, box1, box2):
        """计算两个框的IOU"""
        xA = max(box1[0], box2[0])
        yA = max(box1[1], box2[1])
        xB = min(box1[2], box2[2])
        yB = min(box1[3], box2[3])
        
        interArea = max(0, xB - xA) * max(0, yB - yA)
        box1Area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2Area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        iou = interArea / float(box1Area + box2Area - interArea + 1e-6)
        return iou
    
    def run_analysis(self):
        """运行完整分析"""
        print("\n=== 开始极端场景适应性分析 ===")
        
        # 获取场景分类
        scenarios = self.categorize_scenarios()
        
        # 检查是否有数据
        total_images = sum(len(images) for images in scenarios.values())
        if total_images == 0:
            print("错误: 未找到任何图片!")
            return {}
        
        print(f"\n总计发现 {total_images} 张图片")
        
        # 评估每个场景
        for scenario_name, image_paths in scenarios.items():
            print(f"\n分析场景: {scenario_name} ({len(image_paths)} 张图片)")
            self.results[scenario_name] = self.evaluate_scenario(scenario_name, image_paths)
        
        # 生成报告和可视化
        self.generate_report()
        self.create_visualizations()
        
        return self.results
    
    def generate_report(self):
        """生成分析报告"""
        report = {
            'analysis_time': datetime.now().isoformat(),
            'summary': {},
            'detailed_results': {}
        }
        
        # 计算总体统计
        total_images = sum(self.results[s]['total_images'] for s in self.results)
        total_detections = sum(self.results[s]['performance_metrics']['total_detections'] for s in self.results)
        total_TP = sum(self.results[s]['performance_metrics']['TP'] for s in self.results)
        total_FP = sum(self.results[s]['performance_metrics']['FP'] for s in self.results)
        total_FN = sum(self.results[s]['performance_metrics']['FN'] for s in self.results)
        
        # 计算总体指标
        total_precision = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0
        total_recall = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0
        total_f1 = 2 * (total_precision * total_recall) / (total_precision + total_recall) if (total_precision + total_recall) > 0 else 0
        
        report['summary'] = {
            'total_images': total_images,
            'total_detections': total_detections,
            'total_TP': total_TP,
            'total_FP': total_FP,
            'total_FN': total_FN,
            'overall_precision': total_precision,
            'overall_recall': total_recall,
            'overall_f1': total_f1
        }
        
        # 详细结果
        for scenario_name, scenario_result in self.results.items():
            report['detailed_results'][scenario_name] = scenario_result['performance_metrics']
        
        # 保存报告
        with open(EXTREME_SCENARIO_REPORT_PATH, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f'\n分析报告已保存到: {EXTREME_SCENARIO_REPORT_PATH}')
        
        # 打印总结
        print("\n=== 分析总结 ===")
        print(f"总图片数: {total_images}")
        print(f"总检测数: {total_detections}")
        print(f"True Positives: {total_TP}")
        print(f"False Positives: {total_FP}")
        print(f"False Negatives: {total_FN}")
        print(f"总体准确率: {total_precision:.3f}")
        print(f"总体召回率: {total_recall:.3f}")
        print(f"总体F1分数: {total_f1:.3f}")
    
    def create_visualizations(self):
        """Generate visualizations"""
        # Use default style
        plt.style.use('default')
        scenarios = list(self.results.keys())
        metrics = ['precision', 'recall']
        
        # Create bar chart
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(scenarios))
        width = 0.35
        
        # Get data
        precisions = [self.results[s]['performance_metrics']['precision'] for s in scenarios]
        recalls = [self.results[s]['performance_metrics']['recall'] for s in scenarios]
        
        # English scenario names mapping
        scenario_names = {
            'normal': 'Normal',
            'occlusion': 'Occlusion',
            'complex_background': 'Complex Background',
            'weather_affected': 'Weather Affected',
            'small_targets': 'Small Targets'
        }
        
        # Plot bars
        rects1 = ax.bar(x - width/2, precisions, width, label='Precision', color='skyblue')
        rects2 = ax.bar(x + width/2, recalls, width, label='Recall', color='lightcoral')
        
        # Add title and labels
        ax.set_title('Detection Performance Across Scenarios', fontsize=14, pad=20)
        ax.set_xlabel('Scenario Type', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels([scenario_names[s] for s in scenarios], rotation=45)
        
        # Add legend
        ax.legend()
        
        # Add value labels
        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f'{height:.2f}',
                          xy=(rect.get_x() + rect.get_width() / 2, height),
                          xytext=(0, 3),
                          textcoords="offset points",
                          ha='center', va='bottom')
        
        autolabel(rects1)
        autolabel(rects2)
        
        # Adjust layout
        plt.tight_layout()
        
        # Save chart
        plt.savefig(EXTREME_SCENARIO_VIS_PATH, dpi=300, bbox_inches='tight')
        print(f'Visualization saved to: {EXTREME_SCENARIO_VIS_PATH}')
        plt.close()

def main():
    analyzer = ExtremeScenarioAnalyzer()
    results = analyzer.run_analysis()
    
    if not results:
        print("分析未能完成，请检查数据集路径和结构")
        return
        
    print("\n=== 极端场景适应性分析完成 ===")
    print("\n各场景表现:")
    for scenario, res in results.items():
        metrics = res['performance_metrics']
        print(f"\n{scenario}:")
        print(f"- 检测数: {metrics['total_detections']}")
        print(f"- 准确率: {metrics['precision']:.3f}")
        print(f"- 召回率: {metrics['recall']:.3f}")
        print(f"- 平均置信度: {metrics['avg_confidence']:.3f}")

if __name__ == "__main__":
    main() 