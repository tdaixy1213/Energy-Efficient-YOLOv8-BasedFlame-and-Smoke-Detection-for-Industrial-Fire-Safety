#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Small Target Detection Analysis for Fire and Smoke Detection
小目标检测能力分析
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
        SMALL_TARGET_DIR,
        SMALL_TARGET_REPORT_PATH,
        SMALL_TARGET_VIS_PATH
    )
except ImportError:
    print("警告：无法导入paths配置，使用默认路径")
    MODELS_DIR = ROOT_DIR / 'models'
    BEST_MODEL_PATH = MODELS_DIR / 'best.pt'
    TEST_IMAGES_DIR = ROOT_DIR / 'data' / 'test' / 'images'
    RESULTS_DIR = ROOT_DIR / 'results'
    SMALL_TARGET_DIR = RESULTS_DIR / 'analysis' / 'small_targets'
    SMALL_TARGET_REPORT_PATH = SMALL_TARGET_DIR / 'small_target_analysis_report.json'
    SMALL_TARGET_VIS_PATH = SMALL_TARGET_DIR / 'small_target_analysis.png'

# 确保结果目录存在
SMALL_TARGET_DIR.mkdir(parents=True, exist_ok=True)

class SmallTargetAnalyzer:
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
        
        # 定义目标尺寸类别
        self.size_categories = {
            'tiny': (0, 32*32),      # 极小目标: 0-1024像素
            'small': (32*32, 64*64), # 小目标: 1024-4096像素
            'medium': (64*64, 128*128), # 中等目标: 4096-16384像素
            'large': (128*128, float('inf')) # 大目标: >16384像素
        }
        
    def calculate_target_size(self, bbox):
        """计算目标尺寸"""
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        area = width * height
        return area, width, height
    
    def categorize_by_size(self, area):
        """根据面积分类目标"""
        for category, (min_area, max_area) in self.size_categories.items():
            if min_area <= area < max_area:
                return category
        return 'large'
    
    def analyze_target_distribution(self):
        """分析测试集中目标的尺寸分布"""
        test_images = list(self.data_path.glob('test/images/*.jpg')) + \
                     list(self.data_path.glob('test/images/*.png'))
        
        size_stats = {category: {'count': 0, 'areas': [], 'confidences': []} 
                     for category in self.size_categories.keys()}
        
        print("分析目标尺寸分布...")
        
        for img_path in test_images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            results = self.model(img)
            
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        bbox = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        
                        area, width, height = self.calculate_target_size(bbox)
                        category = self.categorize_by_size(area)
                        
                        size_stats[category]['count'] += 1
                        size_stats[category]['areas'].append(area)
                        size_stats[category]['confidences'].append(conf)
        
        return size_stats
    
    def evaluate_size_category_performance(self, size_stats):
        """评估不同尺寸类别的检测性能"""
        performance = {}
        
        for category, stats in size_stats.items():
            if stats['count'] == 0:
                performance[category] = {
                    'count': 0,
                    'avg_confidence': 0,
                    'avg_area': 0,
                    'detection_rate': 0
                }
                continue
            
            avg_confidence = np.mean(stats['confidences'])
            avg_area = np.mean(stats['areas'])
            
            performance[category] = {
                'count': stats['count'],
                'avg_confidence': avg_confidence,
                'avg_area': avg_area,
                'detection_rate': stats['count'] / sum(s['count'] for s in size_stats.values()) if sum(s['count'] for s in size_stats.values()) > 0 else 0
            }
        
        return performance
    
    def analyze_detection_confidence_by_size(self, size_stats):
        """分析不同尺寸目标的检测置信度分布"""
        confidence_analysis = {}
        
        for category, stats in size_stats.items():
            if not stats['confidences']:
                confidence_analysis[category] = {
                    'mean': 0, 'std': 0, 'min': 0, 'max': 0,
                    'high_conf_rate': 0, 'low_conf_rate': 0
                }
                continue
            
            confidences = np.array(stats['confidences'])
            
            confidence_analysis[category] = {
                'mean': np.mean(confidences),
                'std': np.std(confidences),
                'min': np.min(confidences),
                'max': np.max(confidences),
                'high_conf_rate': np.sum(confidences > 0.7) / len(confidences),
                'low_conf_rate': np.sum(confidences < 0.5) / len(confidences)
            }
        
        return confidence_analysis
    
    def find_difficult_cases(self, size_stats):
        """找出困难案例（小目标但置信度低）"""
        difficult_cases = []
        
        for category, stats in size_stats.items():
            if category in ['tiny', 'small'] and stats['confidences']:
                for i, conf in enumerate(stats['confidences']):
                    if conf < 0.5:  # 低置信度
                        difficult_cases.append({
                            'category': category,
                            'confidence': conf,
                            'area': stats['areas'][i]
                        })
        
        return difficult_cases
    
    def run_analysis(self):
        """运行完整的小目标分析"""
        print("开始小目标检测能力分析...")
        
        # 分析目标分布
        size_stats = self.analyze_target_distribution()
        
        # 评估性能
        performance = self.evaluate_size_category_performance(size_stats)
        
        # 置信度分析
        confidence_analysis = self.analyze_detection_confidence_by_size(size_stats)
        
        # 困难案例
        difficult_cases = self.find_difficult_cases(size_stats)
        
        self.results = {
            'size_distribution': size_stats,
            'performance_by_size': performance,
            'confidence_analysis': confidence_analysis,
            'difficult_cases': difficult_cases
        }
        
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
        total_images = sum(len(self.results[s]['image_paths']) for s in self.results if 'image_paths' in self.results[s])
        total_detections = sum(self.results[s]['performance_metrics']['total_detections'] 
                              for s in self.results if 'performance_metrics' in self.results[s])
        
        report['summary'] = {
            'total_images_analyzed': int(total_images),
            'total_detections': int(total_detections),
            'size_category_performance': {}
        }
        
        for size_category, results in self.results.items():
            if 'performance_metrics' in results:
                report['summary']['size_category_performance'][size_category] = {
                    'image_count': int(results['total_images']),
                    'detection_count': int(results['performance_metrics']['total_detections']),
                    'avg_confidence': float(results['performance_metrics']['avg_confidence']),
                    'detection_rate': float(results['performance_metrics']['detection_rate'])
                }
        
        # 保存报告
        with open(SMALL_TARGET_REPORT_PATH, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"分析报告已保存到: {SMALL_TARGET_REPORT_PATH}")
    
    def create_visualizations(self):
        """创建可视化图表"""
        # 1. 目标尺寸分布
        categories = list(self.size_categories.keys())
        counts = [self.results['size_distribution'][cat]['count'] for cat in categories]
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 目标数量分布
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        bars1 = ax1.bar(categories, counts, color=colors)
        ax1.set_title('Target Count by Size Category', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Number of Targets')
        
        # 添加数值标签
        for bar, count in zip(bars1, counts):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{count}', ha='center', va='bottom')
        
        # 2. 平均置信度对比
        avg_confidences = [self.results['performance_by_size'][cat]['avg_confidence'] for cat in categories]
        bars2 = ax2.bar(categories, avg_confidences, color=colors)
        ax2.set_title('Average Confidence by Size Category', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Average Confidence')
        ax2.set_ylim(0, 1)
        
        for bar, conf in zip(bars2, avg_confidences):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{conf:.3f}', ha='center', va='bottom')
        
        # 3. 高置信度检测率
        high_conf_rates = [self.results['confidence_analysis'][cat]['high_conf_rate'] for cat in categories]
        bars3 = ax3.bar(categories, high_conf_rates, color=colors)
        ax3.set_title('High Confidence Detection Rate (>0.7)', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Rate')
        ax3.set_ylim(0, 1)
        
        for bar, rate in zip(bars3, high_conf_rates):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{rate:.3f}', ha='center', va='bottom')
        
        # 4. 目标面积分布
        areas_data = []
        labels = []
        for cat in categories:
            areas = self.results['size_distribution'][cat]['areas']
            if areas:
                areas_data.extend(areas)
                labels.extend([cat] * len(areas))
        
        if areas_data:
            # 修复：只有一个数据集时只传一个颜色
            if isinstance(areas_data, list) and (not hasattr(areas_data[0], '__iter__') or isinstance(areas_data[0], (int, float))):
                ax4.hist(areas_data, bins=20, alpha=0.7, color=colors[0])
            else:
                ax4.hist(areas_data, bins=20, alpha=0.7, color=colors[:len(areas_data)])
            ax4.set_title('Target Area Distribution', fontsize=14, fontweight='bold')
            ax4.set_xlabel('Target Area (pixels)')
            ax4.set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig(SMALL_TARGET_VIS_PATH, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"可视化图表已保存到: {SMALL_TARGET_VIS_PATH}")

def main():
    analyzer = SmallTargetAnalyzer()
    results = analyzer.run_analysis()
    
    print("\n=== 小目标检测能力分析完成 ===")
    print("主要发现:")
    
    # 打印关键统计
    total_targets = sum(stats['count'] for stats in results['size_distribution'].values())
    small_targets = (results['size_distribution']['tiny']['count'] + 
                    results['size_distribution']['small']['count'])
    
    print(f"- 总目标数: {total_targets}")
    print(f"- 小目标数: {small_targets} ({small_targets/total_targets*100:.1f}%)")
    
    for category in ['tiny', 'small', 'medium', 'large']:
        perf = results['performance_by_size'][category]
        conf_analysis = results['confidence_analysis'][category]
        print(f"- {category}目标: {perf['count']}个, 平均置信度 {perf['avg_confidence']:.3f}, "
              f"高置信度率 {conf_analysis['high_conf_rate']:.3f}")

if __name__ == "__main__":
    main() 