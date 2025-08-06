#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对比实验脚本
比较不同模型和方法的性能
包括不同YOLOv8模型大小、不同检测器等的对比
"""

import torch
import numpy as np
from pathlib import Path
import time
import json
import matplotlib.pyplot as plt
from ultralytics import YOLO
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import psutil
import GPUtil
from datetime import datetime

# 添加项目根目录到Python路径
ROOT_DIR = Path(__file__).parent.parent.parent.absolute()
import sys
sys.path.append(str(ROOT_DIR))

try:
    from configs.paths import (
        MODELS_DIR,
        RESULTS_DIR,
        TEST_IMAGES_DIR,
        ANALYSIS_DIR
    )
except ImportError:
    print("警告：无法导入paths配置，使用默认路径")
    MODELS_DIR = ROOT_DIR / 'models'
    RESULTS_DIR = ROOT_DIR / 'results'
    TEST_IMAGES_DIR = ROOT_DIR / 'data/test/images'
    ANALYSIS_DIR = RESULTS_DIR / 'analysis'

# 确保结果目录存在
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

class ModelComparator:
    def __init__(self):
        """初始化模型对比器"""
        # 统一测试条件
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = 1
        self.img_size = 640
        self.conf_thres = 0.25
        self.iou_thres = 0.45
        
        # 模型配置
        self.models = {
            'YOLOv8n': 'yolov8n.pt',
            'YOLOv8s': 'yolov8s.pt', 
            'YOLOv8m': 'yolov8m.pt',
            'YOLOv8l': 'yolov8l.pt',
            'YOLOv8x': 'yolov8x.pt',
            'Custom_Best': 'best.pt'
        }
        
        # 性能指标
        self.metrics = {name: {} for name in self.models.keys()}
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

    def load_model(self, model_name):
        """加载模型"""
        try:
            model_path = MODELS_DIR / self.models[model_name]
            model = YOLO(str(model_path))
            model.to(self.device)
            if self.device.type == 'cuda':
                model.model.half()  # FP16
            model.conf = self.conf_thres
            model.iou = self.iou_thres
            return model
        except Exception as e:
            print(f"加载模型 {model_name} 失败: {e}")
            return None
        
    def measure_inference_time(self, model, image_path):
        """测量推理时间和资源使用"""
        try:
            # 预热
            for _ in range(3):
                _ = model(image_path)
            torch.cuda.synchronize()  # 确保GPU操作完成
            
            # 测量推理时间
            times = []
            temps = []
            powers = []
            
            for _ in range(10):  # 多次测量取平均
                # 记录GPU状态
                if torch.cuda.is_available():
                    try:
                        gpus = GPUtil.getGPUs()
                        if gpus:
                            gpu = gpus[0]
                            temps.append(gpu.temperature)
                            powers.append(gpu.power_draw)
                    except Exception as e:
                        print(f"获取GPU状态失败: {e}")
                        temps.append(0)
                        powers.append(0)
                
                # 测量推理时间
                torch.cuda.synchronize()  # 同步GPU
                start_time = time.perf_counter()  # 使用高精度计时器
                _ = model(image_path)
                torch.cuda.synchronize()  # 同步GPU
                inference_time = (time.perf_counter() - start_time) * 1000  # 转换为毫秒
                times.append(inference_time)
            
            # 确保返回有效数值
            avg_time = np.mean(times) if times else 0
            avg_temp = np.mean(temps) if temps else 0
            avg_power = np.mean(powers) if powers else 0
            
            return {
                'inference_time': float(avg_time),
                'temperature': float(avg_temp),
                'power': float(avg_power)
            }
        except Exception as e:
            print(f"测量推理时间失败: {e}")
            # 返回默认值而不是None
            return {
                'inference_time': 0.0,
                'temperature': 0.0,
                'power': 0.0
            }

    def evaluate_models(self):
        """评估所有模型"""
        print("\n=== 开始模型评估 ===")
        
        # 获取测试图像
        test_images = list(TEST_IMAGES_DIR.glob('*.jpg')) + list(TEST_IMAGES_DIR.glob('*.png'))
        if not test_images:
            print("错误：未找到测试图像")
            return
        
        for model_name in self.models.keys():
            print(f"\n评估模型: {model_name}")
            model = self.load_model(model_name)
            if model is None:
                continue
                
            metrics = {
                'inference_times': [],
                'detection_counts': [],
                'confidences': [],
                'temperatures': [],
                'powers': [],
                'fps': []
            }
            
            for img_path in tqdm(test_images, desc=f"处理 {model_name}"):
                try:
                    # 测量性能
                    perf_metrics = self.measure_inference_time(model, str(img_path))
                    if perf_metrics:
                        metrics['inference_times'].append(perf_metrics['inference_time'])
                        metrics['temperatures'].append(perf_metrics['temperature'])
                        metrics['powers'].append(perf_metrics['power'])
                        if perf_metrics['inference_time'] > 0:
                            metrics['fps'].append(1000 / perf_metrics['inference_time'])
                    
                    # 获取检测结果
                    results = model(str(img_path))[0]
                    metrics['detection_counts'].append(len(results.boxes))
                    
                    # 记录置信度
                    if len(results.boxes) > 0:
                        metrics['confidences'].extend(results.boxes.conf.cpu().numpy())
                    
                except Exception as e:
                    print(f"处理图像 {img_path.name} 时出错: {e}")
                    continue
            
            # 计算平均值，确保不会出现NaN
            self.metrics[model_name] = {
                'avg_inference_time': float(np.mean(metrics['inference_times']) if metrics['inference_times'] else 0),
                'avg_detection_count': float(np.mean(metrics['detection_counts']) if metrics['detection_counts'] else 0),
                'avg_confidence': float(np.mean(metrics['confidences']) if metrics['confidences'] else 0),
                'avg_temperature': float(np.mean(metrics['temperatures']) if metrics['temperatures'] else 0),
                'avg_power': float(np.mean(metrics['powers']) if metrics['powers'] else 0),
                'avg_fps': float(np.mean(metrics['fps']) if metrics['fps'] else 0),
                'std_inference_time': float(np.std(metrics['inference_times']) if metrics['inference_times'] else 0),
                'std_detection_count': float(np.std(metrics['detection_counts']) if metrics['detection_counts'] else 0),
                'std_confidence': float(np.std(metrics['confidences']) if metrics['confidences'] else 0)
            }
            
            # 打印当前模型的性能指标
            print(f"\n{model_name} 性能指标:")
            print(f"平均推理时间: {self.metrics[model_name]['avg_inference_time']:.2f}ms")
            print(f"平均FPS: {self.metrics[model_name]['avg_fps']:.2f}")
            print(f"平均检测数量: {self.metrics[model_name]['avg_detection_count']:.2f}")
            print(f"平均置信度: {self.metrics[model_name]['avg_confidence']:.2f}")
            if self.metrics[model_name]['avg_temperature'] > 0:
                print(f"平均GPU温度: {self.metrics[model_name]['avg_temperature']:.1f}°C")
            if self.metrics[model_name]['avg_power'] > 0:
                print(f"平均GPU功耗: {self.metrics[model_name]['avg_power']:.1f}W")

    def plot_comparison_charts(self):
        """绘制对比图表"""
        try:
            plt.figure(figsize=(20, 15))
            
            # 1. 推理时间对比
            plt.subplot(2, 2, 1)
            self._plot_inference_time_comparison()
            
            # 2. 检测数量对比
            plt.subplot(2, 2, 2)
            self._plot_detection_count_comparison()
            
            # 3. 置信度对比
            plt.subplot(2, 2, 3)
            self._plot_confidence_comparison()
            
            # 4. 综合性能雷达图
            plt.subplot(2, 2, 4)
            self._plot_radar_chart()
            
            plt.tight_layout()
            
            # 保存图表
            save_path = ANALYSIS_DIR / 'model_comparison_charts.png'
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n对比图表已保存至: {save_path}")
            plt.close()
            
            # 保存详细指标数据
            self._save_metrics_data()
            
        except Exception as e:
            print(f"绘制对比图表时出错: {e}")

    def _plot_inference_time_comparison(self):
        """绘制推理时间对比图"""
        models = list(self.metrics.keys())
        times = [self.metrics[m]['avg_inference_time'] for m in models]
        std_times = [self.metrics[m]['std_inference_time'] for m in models]
        
        plt.bar(models, times, yerr=std_times, capsize=5)
        plt.title('Average Inference Time Comparison')
        plt.ylabel('Time (ms)')
        plt.xticks(rotation=45)
        
        # 添加数值标签
        for i, v in enumerate(times):
            plt.text(i, v + std_times[i], f'{v:.1f}ms', ha='center')

    def _plot_detection_count_comparison(self):
        """绘制检测数量对比图"""
        models = list(self.metrics.keys())
        counts = [self.metrics[m]['avg_detection_count'] for m in models]
        std_counts = [self.metrics[m]['std_detection_count'] for m in models]
        
        plt.bar(models, counts, yerr=std_counts, capsize=5)
        plt.title('Average Detection Count Comparison')
        plt.ylabel('Detection Count')
        plt.xticks(rotation=45)
        
        # 添加数值标签
        for i, v in enumerate(counts):
            plt.text(i, v + std_counts[i], f'{v:.2f}', ha='center')

    def _plot_confidence_comparison(self):
        """绘制置信度对比图"""
        models = list(self.metrics.keys())
        confs = [self.metrics[m]['avg_confidence'] for m in models]
        std_confs = [self.metrics[m]['std_confidence'] for m in models]
        
        plt.bar(models, confs, yerr=std_confs, capsize=5)
        plt.title('Average Confidence Comparison')
        plt.ylabel('Confidence')
        plt.xticks(rotation=45)
        
        # 添加数值标签
        for i, v in enumerate(confs):
            plt.text(i, v + std_confs[i], f'{v:.3f}', ha='center')

    def _plot_radar_chart(self):
        """绘制综合性能雷达图"""
        # 选择三个关键指标
        metrics = ['Speed', 'Detection Count', 'Confidence']
        
        # 归一化数据
        speed_scores = self._normalize_metric([1000/self.metrics[m]['avg_inference_time'] for m in self.models])
        count_scores = self._normalize_metric([self.metrics[m]['avg_detection_count'] for m in self.models])
        conf_scores = self._normalize_metric([self.metrics[m]['avg_confidence'] for m in self.models])
        
        # 设置雷达图
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))  # 闭合图形
        
        ax = plt.subplot(2, 2, 4, projection='polar')
        ax.set_title('Comprehensive Performance Radar Chart')
        
        # 绘制每个模型的数据
        for i, model in enumerate(self.models):
            values = [speed_scores[i], count_scores[i], conf_scores[i]]
            values = np.concatenate((values, [values[0]]))  # 闭合图形
            ax.plot(angles, values, 'o-', linewidth=2, label=model)
            ax.fill(angles, values, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([f'{m}\n(Normalized)' for m in metrics])
        ax.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))

    def _normalize_metric(self, values):
        """归一化指标数据"""
        min_val = min(values)
        max_val = max(values)
        if max_val == min_val:
            return [1.0 for _ in values]
        return [(v - min_val) / (max_val - min_val) for v in values]

    def _save_metrics_data(self):
        """保存详细的指标数据"""
        try:
            # 转换numpy类型为Python原生类型
            metrics_data = {}
            for model_name, metrics in self.metrics.items():
                metrics_data[model_name] = {
                    'avg_inference_time': float(metrics['avg_inference_time']),
                    'avg_detection_count': float(metrics['avg_detection_count']),
                    'avg_confidence': float(metrics['avg_confidence']),
                    'avg_temperature': float(metrics['avg_temperature']),
                    'avg_power': float(metrics['avg_power']),
                    'avg_fps': float(metrics['avg_fps']),
                    'std_inference_time': float(metrics['std_inference_time']),
                    'std_detection_count': float(metrics['std_detection_count']),
                    'std_confidence': float(metrics['std_confidence'])
                }
            
            # 保存为JSON
            save_path = ANALYSIS_DIR / 'model_comparison_metrics.json'
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(metrics_data, f, indent=4, ensure_ascii=False)
            print(f"详细指标数据已保存至: {save_path}")
            
        except Exception as e:
            print(f"保存指标数据失败: {str(e)}")
            import traceback
            traceback.print_exc()

def main():
    """主函数"""
    try:
        print("开始模型对比实验...")
        comparator = ModelComparator()
        comparator.evaluate_models()
        comparator.plot_comparison_charts()
        print("\n模型对比实验完成！")
        
    except Exception as e:
        print(f"运行模型对比实验时出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main() 