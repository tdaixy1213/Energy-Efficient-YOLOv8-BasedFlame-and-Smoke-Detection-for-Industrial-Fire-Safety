from ultralytics import YOLO
import torch
import numpy as np
from pathlib import Path
import time
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import cv2
from scipy.optimize import linear_sum_assignment
import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO
import pandas as pd
from tqdm import tqdm
import seaborn as sns
from sklearn.metrics import confusion_matrix
from scipy.optimize import linear_sum_assignment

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
        EVALUATION_DIR,
        EVALUATION_REPORT_PATH,
        EVALUATION_METRICS_PATH,
        EVALUATION_PLOTS_DIR
    )
except ImportError:
    print("警告：无法导入paths配置，使用默认路径")
    MODELS_DIR = ROOT_DIR / 'models'
    BEST_MODEL_PATH = MODELS_DIR / 'best.pt'
    TEST_IMAGES_DIR = ROOT_DIR / 'data' / 'test' / 'images'
    RESULTS_DIR = ROOT_DIR / 'results'
    EVALUATION_DIR = RESULTS_DIR / 'evaluation'
    EVALUATION_REPORT_PATH = EVALUATION_DIR / 'evaluation_report.json'
    EVALUATION_METRICS_PATH = EVALUATION_DIR / 'metrics'
    EVALUATION_PLOTS_DIR = EVALUATION_DIR / 'plots'

# 确保结果目录存在
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_METRICS_PATH.mkdir(parents=True, exist_ok=True)
EVALUATION_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

class ModelEvaluator:
    def __init__(self, model_path, data_yaml, conf_thres=0.25, iou_thres=0.5):
        """
        初始化评估器
        """
        self.model = YOLO(model_path)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = ['fire', 'smoke']
        self.metrics = {
            'fps': [],
            'inference_times': [],
            'precisions': {cls: [] for cls in self.class_names},
            'recalls': {cls: [] for cls in self.class_names},
            'f1_scores': {cls: [] for cls in self.class_names},
            'confusion_matrices': {cls: np.zeros((2, 2)) for cls in self.class_names}
        }

    def evaluate_model(self, val_data_path):
        """
        评估模型性能
        """
        print("开始模型评估...")
        val_path = Path(val_data_path)
        image_files = list(val_path.glob('*.jpg')) + list(val_path.glob('*.png'))
        
        for img_path in tqdm(image_files, desc="评估进度"):
            # 计算推理时间
            start_time = time.time()
            results = self.model(str(img_path), conf=self.conf_thres)[0]
            inference_time = time.time() - start_time
            
            self.metrics['inference_times'].append(inference_time)
            self.metrics['fps'].append(1.0 / inference_time)
            
            # 获取预测结果
            pred_boxes = results.boxes
            
            # 读取真实标签
            label_path = img_path.parent.parent / 'labels' / f"{img_path.stem}.txt"
            if not label_path.exists():
                continue
                
            true_boxes = self._read_labels(label_path)
            
            # 计算每个类别的指标
            for cls_idx, cls_name in enumerate(self.class_names):
                self._calculate_metrics(pred_boxes, true_boxes, cls_idx, cls_name)

        # 计算平均指标
        self._calculate_average_metrics()
        
        # 生成评估报告
        self._generate_report()
        
        # 绘制评估图表
        self._plot_metrics()

    def _read_labels(self, label_path):
        """
        读取YOLO格式的标签文件
        """
        boxes = []
        with open(label_path, 'r') as f:
            for line in f:
                cls, x, y, w, h = map(float, line.strip().split())
                boxes.append([cls, x, y, w, h])
        return np.array(boxes)

    def _calculate_metrics(self, pred_boxes, true_boxes, cls_idx, cls_name):
        """
        计算单个类别的评估指标
        """
        try:
            # 获取当前类别的预测和真实框
            pred_cls_boxes = pred_boxes[pred_boxes.cls == cls_idx]
            true_cls_boxes = true_boxes[true_boxes[:, 0] == cls_idx]
            
            # 如果没有预测框或真实框，更新统计信息后返回
            if len(pred_cls_boxes) == 0 and len(true_cls_boxes) == 0:
                return
            elif len(pred_cls_boxes) == 0:
                self.metrics['confusion_matrices'][cls_name][1, 0] += len(true_cls_boxes)  # FN
                self.metrics['precisions'][cls_name].append(0)
                self.metrics['recalls'][cls_name].append(0)
                self.metrics['f1_scores'][cls_name].append(0)
                return
            elif len(true_cls_boxes) == 0:
                self.metrics['confusion_matrices'][cls_name][0, 1] += len(pred_cls_boxes)  # FP
                self.metrics['precisions'][cls_name].append(0)
                self.metrics['recalls'][cls_name].append(0)
                self.metrics['f1_scores'][cls_name].append(0)
                return
            
            # 计算IOU矩阵
            ious = np.zeros((len(pred_cls_boxes), len(true_cls_boxes)))
            for i, pred_box in enumerate(pred_cls_boxes.xyxy):
                # 确保转换为numpy数组并获取正确的维度
                if isinstance(pred_box, torch.Tensor):
                    pred_box = pred_box.cpu().numpy()
                if len(pred_box.shape) == 2:
                    pred_box = pred_box[0]  # 获取第一个维度
                
                for j, true_box in enumerate(true_cls_boxes):
                    # 转换YOLO格式(x,y,w,h)到xyxy格式
                    x, y, w, h = true_box[1:]
                    x1 = float(x - w/2)
                    y1 = float(y - h/2)
                    x2 = float(x + w/2)
                    y2 = float(y + h/2)
                    true_xyxy = np.array([x1, y1, x2, y2])
                    
                    # 计算IOU
                    iou = self._calculate_iou(pred_box, true_xyxy)
                    ious[i, j] = iou
            
            # 使用匈牙利算法进行最优匹配
            matched_indices = linear_sum_assignment(-ious)
            matched_ious = ious[matched_indices]
            
            # 统计TP, FP, FN
            tp = np.sum(matched_ious >= self.iou_thres)
            fp = len(pred_cls_boxes) - tp
            fn = len(true_cls_boxes) - tp
            
            # 更新混淆矩阵
            self.metrics['confusion_matrices'][cls_name][0, 0] += tp  # TP
            self.metrics['confusion_matrices'][cls_name][0, 1] += fp  # FP
            self.metrics['confusion_matrices'][cls_name][1, 0] += fn  # FN
            
            # 计算精确率和召回率
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            # 计算F1分数
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            self.metrics['precisions'][cls_name].append(precision)
            self.metrics['recalls'][cls_name].append(recall)
            self.metrics['f1_scores'][cls_name].append(f1)
            
        except Exception as e:
            print(f"计算指标时出错: {e}")
            import traceback
            traceback.print_exc()

    def _calculate_iou(self, box1, box2):
        """
        计算两个边界框的IOU
        box1, box2: [x1, y1, x2, y2]格式的边界框坐标
        """
        try:
            # 确保输入是numpy数组并且是一维的
            box1 = np.array(box1).flatten()
            box2 = np.array(box2).flatten()
            
            if len(box1) != 4 or len(box2) != 4:
                print(f"警告: 边界框维度不正确 - box1: {box1.shape}, box2: {box2.shape}")
                return 0
            
            # 计算交集区域的坐标
            x1 = max(float(box1[0]), float(box2[0]))
            y1 = max(float(box1[1]), float(box2[1]))
            x2 = min(float(box1[2]), float(box2[2]))
            y2 = min(float(box1[3]), float(box2[3]))
            
            # 计算交集面积
            intersection = max(0, x2 - x1) * max(0, y2 - y1)
            
            # 计算两个框的面积
            box1_area = (float(box1[2]) - float(box1[0])) * (float(box1[3]) - float(box1[1]))
            box2_area = (float(box2[2]) - float(box2[0])) * (float(box2[3]) - float(box2[1]))
            
            # 计算并集面积
            union = box1_area + box2_area - intersection
            
            # 计算IOU
            iou = intersection / union if union > 0 else 0
            return iou
            
        except Exception as e:
            print(f"计算IOU时出错: {e}")
            import traceback
            traceback.print_exc()
            return 0

    def _calculate_average_metrics(self):
        """
        计算平均指标
        """
        self.avg_metrics = {
            'fps': np.mean(self.metrics['fps']),
            'inference_time': np.mean(self.metrics['inference_times']),
            'precisions': {cls: np.mean(vals) for cls, vals in self.metrics['precisions'].items()},
            'recalls': {cls: np.mean(vals) for cls, vals in self.metrics['recalls'].items()},
            'f1_scores': {cls: np.mean(vals) for cls, vals in self.metrics['f1_scores'].items()}
        }

    def _generate_report(self):
        """
        生成评估报告
        """
        report = {
            'performance': {
                'average_fps': self.avg_metrics['fps'],
                'average_inference_time': self.avg_metrics['inference_time']
            },
            'metrics_by_class': {}
        }
        
        for cls_name in self.class_names:
            report['metrics_by_class'][cls_name] = {
                'precision': self.avg_metrics['precisions'][cls_name],
                'recall': self.avg_metrics['recalls'][cls_name],
                'f1_score': self.avg_metrics['f1_scores'][cls_name]
            }
        
        # 保存报告
        with open(EVALUATION_REPORT_PATH, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=4, ensure_ascii=False)
        
        # 打印报告
        print("\n=== 模型评估报告 ===")
        print(f"平均FPS: {report['performance']['average_fps']:.2f}")
        print(f"平均推理时间: {report['performance']['average_inference_time']*1000:.2f}ms")
        print("\n类别指标:")
        for cls_name, metrics in report['metrics_by_class'].items():
            print(f"\n{cls_name}:")
            print(f"精确率: {metrics['precision']:.4f}")
            print(f"召回率: {metrics['recall']:.4f}")
            print(f"F1分数: {metrics['f1_score']:.4f}")

    def _plot_metrics(self):
        """
        绘制评估指标图表
        """
        try:
            # 设置中文字体
            plt.rcParams['font.sans-serif'] = ['SimHei']
            plt.rcParams['axes.unicode_minus'] = False
            
            # 1. 混淆矩阵
            for cls_name in self.class_names:
                plt.figure(figsize=(8, 6))
                sns.heatmap(self.metrics['confusion_matrices'][cls_name],
                           annot=True, fmt='d', cmap='Blues',
                           xticklabels=['预测正例', '预测负例'],
                           yticklabels=['真实正例', '真实负例'])
                plt.title(f'{cls_name} 混淆矩阵')
                save_path = EVALUATION_PLOTS_DIR / f'confusion_matrix_{cls_name}.png'
                plt.savefig(save_path)
                print(f"已保存混淆矩阵图表: {save_path}")
                plt.close()
            
            # 2. 性能指标对比
            plt.figure(figsize=(10, 6))
            x = np.arange(len(self.class_names))
            width = 0.25
            
            plt.bar(x - width, [self.avg_metrics['precisions'][cls] for cls in self.class_names],
                    width, label='精确率')
            plt.bar(x, [self.avg_metrics['recalls'][cls] for cls in self.class_names],
                    width, label='召回率')
            plt.bar(x + width, [self.avg_metrics['f1_scores'][cls] for cls in self.class_names],
                    width, label='F1分数')
            
            plt.xlabel('类别')
            plt.ylabel('分数')
            plt.title('模型性能指标对比')
            plt.xticks(x, self.class_names)
            plt.legend()
            save_path = EVALUATION_PLOTS_DIR / 'performance_metrics.png'
            plt.savefig(save_path)
            print(f"已保存性能指标对比图: {save_path}")
            plt.close()
            
            # 3. FPS分布
            plt.figure(figsize=(10, 6))
            plt.hist(self.metrics['fps'], bins=30)
            plt.xlabel('FPS')
            plt.ylabel('频次')
            plt.title('FPS分布')
            save_path = EVALUATION_PLOTS_DIR / 'fps_distribution.png'
            plt.savefig(save_path)
            print(f"已保存FPS分布图: {save_path}")
            plt.close()
            
            # 保存原始指标数据
            metrics_data = {
                'fps': self.metrics['fps'],
                'inference_times': self.metrics['inference_times'],
                'precisions': self.metrics['precisions'],
                'recalls': self.metrics['recalls'],
                'f1_scores': self.metrics['f1_scores'],
                'confusion_matrices': {
                    cls: matrix.tolist() 
                    for cls, matrix in self.metrics['confusion_matrices'].items()
                }
            }
            metrics_path = EVALUATION_METRICS_PATH / 'detailed_metrics.json'
            with open(metrics_path, 'w', encoding='utf-8') as f:
                json.dump(metrics_data, f, indent=4, ensure_ascii=False)
            print(f"已保存详细指标数据: {metrics_path}")
            
        except Exception as e:
            print(f"生成评估图表时出错: {e}")
            import traceback
            traceback.print_exc()

def main():
    # 加载训练好的模型
    model_path = BEST_MODEL_PATH
    model = YOLO(model_path)

    # 指定数据配置文件
    data_yaml_path = 'data/fire.yaml'

    # 创建评估器实例
    evaluator = ModelEvaluator(model_path, data_yaml_path)
    
    # 运行详细评估（生成混淆矩阵、性能指标图等）
    print("\n=== 运行详细评估 ===")
    evaluator.evaluate_model('data/test/images')

    # 在测试集上运行验证/评估
    print("\n=== 运行YOLO验证 ===")
    # 修改YOLO验证的保存路径
    metrics = model.val(
        data=data_yaml_path,
        split='test',
        project=str(EVALUATION_DIR),  # 指定项目目录
        name='yolo_val',              # 指定运行名称
        exist_ok=True                 # 允许覆盖已存在的结果
    )

    # 打印和访问关键指标
    print(f"\n--- Model Evaluation Results on Test Set ---")
    print(f"Map50-95: {metrics.box.map * 100:.2f}%")
    print(f"Map50: {metrics.box.map50 * 100:.2f}%")
    print(f"Map75: {metrics.box.map75 * 100:.2f}%")

    # 计算总体平均
    precision = np.mean(metrics.box.p)
    recall = np.mean(metrics.box.r)
    f1_score = np.mean(metrics.box.f1)
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1 Score: {f1_score * 100:.2f}%")

    # 分类别输出
    class_names = metrics.names if hasattr(metrics, 'names') else ['fire', 'smoke']
    for i, name in enumerate(class_names):
        print(f"{name} - Precision: {metrics.box.p[i] * 100:.2f}%, Recall: {metrics.box.r[i] * 100:.2f}%, F1: {metrics.box.f1[i] * 100:.2f}%")

    # 生成评估报告
    print("\n=== 生成评估报告 ===")
    report = {
        "performance": {
            "average_fps": metrics.speed['inference'] if hasattr(metrics, 'speed') else None,
            "average_inference_time": metrics.speed['inference'] * 1000 if hasattr(metrics, 'speed') else None
        },
        "metrics_by_class": {
        }
    }
    for i, name in enumerate(class_names):
        report["metrics_by_class"][name] = {
            "precision": metrics.box.p[i] * 100,
            "recall": metrics.box.r[i] * 100,
            "f1_score": metrics.box.f1[i] * 100
        }
    
    # 保存评估报告
    with open(EVALUATION_REPORT_PATH, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4, ensure_ascii=False)
    print(f"评估报告已保存至: {EVALUATION_REPORT_PATH}")

    # 生成评估图表
    print("\n=== 生成评估图表 ===")
    try:
        # 1. 混淆矩阵
        plt.figure(figsize=(12, 5))
        for i, name in enumerate(class_names):
            plt.subplot(1, 2, i+1)
            conf_matrix = np.array([[metrics.box.tp[i], metrics.box.fp[i]], 
                                  [metrics.box.fn[i], 0]])  # TN不适用于目标检测
            sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['预测正例', '预测负例'],
                       yticklabels=['真实正例', '真实负例'])
            plt.title(f'{name} 混淆矩阵')
        plt.tight_layout()
        confusion_matrix_path = EVALUATION_PLOTS_DIR / 'confusion_matrix.png'
        plt.savefig(confusion_matrix_path)
        plt.close()
        print(f"混淆矩阵已保存至: {confusion_matrix_path}")
        
        # 2. 性能指标对比
        plt.figure(figsize=(10, 6))
        x = np.arange(len(class_names))
        width = 0.25
        
        plt.bar(x - width, [metrics.box.p[i] * 100 for i in range(len(class_names))],
                width, label='精确率')
        plt.bar(x, [metrics.box.r[i] * 100 for i in range(len(class_names))],
                width, label='召回率')
        plt.bar(x + width, [metrics.box.f1[i] * 100 for i in range(len(class_names))],
                width, label='F1分数')
        
        plt.xlabel('类别')
        plt.ylabel('分数 (%)')
        plt.title('模型性能指标对比')
        plt.xticks(x, class_names)
        plt.legend()
        performance_path = EVALUATION_PLOTS_DIR / 'performance_metrics.png'
        plt.savefig(performance_path)
        plt.close()
        print(f"性能指标对比图已保存至: {performance_path}")
        
        # 3. mAP曲线
        plt.figure(figsize=(10, 6))
        plt.plot([0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
                [metrics.box.map50, metrics.box.map55, metrics.box.map60,
                 metrics.box.map65, metrics.box.map70, metrics.box.map75,
                 metrics.box.map80, metrics.box.map85, metrics.box.map90,
                 metrics.box.map95],
                marker='o')
        plt.xlabel('IoU阈值')
        plt.ylabel('mAP')
        plt.title('mAP随IoU阈值变化曲线')
        plt.grid(True)
        map_curve_path = EVALUATION_PLOTS_DIR / 'map_curve.png'
        plt.savefig(map_curve_path)
        plt.close()
        print(f"mAP曲线已保存至: {map_curve_path}")
        
    except Exception as e:
        print(f"生成评估图表时出错: {e}")
        import traceback
        traceback.print_exc()

    print("\n------------------------------------------")
    print(f"评估报告已保存至: {EVALUATION_REPORT_PATH}")
    print(f"评估图表已保存至: {EVALUATION_PLOTS_DIR}")
    print(f"评估指标数据已保存至: {EVALUATION_METRICS_PATH}")
    print(f"YOLO验证结果已保存至: {EVALUATION_DIR}/yolo_val")

if __name__ == '__main__':
    main() 