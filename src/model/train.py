from pathlib import Path
import sys
import torch
from ultralytics import YOLO
import logging
from datetime import datetime

# 添加项目根目录到Python路径
ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))

from configs.paths import (
    DATASET_CONFIG_PATH,
    YOLOV8N_MODEL_PATH,
    MODELS_DIR,
    TRAINING_LOG_PATH,
    LOGS_DIR
)
from src.utils.energy_monitor import EnergyMonitor

def setup_logging():
    """配置日志"""
    logging.basicConfig(
        filename=TRAINING_LOG_PATH,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    # 同时输出到控制台
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger('').addHandler(console)

def train_model(
    data_yaml=DATASET_CONFIG_PATH,
    model_path=YOLOV8N_MODEL_PATH,
    epochs=100,
    batch_size=16,
    imgsz=640,
    device='0' if torch.cuda.is_available() else 'cpu'
):
    """
    训练模型，包含能效监控
    
    参数:
        data_yaml: 数据集配置文件路径
        model_path: 预训练模型路径
        epochs: 训练轮数
        batch_size: 批次大小
        imgsz: 图像尺寸
        device: 训练设备
    """
    try:
        # 确保配置文件存在
        if not Path(data_yaml).exists():
            raise FileNotFoundError(f"Dataset config not found: {data_yaml}")
        
        # 确保预训练模型存在
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Pre-trained model not found: {model_path}")
        
        # 记录训练开始
        logging.info("=== 开始训练 ===")
        logging.info(f"数据集配置: {data_yaml}")
        logging.info(f"预训练模型: {model_path}")
        logging.info(f"训练设备: {device}")
        
        # 初始化能效监控器
        energy_monitor = EnergyMonitor(LOGS_DIR)
        energy_monitor.start_monitoring()
        
        # 加载模型
        model = YOLO(model_path)
        
        # 配置训练参数
        train_args = {
            'data': data_yaml,
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': imgsz,
            'device': device,
            'workers': 8,
            'amp': True,  # 使用混合精度训练
            'optimizer': 'AdamW',  # 使用AdamW优化器
            'cos_lr': True,  # 使用余弦学习率调度
            'patience': 50,  # 早停耐心值
            'save_dir': str(MODELS_DIR),  # 保存目录
            'project': 'energy_efficient',  # 项目名称
            'name': datetime.now().strftime('%Y%m%d_%H%M%S'),  # 实验名称
            'exist_ok': True,  # 允许覆盖已存在的实验目录
            'half': True,  # 使用FP16
            'cache': True,  # 缓存图像以加速训练
            'multi_scale': True,  # 多尺度训练
            'rect': True,  # 矩形训练，减少填充
            'profile': True,  # 启用性能分析
        }
        
        # 记录训练参数
        logging.info("训练参数:")
        for k, v in train_args.items():
            logging.info(f"  {k}: {v}")
        
        # 定义回调函数来记录每个批次的能效指标
        def on_train_batch_end(trainer):
            batch_time = trainer.epoch_time[-1] if trainer.epoch_time else 0
            energy_monitor.record_batch(batch_time)
            if trainer.epoch % 10 == 0:  # 每10个epoch记录一次详细指标
                energy_monitor.log_energy_metrics(f"epoch_{trainer.epoch}")
        
        # 注册回调
        model.add_callback("on_train_batch_end", on_train_batch_end)
        
        # 开始训练
        results = model.train(**train_args)
        
        # 停止能效监控并获取报告
        energy_metrics = energy_monitor.stop_monitoring()
        
        # 记录训练结果和能效指标
        logging.info("\n=== 训练完成 ===")
        logging.info(f"最佳mAP50: {results.maps[50]:.3f}")
        logging.info(f"最佳mAP50-95: {results.maps[0]:.3f}")
        logging.info("\n=== 能效指标 ===")
        for metric, value in energy_metrics.items():
            logging.info(f"{metric}: {value:.2f}")
        
        return results, energy_metrics
        
    except Exception as e:
        logging.error(f"训练过程出错: {str(e)}")
        raise

def main():
    """主函数"""
    # 设置日志
    setup_logging()
    
    try:
        # 训练模型
        results, energy_metrics = train_model()
        
        # 打印训练结果
        print("\n=== 训练结果 ===")
        print(f"最佳mAP50: {results.maps[50]:.3f}")
        print(f"最佳mAP50-95: {results.maps[0]:.3f}")
        
        # 打印能效指标
        print("\n=== 能效指标 ===")
        print(f"平均CPU使用率: {energy_metrics['avg_cpu_usage']:.2f}%")
        print(f"平均GPU使用率: {energy_metrics['avg_gpu_usage']:.2f}%")
        print(f"平均功耗: {energy_metrics['avg_power_consumption']:.2f}W")
        print(f"平均温度: {energy_metrics['avg_temperature']:.2f}°C")
        print(f"平均FPS: {energy_metrics['avg_fps']:.2f}")
        print(f"总训练时间: {energy_metrics['total_duration']:.2f}秒")
        
    except Exception as e:
        print(f"错误: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main() 