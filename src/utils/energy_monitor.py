import psutil
import time
import logging
import json
from pathlib import Path
import torch
import numpy as np
from datetime import datetime
import GPUtil
from threading import Thread
from queue import Queue
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# 添加项目根目录到Python路径
if getattr(sys, 'frozen', False):
    # 如果是打包后的可执行文件
    ROOT_DIR = Path(sys._MEIPASS).parent
else:
    # 获取当前文件的绝对路径
    current_file = Path(__file__).resolve()
    # 获取项目根目录（假设是src的父目录）
    ROOT_DIR = current_file.parent.parent.parent

# 将项目根目录添加到Python路径
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from configs.paths import (
        RESULTS_DIR,
        LOGS_DIR,
        METRICS_DIR,
        ENERGY_LOG_PATH,
        ENERGY_METRICS_DIR
    )
except ImportError:
    print("警告：无法导入paths配置，使用默认路径")
    RESULTS_DIR = ROOT_DIR / 'results'
    LOGS_DIR = RESULTS_DIR / 'logs'
    METRICS_DIR = RESULTS_DIR / 'metrics'
    ENERGY_LOG_PATH = LOGS_DIR / 'energy_metrics.log'
    ENERGY_METRICS_DIR = METRICS_DIR / 'energy'

# 确保目录存在
for dir_path in [LOGS_DIR, METRICS_DIR, ENERGY_METRICS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

class EnergyMonitor:
    """能效监控类，用于跟踪和记录模型训练和推理过程中的能耗指标"""
    
    def __init__(self, log_dir=ENERGY_METRICS_DIR, sampling_interval=1.0):
        """
        初始化能效监控器
        
        参数:
            log_dir: 日志保存目录，默认使用配置中的ENERGY_METRICS_DIR
            sampling_interval: 采样间隔（秒）
        """
        if sampling_interval <= 0:
            raise ValueError("采样间隔必须大于0")
            
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.sampling_interval = sampling_interval
        
        # 初始化日志记录器
        self._setup_logger()
        
        # 初始化指标记录
        self.metrics = {
            # 核心指标
            'fps': [],              # 帧率
            'power_consumption': [], # 功耗
            'temperature': [],      # 温度
            'inference_times': [],  # 推理时间
            'batch_times': [],      # 批处理时间
            
            # CPU指标
            'cpu_usage': [],        # CPU使用率
            'cpu_frequency': [],    # CPU频率
            
            # 内存指标
            'memory_usage': [],     # 内存使用率
            'memory_available': [], # 可用内存
            
            # GPU指标
            'gpu_usage': [],        # GPU使用率
            'gpu_memory_usage': [], # GPU内存使用率
            'gpu_memory_total': [], # GPU总内存
            'gpu_memory_used': [],  # GPU已用内存
            'gpu_frequency': [],    # GPU频率
        }
        
        # 检查GPU可用性
        self.has_gpu = torch.cuda.is_available()
        if self.has_gpu:
            self.logger.info(f"使用GPU: {torch.cuda.get_device_name(0)}")
            self.baseline_power = self._get_gpu_power_limit()
        else:
            self.logger.info("使用CPU模式")
        
        # 监控线程和控制
        self._monitoring = False
        self._monitor_thread = None
        self._metrics_queue = Queue()
    
    def _setup_logger(self):
        """设置日志记录器"""
        self.logger = logging.getLogger('energy_monitor')
        self.logger.setLevel(logging.INFO)
        
        # 清除现有的处理器，并确保它们被正确关闭
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
        
        # 添加文件处理器
        file_handler = logging.FileHandler(ENERGY_LOG_PATH, encoding='utf-8')
        file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        )
        self.logger.addHandler(file_handler)
        
        # 添加控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(
            logging.Formatter('%(levelname)s: %(message)s')
        )
        self.logger.addHandler(console_handler)

    def __del__(self):
        """析构函数，确保资源被正确释放"""
        if hasattr(self, 'logger'):
            for handler in self.logger.handlers[:]:
                handler.close()
                self.logger.removeHandler(handler)
    
    def _get_gpu_power_limit(self):
        """获取GPU的功耗限制"""
        try:
            if self.has_gpu:
                gpus = GPUtil.getGPUs()
                if gpus:
                    return gpus[0].maxPowerLimit
        except:
            pass
        return 0
    
    def start_monitoring(self, tag='default'):
        """开始监控会话"""
        if self._monitoring:
            self.logger.warning("监控已在运行中")
            return
            
        self.start_time = time.time()
        self.session_tag = tag
        self._monitoring = True
        
        # 启动监控线程
        self._monitor_thread = Thread(target=self._continuous_monitoring)
        self._monitor_thread.daemon = True  # 设置为守护线程
        self._monitor_thread.start()
        
        self.logger.info(f"开始能效监控会话: {tag}")
        
        # 记录初始状态
        initial_metrics = self._collect_metrics()
        self.logger.info("初始系统状态:")
        for key, value in initial_metrics.items():
            if isinstance(value, (int, float)):
                self.logger.info(f"  {key}: {value:.2f}")
    
    def stop_monitoring(self):
        """停止监控并生成报告"""
        if not self._monitoring:
            self.logger.warning("没有正在运行的监控会话")
            return None
            
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)  # 等待线程结束
        
        duration = time.time() - self.start_time
        
        # 计算关键指标
        avg_metrics = self._calculate_average_metrics()
        efficiency_score = self._calculate_efficiency_score(avg_metrics)
        suggestions = self._generate_optimization_suggestions(avg_metrics)
        
        # 创建报告
        report = {
            'session_tag': self.session_tag,
            'duration': duration,
            'average_metrics': avg_metrics,
            'efficiency_score': efficiency_score,
            'optimization_suggestions': suggestions,
            'detailed_metrics': self.metrics
        }
        
        # 保存报告
        try:
            self._save_report(report)
        except Exception as e:
            self.logger.error(f"保存报告时出错: {e}")
        
        self.logger.info(f"监控会话结束 ({self.session_tag})")
        self.logger.info(f"能效评分: {efficiency_score:.1f}")
        self.logger.info(f"监控时长: {duration:.1f} 秒")
        
        return report
    
    def _continuous_monitoring(self):
        """持续监控系统指标"""
        while self._monitoring:
            try:
                metrics = self._collect_metrics()
                self._metrics_queue.put(metrics)
                time.sleep(self.sampling_interval)
            except Exception as e:
                self.logger.error(f"Error in monitoring: {e}")
    
    def _collect_metrics(self):
        """收集当前系统指标"""
        metrics = {}
        
        try:
            # CPU指标
            metrics['cpu_usage'] = psutil.cpu_percent(interval=None)
            metrics['cpu_frequency'] = psutil.cpu_freq().current if hasattr(psutil.cpu_freq(), 'current') else 0
            
            # 内存指标
            memory = psutil.virtual_memory()
            metrics['memory_usage'] = memory.percent
            metrics['memory_available'] = memory.available / (1024 * 1024 * 1024)  # GB
            
            # 磁盘IO
            try:
                disk_io = psutil.disk_io_counters()
                metrics['disk_read'] = disk_io.read_bytes / (1024 * 1024)  # MB
                metrics['disk_write'] = disk_io.write_bytes / (1024 * 1024)  # MB
            except Exception as e:
                self.logger.warning(f"无法获取磁盘IO信息: {e}")
                metrics['disk_read'] = 0
                metrics['disk_write'] = 0
            
            # 网络IO
            try:
                net_io = psutil.net_io_counters()
                metrics['net_sent'] = net_io.bytes_sent / (1024 * 1024)  # MB
                metrics['net_recv'] = net_io.bytes_recv / (1024 * 1024)  # MB
            except Exception as e:
                self.logger.warning(f"无法获取网络IO信息: {e}")
                metrics['net_sent'] = 0
                metrics['net_recv'] = 0
            
            # GPU指标
            if self.has_gpu:
                try:
                    gpu = GPUtil.getGPUs()[0]
                    metrics['gpu_usage'] = gpu.load * 100
                    metrics['gpu_memory_usage'] = gpu.memoryUtil * 100
                    metrics['gpu_memory_total'] = gpu.memoryTotal
                    metrics['gpu_memory_used'] = gpu.memoryUsed
                    metrics['gpu_temperature'] = gpu.temperature
                    metrics['gpu_power'] = gpu.powerDraw if hasattr(gpu, 'powerDraw') else 0
                    metrics['gpu_frequency'] = gpu.memoryClockRate if hasattr(gpu, 'memoryClockRate') else 0
                    
                    # CUDA特定指标
                    if torch.cuda.is_available():
                        metrics['cuda_memory_allocated'] = torch.cuda.memory_allocated() / (1024 * 1024 * 1024)  # GB
                        metrics['cuda_memory_cached'] = torch.cuda.memory_reserved() / (1024 * 1024 * 1024)  # GB
                        metrics['cuda_device_name'] = torch.cuda.get_device_name(0)
                except Exception as e:
                    self.logger.warning(f"无法获取GPU指标: {e}")
                    # 设置默认值
                    for key in ['gpu_usage', 'gpu_memory_usage', 'gpu_temperature', 'gpu_power']:
                        metrics[key] = 0
        except Exception as e:
            self.logger.error(f"收集系统指标时出错: {e}")
            # 设置基本默认值
            metrics.update({
                'cpu_usage': 0,
                'memory_usage': 0,
                'gpu_usage': 0 if self.has_gpu else None,
                'gpu_memory_usage': 0 if self.has_gpu else None
            })
        
        return metrics
    
    def _calculate_average_metrics(self):
        """计算平均指标"""
        avg_metrics = {}
        for key, values in self.metrics.items():
            if values:
                avg_metrics[key] = np.mean(values)
        return avg_metrics
    
    def _calculate_efficiency_score(self, metrics):
        """
        计算综合能效评分
        
        评分标准：
        - FPS/功耗比
        - 温度控制
        - 资源利用率
        - 内存效率
        """
        score = 100  # 基础分
        
        if self.has_gpu:
            # FPS/功耗比评分 (30分)
            fps_per_watt = metrics.get('fps', 0) / (metrics.get('power_consumption', 1) + 1e-6)
            score += min(30, fps_per_watt * 10)
            
            # 温度控制评分 (20分)
            temp_score = max(0, 20 - (metrics.get('temperature', 0) - 50) * 0.5)
            score += temp_score
            
            # GPU利用率评分 (20分)
            gpu_usage = metrics.get('gpu_usage', 0)
            if 60 <= gpu_usage <= 95:
                score += 20
            else:
                score += 20 * (1 - abs(gpu_usage - 77.5) / 77.5)
            
            # 内存效率评分 (30分)
            memory_score = 30 * (1 - metrics.get('gpu_memory_usage', 0) / 100)
            score += memory_score
        else:
            # CPU模式评分
            cpu_usage = metrics.get('cpu_usage', 0)
            if 50 <= cpu_usage <= 85:
                score += 40
            else:
                score += 40 * (1 - abs(cpu_usage - 67.5) / 67.5)
            
            memory_score = 60 * (1 - metrics.get('memory_usage', 0) / 100)
            score += memory_score
        
        return min(100, max(0, score))
    
    def _generate_optimization_suggestions(self, metrics):
        """生成优化建议"""
        suggestions = []
        
        if self.has_gpu:
            # GPU相关建议
            if metrics.get('gpu_usage', 0) < 50:
                suggestions.append({
                    'category': 'GPU利用率',
                    'issue': 'GPU利用率过低',
                    'suggestion': '考虑增加批次大小或使用数据预取'
                })
            elif metrics.get('gpu_usage', 0) > 95:
                suggestions.append({
                    'category': 'GPU利用率',
                    'issue': 'GPU过度使用',
                    'suggestion': '考虑减小批次大小或启用混合精度训练'
                })
            
            if metrics.get('temperature', 0) > 80:
                suggestions.append({
                    'category': '温度控制',
                    'issue': 'GPU温度过高',
                    'suggestion': '考虑降低时钟频率或改善散热条件'
                })
            
            if metrics.get('gpu_memory_usage', 0) > 90:
                suggestions.append({
                    'category': '内存管理',
                    'issue': 'GPU内存使用率过高',
                    'suggestion': '启用梯度检查点或使用混合精度训练'
                })
        
        # CPU相关建议
        if metrics.get('cpu_usage', 0) > 90:
            suggestions.append({
                'category': 'CPU利用率',
                'issue': 'CPU过度使用',
                'suggestion': '检查数据加载和预处理流程，考虑使用多进程'
            })
        
        if metrics.get('memory_usage', 0) > 90:
            suggestions.append({
                'category': '系统内存',
                'issue': '系统内存使用率过高',
                'suggestion': '减小数据加载批次或启用内存缓存'
            })
        
        return suggestions
    
    def _save_report(self, report):
        """保存监控报告"""
        try:
            # 生成文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # 确保所有指标数组长度一致
            min_length = float('inf')
            for values in self.metrics.values():
                if values:
                    min_length = min(min_length, len(values))
            
            if min_length == float('inf'):
                min_length = 0
            
            # 截断所有数组到相同长度
            metrics_data = {}
            for key, values in self.metrics.items():
                if values:
                    metrics_data[key] = values[:min_length]
                else:
                    metrics_data[key] = []
            
            # 更新报告中的详细指标
            report['detailed_metrics'] = metrics_data
            
            # 保存JSON报告
            report_file = self.log_dir / f'energy_report_{self.session_tag}_{timestamp}.json'
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            
            # 保存CSV格式的详细指标
            metrics_file = self.log_dir / f'detailed_metrics_{self.session_tag}_{timestamp}.csv'
            if metrics_data and any(len(v) > 0 for v in metrics_data.values()):
                df = pd.DataFrame(metrics_data)
                df.to_csv(metrics_file, index=False, encoding='utf-8')
            else:
                # 创建空的CSV文件
                with open(metrics_file, 'w', encoding='utf-8') as f:
                    f.write(','.join(metrics_data.keys()) + '\n')
            
            # 生成可视化报告
            vis_dir = self.log_dir / f'visualizations_{self.session_tag}_{timestamp}'
            vis_dir.mkdir(exist_ok=True)
            self._generate_visualization(report, vis_dir)
            
            self.logger.info(f"能效监控报告已保存:")
            self.logger.info(f"- JSON报告: {report_file}")
            self.logger.info(f"- 详细指标: {metrics_file}")
            self.logger.info(f"- 可视化报告: {vis_dir}")
            
        except Exception as e:
            self.logger.error(f"保存监控报告时出错: {e}")
            raise
    
    def _generate_visualization(self, report, save_dir):
        """生成可视化报告"""
        try:
            # 设置中文字体
            plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
            plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
            
            # 设置样式
            plt.style.use('default')
            
            # 1. 时间序列图
            self._plot_time_series(save_dir)
            
            # 2. 资源使用率图
            self._plot_resource_usage(save_dir)
            
            # 3. 能效评分雷达图
            self._plot_efficiency_radar(report, save_dir)
            
            # 4. 性能指标热图
            self._plot_metrics_heatmap(save_dir)
            
            # 5. GPU内存使用趋势图
            if self.has_gpu:
                self._plot_gpu_memory_trend(save_dir)
            
            # 6. 系统资源趋势图
            self._plot_system_resources_trend(save_dir)
            
            # 7. 生成HTML报告
            self._generate_html_report(report, save_dir)
            
        except Exception as e:
            self.logger.error(f"生成可视化报告时出错: {e}")
            raise
        finally:
            plt.close('all')  # 确保所有图形都被关闭

    def _plot_time_series(self, save_dir):
        """绘制时间序列图"""
        try:
            plt.figure(figsize=(12, 6))
            
            metrics_to_plot = {
                'fps': 'FPS',
                'power_consumption': '功耗 (W)',
                'temperature': '温度 (°C)'
            }
            
            for metric, label in metrics_to_plot.items():
                if self.metrics[metric]:
                    data = np.array(self.metrics[metric])
                    # 使用移动平均平滑曲线
                    window = min(5, len(data))
                    smoothed = np.convolve(data, np.ones(window)/window, mode='valid')
                    plt.plot(smoothed, label=label)
            
            plt.title('性能指标随时间变化')
            plt.xlabel('采样点')
            plt.ylabel('数值')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.tight_layout()
            
            # 保存高DPI图像
            plt.savefig(save_dir / 'time_series.png', dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            self.logger.error(f"绘制时间序列图时出错: {e}")
            plt.close()

    def _plot_resource_usage(self, save_dir):
        """绘制资源使用率图"""
        plt.figure(figsize=(10, 6))
        
        resources = ['cpu_usage', 'memory_usage', 'gpu_usage', 'gpu_memory_usage']
        usage_data = []
        
        for resource in resources:
            if self.metrics[resource]:
                usage_data.append(np.mean(self.metrics[resource]))
        
        if usage_data:
            plt.bar(range(len(resources)), usage_data)
            plt.xticks(range(len(resources)), [r.replace('_', ' ').title() for r in resources])
            plt.title('Average Resource Usage')
            plt.ylabel('Usage (%)')
            plt.savefig(save_dir / 'resource_usage.png')
            plt.close()
    
    def _plot_efficiency_radar(self, report, save_dir):
        """绘制能效评分雷达图"""
        plt.figure(figsize=(8, 8))
        
        categories = ['Performance', 'Power Efficiency', 'Temperature', 'Resource Usage']
        values = [
            report['efficiency_score'] / 100,
            1 - report['average_metrics'].get('power_consumption', 0) / 100,
            1 - report['average_metrics'].get('temperature', 0) / 100,
            1 - (report['average_metrics'].get('gpu_usage', 0) +
                 report['average_metrics'].get('memory_usage', 0)) / 200
        ]
        
        angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False)
        values = np.concatenate((values, [values[0]]))
        angles = np.concatenate((angles, [angles[0]]))
        
        ax = plt.subplot(111, polar=True)
        ax.plot(angles, values)
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        
        plt.title('Energy Efficiency Score')
        plt.savefig(save_dir / 'efficiency_radar.png')
        plt.close()
    
    def _plot_metrics_heatmap(self, save_dir):
        """绘制性能指标热图"""
        metrics_data = {}
        min_length = float('inf')
        
        # 首先找出最短的数据长度
        for key, values in self.metrics.items():
            if values and key not in ['inference_times', 'batch_times']:
                min_length = min(min_length, len(values))
        
        # 截取所有数据到相同长度
        for key, values in self.metrics.items():
            if values and key not in ['inference_times', 'batch_times']:
                metrics_data[key] = values[:min_length]
        
        if metrics_data:
            df = pd.DataFrame(metrics_data)
            plt.figure(figsize=(12, 8))
            sns.heatmap(df.corr(), annot=True, cmap='coolwarm', center=0)
            plt.title('Metrics Correlation Heatmap')
            plt.tight_layout()
            plt.savefig(save_dir / 'metrics_heatmap.png')
            plt.close()
    
    def _plot_gpu_memory_trend(self, save_dir):
        """绘制GPU内存使用趋势图"""
        try:
            plt.figure(figsize=(12, 6))
            
            if 'gpu_memory_used' in self.metrics and self.metrics['gpu_memory_used']:
                memory_used = np.array(self.metrics['gpu_memory_used'])
                total_memory = self.metrics.get('gpu_memory_total', [0])[0]
                
                plt.plot(memory_used, label='已用内存', color='#2196F3')
                plt.axhline(y=total_memory, color='#FF5722', linestyle='--', 
                          label=f'总内存 ({total_memory:.1f}GB)')
                
                plt.fill_between(range(len(memory_used)), memory_used, 
                               alpha=0.3, color='#2196F3')
                
                plt.title('GPU内存使用趋势')
                plt.xlabel('采样点')
                plt.ylabel('内存使用量 (GB)')
                plt.legend()
                plt.grid(True, linestyle='--', alpha=0.7)
                
                # 添加利用率标注
                avg_usage = np.mean(memory_used) / total_memory * 100
                plt.text(0.02, 0.98, f'平均利用率: {avg_usage:.1f}%',
                        transform=plt.gca().transAxes,
                        bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
                
                plt.tight_layout()
                plt.savefig(save_dir / 'gpu_memory_trend.png', dpi=300, bbox_inches='tight')
            
            plt.close()
            
        except Exception as e:
            self.logger.error(f"绘制GPU内存趋势图时出错: {e}")
            plt.close()

    def _plot_system_resources_trend(self, save_dir):
        """绘制系统资源使用趋势图"""
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # CPU和内存使用率
            if self.metrics['cpu_usage']:
                line1, = ax1.plot(self.metrics['cpu_usage'], 
                                label='CPU使用率', color='#4CAF50')
            if self.metrics['memory_usage']:
                line2, = ax1.plot(self.metrics['memory_usage'], 
                                label='内存使用率', color='#2196F3')
            
            if self.metrics['cpu_usage'] or self.metrics['memory_usage']:
                ax1.legend(handles=[line1, line2] if 'line1' in locals() and 'line2' in locals()
                         else [line1] if 'line1' in locals()
                         else [line2] if 'line2' in locals()
                         else [])
            
            ax1.set_title('CPU和内存使用率趋势')
            ax1.set_ylabel('使用率 (%)')
            ax1.grid(True, linestyle='--', alpha=0.7)
            
            # IO活动
            if 'disk_read' in self.metrics and 'disk_write' in self.metrics:
                disk_read = self.metrics.get('disk_read', [])
                disk_write = self.metrics.get('disk_write', [])
                
                if disk_read:
                    line3, = ax2.plot(disk_read, label='磁盘读取', color='#FF9800')
                if disk_write:
                    line4, = ax2.plot(disk_write, label='磁盘写入', color='#F44336')
                
                if disk_read or disk_write:
                    ax2.legend(handles=[line3, line4] if 'line3' in locals() and 'line4' in locals()
                             else [line3] if 'line3' in locals()
                             else [line4] if 'line4' in locals()
                             else [])
            
            ax2.set_title('磁盘IO活动')
            ax2.set_xlabel('采样点')
            ax2.set_ylabel('IO速率 (MB/s)')
            ax2.grid(True, linestyle='--', alpha=0.7)
            
            plt.tight_layout()
            plt.savefig(save_dir / 'system_resources_trend.png', dpi=300, bbox_inches='tight')
            
        except Exception as e:
            self.logger.error(f"绘制系统资源趋势图时出错: {e}")
        finally:
            plt.close()

    def _generate_html_report(self, report, save_dir):
        """生成HTML格式的报告"""
        try:
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="utf-8">
                <title>能效监控报告</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                    .container {{ max-width: 1200px; margin: 0 auto; }}
                    .header {{ background-color: #2196F3; color: white; padding: 20px; border-radius: 5px; }}
                    .section {{ margin: 20px 0; padding: 20px; border: 1px solid #ddd; border-radius: 5px; }}
                    .metric {{ display: inline-block; margin: 10px; padding: 15px; background-color: #f5f5f5; border-radius: 5px; }}
                    .chart {{ margin: 20px 0; text-align: center; }}
                    .chart img {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 5px; }}
                </style>
            </head>
            <body>
                <div class="container">
                    <div class="header">
                        <h1>能效监控报告</h1>
                        <p>会话标识: {report['session_tag']}</p>
                        <p>监控时长: {report['duration']:.2f} 秒</p>
                    </div>
                    
                    <div class="section">
                        <h2>性能评分</h2>
                        <div class="metric">
                            <h3>综合能效评分: {report['efficiency_score']:.1f}</h3>
                        </div>
                    </div>
                    
                    <div class="section">
                        <h2>平均指标</h2>
                        {self._generate_metrics_html(report['average_metrics'])}
                    </div>
                    
                    <div class="section">
                        <h2>优化建议</h2>
                        {self._generate_suggestions_html(report['optimization_suggestions'])}
                    </div>
                    
                    <div class="section">
                        <h2>可视化图表</h2>
                        <div class="chart">
                            <h3>时间序列趋势</h3>
                            <img src="time_series.png" alt="时间序列图">
                        </div>
                        <div class="chart">
                            <h3>资源使用情况</h3>
                            <img src="resource_usage.png" alt="资源使用图">
                        </div>
                        <div class="chart">
                            <h3>能效评分雷达图</h3>
                            <img src="efficiency_radar.png" alt="雷达图">
                        </div>
                        <div class="chart">
                            <h3>指标相关性热图</h3>
                            <img src="metrics_heatmap.png" alt="热图">
                        </div>
                    </div>
                </div>
            </body>
            </html>
            """
            
            with open(save_dir / 'report.html', 'w', encoding='utf-8') as f:
                f.write(html_content)
                
        except Exception as e:
            self.logger.error(f"生成HTML报告时出错: {e}")

    def _generate_metrics_html(self, metrics):
        """生成指标HTML代码"""
        html = '<div class="metrics-container">'
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                html += f"""
                <div class="metric">
                    <h4>{key.replace('_', ' ').title()}</h4>
                    <p>{value:.2f}</p>
                </div>
                """
        html += '</div>'
        return html

    def _generate_suggestions_html(self, suggestions):
        """生成优化建议HTML代码"""
        if not suggestions:
            return '<p>没有需要优化的建议。</p>'
            
        html = '<ul>'
        for suggestion in suggestions:
            html += f"""
            <li>
                <strong>{suggestion['category']}</strong>: {suggestion['issue']}
                <br>建议: {suggestion['suggestion']}
            </li>
            """
        html += '</ul>'
        return html
    
    def record_inference(self, inference_time):
        """记录单次推理的时间和FPS"""
        self.metrics['inference_times'].append(inference_time)
        self.metrics['fps'].append(1.0 / inference_time if inference_time > 0 else 0)
        
        # 更新队列中的指标
        while not self._metrics_queue.empty():
            metrics = self._metrics_queue.get()
            for key, value in metrics.items():
                if key in self.metrics:
                    self.metrics[key].append(value)
    
    def record_batch(self, batch_time):
        """记录训练批次的时间"""
        self.metrics['batch_times'].append(batch_time)
        
        # 更新队列中的指标
        while not self._metrics_queue.empty():
            metrics = self._metrics_queue.get()
            for key, value in metrics.items():
                if key in self.metrics:
                    self.metrics[key].append(value)
    
    def get_current_metrics(self):
        """获取当前指标的快照"""
        metrics = self._collect_metrics()
        
        # 添加FPS信息
        if self.metrics['fps']:
            metrics['current_fps'] = self.metrics['fps'][-1]
        else:
            metrics['current_fps'] = 0
        
        return metrics
    
    def log_energy_metrics(self, phase='unknown'):
        """记录当前能效指标"""
        metrics = self.get_current_metrics()
        self.logger.info(f"Energy metrics ({phase}):")
        for key, value in metrics.items():
            self.logger.info(f"  {key}: {value:.2f}")
    
    def get_optimization_status(self):
        """获取当前优化状态"""
        metrics = self.get_current_metrics()
        status = {
            'efficiency_score': self._calculate_efficiency_score(metrics),
            'current_metrics': metrics,
            'optimization_suggestions': self._generate_optimization_suggestions(metrics)
        }
        return status 