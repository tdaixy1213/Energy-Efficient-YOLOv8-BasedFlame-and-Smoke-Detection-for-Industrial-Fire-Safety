import unittest
import time
import torch
from pathlib import Path
import numpy as np
from energy_monitor import EnergyMonitor
import json
import pandas as pd

class TestEnergyMonitor(unittest.TestCase):
    """能效监控器测试类"""
    
    def setUp(self):
        """测试前的设置"""
        self.test_dir = Path('results/test_energy_monitor')
        self.test_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = EnergyMonitor(log_dir=self.test_dir)
        
    def tearDown(self):
        """测试后的清理"""
        # 确保监控已停止
        if hasattr(self, 'monitor') and self.monitor._monitoring:
            self.monitor.stop_monitoring()
    
    def test_initialization(self):
        """测试初始化"""
        # 测试基本属性
        self.assertIsNotNone(self.monitor)
        self.assertTrue(self.test_dir.exists())
        self.assertEqual(self.monitor.sampling_interval, 1.0)
        
        # 测试指标初始化
        for metric_list in self.monitor.metrics.values():
            self.assertEqual(len(metric_list), 0)
        
        # 测试日志设置
        self.assertIsNotNone(self.monitor.logger)
        self.assertEqual(len(self.monitor.logger.handlers), 2)  # 文件和控制台处理器
        
    def test_gpu_detection(self):
        """测试GPU检测"""
        has_gpu = torch.cuda.is_available()
        self.assertEqual(self.monitor.has_gpu, has_gpu)
        if has_gpu:
            self.assertIsNotNone(self.monitor.baseline_power)
        
    def test_metrics_collection(self):
        """测试指标收集"""
        metrics = self.monitor._collect_metrics()
        
        # 测试必需的指标
        required_metrics = [
            'cpu_usage', 'memory_usage',
            'memory_available', 'disk_read', 'disk_write'
        ]
        for metric in required_metrics:
            self.assertIn(metric, metrics)
        
        # 测试指标值范围
        self.assertGreaterEqual(metrics['cpu_usage'], 0)
        self.assertLessEqual(metrics['cpu_usage'], 100)
        self.assertGreaterEqual(metrics['memory_usage'], 0)
        self.assertLessEqual(metrics['memory_usage'], 100)
        self.assertGreaterEqual(metrics['memory_available'], 0)
        
        # 测试GPU指标（如果可用）
        if self.monitor.has_gpu:
            gpu_metrics = [
                'gpu_usage', 'gpu_memory_usage',
                'gpu_memory_total', 'gpu_memory_used'
            ]
            for metric in gpu_metrics:
                self.assertIn(metric, metrics)
                if metric.endswith('_usage'):
                    self.assertGreaterEqual(metrics[metric], 0)
                    self.assertLessEqual(metrics[metric], 100)
        
    def test_error_handling(self):
        """测试错误处理"""
        # 测试无效的日志目录
        try:
            invalid_path = Path('Z:/nonexistent/path/test.log')  # 使用不存在的驱动器路径
            EnergyMonitor(log_dir=invalid_path)
            self.fail("应该抛出异常")
        except (OSError, PermissionError):
            pass  # 期望的行为
        
        # 测试无效的采样间隔
        with self.assertRaises(ValueError):
            EnergyMonitor(log_dir=self.test_dir, sampling_interval=-1)
        
        # 测试重复启动监控
        self.monitor.start_monitoring()
        self.monitor.start_monitoring()  # 应该只有警告，不应抛出异常
        
        # 测试在未启动时停止监控
        monitor2 = EnergyMonitor(log_dir=self.test_dir)
        self.assertIsNone(monitor2.stop_monitoring())

    def test_monitoring_session(self):
        """测试监控会话"""
        # 启动监控
        self.monitor.start_monitoring(tag='test_session')
        
        # 模拟工作负载
        for _ in range(3):
            # CPU密集型操作
            a = np.random.rand(1000, 1000)
            b = np.random.rand(1000, 1000)
            c = np.dot(a, b)
            
            # GPU操作（如果可用）
            if self.monitor.has_gpu:
                x = torch.randn(1000, 1000, device='cuda')
                y = torch.randn(1000, 1000, device='cuda')
                z = torch.matmul(x, y)
            
            # 记录性能指标
            self.monitor.record_inference(0.05)
            self.monitor.record_batch(0.1)
            
            # 更新其他指标
            metrics = self.monitor._collect_metrics()
            for key, value in metrics.items():
                if key in self.monitor.metrics:
                    self.monitor.metrics[key].append(value)
            
            # 等待一段时间以收集更多指标
            time.sleep(0.1)
        
        # 停止监控并获取报告
        report = self.monitor.stop_monitoring()
        
        # 验证报告内容
        self.assertIn('session_tag', report)
        self.assertEqual(report['session_tag'], 'test_session')
        self.assertIn('duration', report)
        self.assertGreater(report['duration'], 0)
        
        # 检查指标
        self.assertIn('average_metrics', report)
        avg_metrics = report['average_metrics']
        self.assertGreater(len(avg_metrics), 0)
        
        # 检查评分
        self.assertIn('efficiency_score', report)
        self.assertGreaterEqual(report['efficiency_score'], 0)
        self.assertLessEqual(report['efficiency_score'], 100)
        
        # 检查优化建议
        self.assertIn('optimization_suggestions', report)
        suggestions = report['optimization_suggestions']
        if suggestions:
            for suggestion in suggestions:
                self.assertIn('category', suggestion)
                self.assertIn('issue', suggestion)
                self.assertIn('suggestion', suggestion)
        
        # 验证输出文件
        # 检查JSON报告
        json_files = list(self.test_dir.glob('energy_report_*.json'))
        self.assertGreater(len(json_files), 0, "未生成JSON报告文件")
        
        # 检查CSV文件
        csv_files = list(self.test_dir.glob('detailed_metrics_*.csv'))
        self.assertGreater(len(csv_files), 0, "未生成CSV指标文件")
        
        # 检查可视化文件
        vis_dirs = list(self.test_dir.glob('visualizations_*'))
        self.assertGreater(len(vis_dirs), 0, "未生成可视化目录")
        
        # 检查至少一个可视化目录中的文件
        if vis_dirs:
            vis_dir = vis_dirs[0]
            png_files = list(vis_dir.glob('*.png'))
            self.assertGreater(len(png_files), 0, "未生成可视化图表")
            
            # 检查HTML报告
            html_files = list(vis_dir.glob('*.html'))
            self.assertGreater(len(html_files), 0, "未生成HTML报告")
            
            # 验证文件内容
            if json_files:
                with open(json_files[0], 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
                    self.assertIn('detailed_metrics', json_data)
            
            if csv_files:
                df = pd.read_csv(csv_files[0])
                self.assertGreater(len(df.columns), 0)

if __name__ == '__main__':
    unittest.main() 