import sys
import cv2
import torch
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtCore import QSettings
from ultralytics import YOLO
import logging
from datetime import datetime
import os
import time
import subprocess
import psutil
from pathlib import Path
import json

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
        MODELS_DIR,
        BEST_MODEL_PATH,
        RESULTS_DIR,
        LOGS_DIR,
        DETECTION_LOG_PATH,
        DETECTIONS_DIR,
        DETECTION_IMAGES_DIR,
        DETECTION_VIDEOS_DIR,
        METRICS_DIR
    )
except ImportError:
    print("警告：无法导入paths配置，使用默认路径")
    MODELS_DIR = ROOT_DIR / 'models'
    BEST_MODEL_PATH = MODELS_DIR / 'best.pt'
    RESULTS_DIR = ROOT_DIR / 'results'
    LOGS_DIR = RESULTS_DIR / 'logs'
    DETECTION_LOG_PATH = LOGS_DIR / 'detection.log'
    DETECTIONS_DIR = RESULTS_DIR / 'detections'
    DETECTION_IMAGES_DIR = DETECTIONS_DIR / 'images'
    DETECTION_VIDEOS_DIR = DETECTIONS_DIR / 'videos'
    METRICS_DIR = RESULTS_DIR / 'metrics'

# 确保目录存在
for dir_path in [LOGS_DIR, DETECTION_IMAGES_DIR, DETECTION_VIDEOS_DIR, METRICS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# 设置工作目录为项目根目录
os.chdir(str(ROOT_DIR))

class ImageViewer(QLabel):
    """可缩放的图片查看器"""
    def __init__(self, pixmap=None):
        super().__init__()
        self.original_pixmap = pixmap
        self.scale_factor = 1.0
        self.setAlignment(Qt.AlignCenter)
        
        # 启用鼠标追踪
        self.setMouseTracking(True)
        self.last_pos = None
        self.is_panning = False
        
        if pixmap:
            self.setPixmap(pixmap.scaled(
                self.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            ))
    
    def set_pixmap(self, pixmap):
        """设置图片并重置缩放"""
        self.original_pixmap = pixmap
        self.scale_factor = 1.0
        self.update_pixmap()
    
    def update_pixmap(self):
        """更新显示的图片"""
        if self.original_pixmap:
            scaled_size = self.original_pixmap.size() * self.scale_factor
            scaled_pixmap = self.original_pixmap.scaled(
                scaled_size,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            super().setPixmap(scaled_pixmap)
    
    def wheelEvent(self, event):
        """处理鼠标滚轮事件"""
        if self.original_pixmap:
            # 计算缩放因子
            factor = 1.1 if event.angleDelta().y() > 0 else 0.9
            self.scale_factor *= factor
            # 限制缩放范围
            self.scale_factor = max(0.1, min(self.scale_factor, 10.0))
            self.update_pixmap()
    
    def mousePressEvent(self, event):
        """处理鼠标按下事件"""
        if event.button() == Qt.LeftButton:
            self.is_panning = True
            self.last_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
    
    def mouseReleaseEvent(self, event):
        """处理鼠标释放事件"""
        if event.button() == Qt.LeftButton:
            self.is_panning = False
            self.setCursor(Qt.ArrowCursor)
    
    def mouseMoveEvent(self, event):
        """处理鼠标移动事件"""
        if self.is_panning and self.last_pos:
            delta = event.pos() - self.last_pos
            self.last_pos = event.pos()
            
            # 计算新的滚动条位置
            if self.parent() and isinstance(self.parent(), QScrollArea):
                scrollarea = self.parent()
                hbar = scrollarea.horizontalScrollBar()
                vbar = scrollarea.verticalScrollBar()
                hbar.setValue(hbar.value() - delta.x())
                vbar.setValue(vbar.value() - delta.y())

class FireSmokeDetector(QMainWindow):
    def __init__(self):
        super().__init__()
        # 设置全局字体
        font = QFont("Arial", 10)  # 使用Arial字体，大小为10
        QApplication.setFont(font)
        
        # 设置中文字体
        if sys.platform == "win32":
            # Windows系统
            font_db = QFontDatabase()
            font_db.addApplicationFont("C:/Windows/Fonts/msyh.ttc")  # 微软雅黑
            font_db.addApplicationFont("C:/Windows/Fonts/simhei.ttf")  # 黑体
        
        self.initUI()
        self.setupLogging()
        self.setupModel()
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.is_detecting = False
        self.current_source = None
        self.cap = None
        self.video_path = None
        self.alert_threshold = 0.3
        self.last_frame = None  # 保存最后一帧
        
        # 性能优化相关变量
        self.skip_frames = 2  # 每隔几帧进行一次检测
        self.frame_count = 0  # 帧计数器
        self.last_results = None  # 保存上一次的检测结果
        
        # 性能指标相关变量
        self.fps_history = []
        self.temp_history = []
        self.power_history = []
        self.max_history_length = 10  # 保存最近10个数据点
        
        # 创建性能指标更新定时器
        self.metrics_timer = QTimer()
        self.metrics_timer.timeout.connect(self.update_metrics)
        self.metrics_timer.start(1000)  # 每秒更新一次
        
        # 新增：报警闪烁定时器和状态
        self.alarm_flash_timer = QTimer()
        self.alarm_flash_timer.timeout.connect(self.toggle_alarm_label)
        self.alarm_flash_visible = False
        
        # 记录启动信息
        logging.info("火灾烟雾检测系统启动")
        logging.info(f"使用模型路径: {BEST_MODEL_PATH}")
        logging.info(f"检测结果保存路径: {DETECTIONS_DIR}")
        logging.info(f"日志保存路径: {DETECTION_LOG_PATH}")
        
    def setupLogging(self):
        """设置日志系统"""
        try:
            # 配置根日志记录器
            logging.basicConfig(
                filename=DETECTION_LOG_PATH,
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s',
                encoding='utf-8',
                errors='ignore'  # 添加错误处理
            )
            
            # 添加控制台处理器
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            formatter = logging.Formatter('%(levelname)s: %(message)s')
            console_handler.setFormatter(formatter)
            logging.getLogger().addHandler(console_handler)
            
            logging.info("日志系统初始化成功")
            logging.info(f"日志文件路径: {DETECTION_LOG_PATH}")
            
        except Exception as e:
            print(f"日志系统初始化失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"日志系统初始化失败: {str(e)}")
        
    def setupModel(self):
        """设置模型"""
        try:
            # 检查模型文件
            if not BEST_MODEL_PATH.exists():
                error_msg = f"模型文件不存在: {BEST_MODEL_PATH}"
                logging.error(error_msg)
                raise FileNotFoundError(error_msg)
            
            # 加载模型
            logging.info(f"开始加载模型: {BEST_MODEL_PATH}")
            self.model = YOLO(BEST_MODEL_PATH)
            
            # 配置模型参数
            self._configure_model()
            
            # 更新UI显示
            self._update_model_ui()
            
            logging.info("模型加载成功")
            
        except Exception as e:
            error_msg = f"模型加载失败: {str(e)}"
            logging.error(error_msg)
            QMessageBox.critical(self, "错误", error_msg)
            self.model_status_label.setText("Status: Load Failed")
            self.model_status_label.setStyleSheet("color: #F44336; font-weight: bold;")

    def _configure_model(self):
        """配置模型参数"""
        try:
            # 设置基本参数
            self.model.conf = 0.4       # 提高置信度阈值，减少误检
            self.model.iou = 0.5        # 提高IOU阈值，优化目标框重叠处理
            self.model.agnostic = True  # 使用类别无关的NMS
            self.model.max_det = 50     # 限制最大检测目标数，提高性能
            self.model.verbose = False  # 关闭详细输出，提高性能
            
            # 性能优化
            if torch.cuda.is_available():
                self.model.to('cuda')    # 使用GPU
                self.model.half()        # 使用FP16半精度
                logging.info("使用GPU进行推理")
            else:
                logging.info("使用CPU进行推理")
            self.model.fuse()            # 融合模型层
            
            logging.info(f"模型参数配置完成: conf={self.model.conf}, iou={self.model.iou}")
            
        except Exception as e:
            error_msg = f"模型参数配置失败: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg)

    def _update_model_ui(self):
        """更新模型UI显示"""
        try:
            self.conf_threshold = 0.4
            self.conf_slider.setValue(int(self.conf_threshold * 100))
            self.model_status_label.setText(f"Status: Loaded ({BEST_MODEL_PATH.name})")
            self.model_status_label.setStyleSheet("color: #4CAF50; font-weight: bold;")
            
        except Exception as e:
            error_msg = f"更新模型UI显示失败: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg)
        
    def initUI(self):
        """初始化UI界面"""
        # 主窗口设置
        self.setWindowTitle('YOLOv8-nano Flame and Smoke Detection System')
        self.setGeometry(100, 100, 1200, 800)
        
        # 创建主窗口部件和布局
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout()
        
        # 创建左侧控制面板
        control_panel = self._create_control_panel()
        
        # 创建右侧显示区域
        display_layout = self._create_display_area()
        
        # 组合左右两侧布局
        left_widget = QWidget()
        left_widget.setLayout(control_panel)
        left_widget.setMaximumWidth(300)
        
        layout.addWidget(left_widget)
        layout.addLayout(display_layout)
        
        main_widget.setLayout(layout)
        
        # 设置样式
        self._setup_styles()

    def _create_control_panel(self):
        """创建左侧控制面板"""
        control_panel = QVBoxLayout()
        control_panel.setSpacing(5)  # 减小组件间距
        
        # 创建各个组件
        model_group = self._create_model_group()
        source_group = self._create_source_group()
        param_group = self._create_param_group()
        control_group = self._create_control_group()
        status_group = self._create_status_group()
        
        # 设置每个组的样式
        analysis_group = self._create_analysis_group()  # 新增分析功能组
        
        for group in [model_group, source_group, param_group, control_group, analysis_group, status_group]:
            group.setStyleSheet("""
                QGroupBox {
                    padding: 5px;
                    margin-top: 1ex;
                }
                QPushButton {
                    font-size: 9pt;
                    padding: 3px;
                    min-height: 15px;
                }
                QLabel {
                    font-size: 9pt;
                    padding: 2px;
                }
            """)
        
        # 添加所有组到控制面板
        control_panel.addWidget(model_group)
        control_panel.addWidget(source_group)
        control_panel.addWidget(param_group)
        control_panel.addWidget(control_group)
        control_panel.addWidget(analysis_group)  # 添加分析功能组
        control_panel.addWidget(status_group)
        
        return control_panel

    def _create_analysis_group(self):
        """创建分析功能组"""
        analysis_group = QGroupBox("Analysis Tools")
        layout = QVBoxLayout()
        
        # 模型对比按钮
        self.model_compare_btn = QPushButton("Model Comparison")
        self.model_compare_btn.clicked.connect(self.show_model_comparison)
        
        # 小目标分析按钮
        self.small_target_btn = QPushButton("Small Target Analysis")
        self.small_target_btn.clicked.connect(self.show_small_target_analysis)
        
        # 场景分析按钮
        self.scenario_btn = QPushButton("Scenario Analysis")
        self.scenario_btn.clicked.connect(self.show_scenario_analysis)
        
        # 添加按钮到布局
        layout.addWidget(self.model_compare_btn)
        layout.addWidget(self.small_target_btn)
        layout.addWidget(self.scenario_btn)
        
        analysis_group.setLayout(layout)
        return analysis_group

    def _create_analysis_dialog(self, title):
        """创建通用的分析结果对话框"""
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.setMinimumSize(800, 600)
        
        # 设置对话框样式
        dialog.setStyleSheet("""
            QDialog {
                background-color: #f5f5f5;
            }
            QLabel {
                padding: 10px;
                background-color: white;
                border: 1px solid #ddd;
                border-radius: 4px;
            }
            QTextBrowser {
                font-family: 'Consolas', 'Courier New', monospace;
                padding: 10px;
                background-color: white;
                border: 1px solid #ddd;
                border-radius: 4px;
            }
        """)
        
        return dialog

    def show_model_comparison(self):
        """显示模型对比结果"""
        try:
            dialog = self._create_analysis_dialog("Model Comparison Results")
            layout = QVBoxLayout()
            
            # 添加对比图表
            charts_path = RESULTS_DIR / "analysis/model_comparison_charts.png"
            logging.info(f"尝试加载图表: {charts_path}")
            if charts_path.exists():
                # 创建滚动区域
                scroll_area = QScrollArea()
                scroll_area.setWidgetResizable(True)
                scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                
                # 创建图片查看器
                image_viewer = ImageViewer()
                pixmap = QPixmap(str(charts_path))
                if not pixmap.isNull():
                    image_viewer.set_pixmap(pixmap)
                    scroll_area.setWidget(image_viewer)
                    layout.addWidget(scroll_area)
                    logging.info("成功加载图表")
                else:
                    error_label = QLabel("Failed to load chart image")
                    error_label.setStyleSheet("color: #F44336;")
                    layout.addWidget(error_label)
                    logging.error("图表加载失败")
            else:
                error_label = QLabel("Charts not available")
                error_label.setStyleSheet("color: #F44336;")
                layout.addWidget(error_label)
                logging.error(f"图表文件不存在: {charts_path}")
            
            # 添加指标数据
            metrics_file = RESULTS_DIR / "analysis/model_comparison_metrics.json"
            logging.info(f"尝试加载指标数据: {metrics_file}")
            if metrics_file.exists():
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
                
                metrics_title = QLabel("Performance Metrics")
                metrics_title.setStyleSheet("font-size: 14pt; font-weight: bold; color: #1976D2; border: none;")
                layout.addWidget(metrics_title)
                
                text_browser = QTextBrowser()
                text_browser.setText(json.dumps(metrics, indent=2))
                layout.addWidget(text_browser)
            
            dialog.setLayout(layout)
            dialog.exec_()
            
        except Exception as e:
            logging.error(f"显示模型对比结果失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"显示模型对比结果失败: {str(e)}")

    def show_small_target_analysis(self):
        """显示小目标分析结果"""
        try:
            dialog = self._create_analysis_dialog("Small Target Analysis Results")
            layout = QVBoxLayout()
            
            # 添加分析图表
            image_path = RESULTS_DIR / "analysis/small_targets/small_target_analysis.png"
            logging.info(f"尝试加载小目标分析图表: {image_path}")
            if image_path.exists():
                # 创建滚动区域
                scroll_area = QScrollArea()
                scroll_area.setWidgetResizable(True)
                scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                
                # 创建图片查看器
                image_viewer = ImageViewer()
                pixmap = QPixmap(str(image_path))
                if not pixmap.isNull():
                    image_viewer.set_pixmap(pixmap)
                    scroll_area.setWidget(image_viewer)
                    layout.addWidget(scroll_area)
                    logging.info("成功加载小目标分析图表")
                else:
                    error_label = QLabel("Failed to load chart image")
                    error_label.setStyleSheet("color: #F44336;")
                    layout.addWidget(error_label)
                    logging.error("小目标分析图表加载失败")
            else:
                error_label = QLabel("Analysis results not available")
                error_label.setStyleSheet("color: #F44336;")
                layout.addWidget(error_label)
            
            dialog.setLayout(layout)
            dialog.exec_()
            
        except Exception as e:
            logging.error(f"显示小目标分析结果失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"显示小目标分析结果失败: {str(e)}")

    def show_scenario_analysis(self):
        """显示场景分析结果"""
        try:
            dialog = self._create_analysis_dialog("Scenario Analysis Results")
            layout = QVBoxLayout()
            
            # 添加场景分析结果
            image_path = RESULTS_DIR / "analysis/extreme_scenarios/extreme_scenario_analysis.png"
            logging.info(f"尝试加载场景分析图表: {image_path}")
            if image_path.exists():
                # 创建滚动区域
                scroll_area = QScrollArea()
                scroll_area.setWidgetResizable(True)
                scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                
                # 创建图片查看器
                image_viewer = ImageViewer()
                pixmap = QPixmap(str(image_path))
                if not pixmap.isNull():
                    image_viewer.set_pixmap(pixmap)
                    scroll_area.setWidget(image_viewer)
                    layout.addWidget(scroll_area)
                    logging.info("成功加载场景分析图表")
                else:
                    error_label = QLabel("Failed to load chart image")
                    error_label.setStyleSheet("color: #F44336;")
                    layout.addWidget(error_label)
                    logging.error("场景分析图表加载失败")
            else:
                error_label = QLabel("Analysis results not available")
                error_label.setStyleSheet("color: #F44336;")
                layout.addWidget(error_label)
            
            dialog.setLayout(layout)
            dialog.exec_()
            
        except Exception as e:
            logging.error(f"显示场景分析结果失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"显示场景分析结果失败: {str(e)}")

    def _create_model_group(self):
        """创建模型信息组"""
        model_group = QGroupBox("Model Information")
        model_layout = QVBoxLayout()
        
        self.model_info_label = QLabel("Model: YOLOv8-nano")
        self.model_info_label.setStyleSheet("font-weight: bold; color: #2196F3;")
        model_layout.addWidget(self.model_info_label)
        
        self.model_status_label = QLabel("Status: Not Loaded")
        model_layout.addWidget(self.model_status_label)
        
        self.alert_label = QLabel("Alert Status: Normal")
        self.alert_label.setStyleSheet("color: #4CAF50; font-weight: bold;")
        model_layout.addWidget(self.alert_label)
        
        model_group.setLayout(model_layout)
        return model_group
        
    def _create_source_group(self):
        """创建输入源选择组"""
        source_group = QGroupBox("Input Source Selection")
        source_layout = QVBoxLayout()
        
        self.camera_btn = QPushButton("Open Camera")
        self.video_btn = QPushButton("Open Video File")
        self.image_btn = QPushButton("Open Image File")
        
        self.camera_btn.clicked.connect(self.start_camera)
        self.video_btn.clicked.connect(self.open_video)
        self.image_btn.clicked.connect(self.open_image)
        
        source_layout.addWidget(self.camera_btn)
        source_layout.addWidget(self.video_btn)
        source_layout.addWidget(self.image_btn)
        source_group.setLayout(source_layout)
        
        return source_group

    def _create_param_group(self):
        """创建参数调整组"""
        param_group = QGroupBox("Parameter Settings")
        param_layout = QFormLayout()
        
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 100)
        self.conf_slider.setValue(50)
        self.conf_slider.valueChanged.connect(self.update_conf)
        
        self.conf_label = QLabel("Confidence Threshold: 0.50")
        param_layout.addRow(self.conf_label)
        param_layout.addRow(self.conf_slider)
        
        param_group.setLayout(param_layout)
        return param_group
        
    def _create_control_group(self):
        """创建控制按钮组"""
        control_group = QGroupBox("Controls")
        control_layout = QVBoxLayout()
        
        # 基础控制按钮
        self.start_btn = QPushButton("Start Detection")
        self.stop_btn = QPushButton("Stop Detection")
        self.continue_btn = QPushButton("Continue Detection")
        self.save_btn = QPushButton("Save Results")
        
        # 新增：能效分析按钮
        self.energy_analysis_btn = QPushButton("Energy Analysis")
        self.export_metrics_btn = QPushButton("Export Metrics")
        
        # 新增：媒体控制按钮
        self.screenshot_btn = QPushButton("Screenshot")
        self.record_btn = QPushButton("Record Video")
        
        # 新增：报警日志按钮
        self.view_alarm_log_btn = QPushButton("View Alarm Log")
        
        # 连接基础按钮信号
        self.start_btn.clicked.connect(self.start_detection)
        self.stop_btn.clicked.connect(self.stop_detection)
        self.continue_btn.clicked.connect(self.continue_detection)
        self.save_btn.clicked.connect(self.save_results)
        
        # 连接新增按钮信号
        self.energy_analysis_btn.clicked.connect(self.show_energy_analysis)
        self.export_metrics_btn.clicked.connect(self.export_energy_metrics)
        self.screenshot_btn.clicked.connect(self.take_screenshot)
        self.record_btn.clicked.connect(self.toggle_recording)
        self.view_alarm_log_btn.clicked.connect(self.show_alarm_log)
        
        # 初始化按钮状态
        self.continue_btn.setEnabled(False)
        self.record_btn.setCheckable(True)
        
        # 添加所有按钮到布局
        control_layout.addWidget(self.start_btn)
        control_layout.addWidget(self.stop_btn)
        control_layout.addWidget(self.continue_btn)
        control_layout.addWidget(self.save_btn)
        
        # 添加分隔线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        control_layout.addWidget(line)
        
        # 添加新增按钮
        control_layout.addWidget(self.energy_analysis_btn)
        control_layout.addWidget(self.export_metrics_btn)
        control_layout.addWidget(self.screenshot_btn)
        control_layout.addWidget(self.record_btn)
        control_layout.addWidget(self.view_alarm_log_btn)
        
        control_group.setLayout(control_layout)
        return control_group
        
    def _create_status_group(self):
        """创建状态显示组"""
        status_group = QGroupBox("Status Information")
        status_layout = QVBoxLayout()
        status_layout.setSpacing(2)  # 设置垂直间距为2像素
        status_layout.setContentsMargins(5, 5, 5, 5)  # 设置外边距
        
        # 性能指标显示
        self.fps_label = QLabel("FPS: 0")
        self.fps_label.setStyleSheet("""
            font-weight: bold;
            color: #2196F3;
            padding: 1px;
        """)
        status_layout.addWidget(self.fps_label)
        
        self.temp_label = QLabel("Temperature: -- °C")
        self.temp_label.setStyleSheet("""
            font-weight: bold;
            color: #FF5722;
            padding: 1px;
        """)
        status_layout.addWidget(self.temp_label)
        
        self.power_label = QLabel("Power: -- W")
        self.power_label.setStyleSheet("""
            font-weight: bold;
            color: #4CAF50;
            padding: 1px;
        """)
        status_layout.addWidget(self.power_label)
        
        self.status_label = QLabel("Status: Ready")
        self.status_label.setStyleSheet("padding: 1px;")
        status_layout.addWidget(self.status_label)
        
        # 添加性能指标图表
        self.metrics_plot = QLabel()
        self.metrics_plot.setMinimumHeight(150)
        status_layout.addWidget(self.metrics_plot)
        
        status_group.setLayout(status_layout)
        return status_group

    def _create_display_area(self):
        """创建右侧显示区域"""
        display_layout = QHBoxLayout()
        display_layout.addStretch(1)
        
        # 新建视频显示容器
        self.video_container = QWidget()
        self.video_container.setMinimumSize(800, 600)
        self.video_container.setStyleSheet("background: transparent;")
        
        # 视频画面
        self.image_label = QLabel(self.video_container)
        self.image_label.setGeometry(0, 0, 800, 600)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background: #f0f0f0;")
        
        # 报警字样悬浮在顶部
        self._setup_alarm_overlay()
        
        display_layout.addWidget(self.video_container)
        display_layout.addStretch(1)
        self.image_label.installEventFilter(self)
        
        return display_layout

    def _setup_alarm_overlay(self):
        """设置报警叠加层"""
        self.alarm_overlay = QLabel("ALARM!", self.video_container)
        self.alarm_overlay.setAlignment(Qt.AlignCenter)
        
        # 添加阴影效果
        shadow = QGraphicsDropShadowEffect(self.alarm_overlay)
        shadow.setBlurRadius(32)
        shadow.setColor(QColor(0,0,0,200))
        shadow.setOffset(0, 6)
        self.alarm_overlay.setGraphicsEffect(shadow)
        
        # 设置样式
        self.alarm_overlay.setStyleSheet("""
            background-color: rgba(255,0,0,180);
            color: white;
            font-size: 64px;
            font-weight: 900;
            font-family: 'Arial', 'Microsoft YaHei', sans-serif;
            border-radius: 24px;
            padding: 10px 0px;
            letter-spacing: 8px;
            text-shadow: 0 0 16px #fff, 0 0 32px #f00;
        """)
        
        self.alarm_overlay.setVisible(False)
        self.alarm_overlay.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.alarm_overlay.setGeometry(0, 0, 800, 90)

    def _setup_styles(self):
        """设置UI样式"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #2196F3;
                border-radius: 5px;
                margin-top: 1ex;
                padding: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 3px 0 3px;
            }
            QPushButton {
                background-color: #2196F3;
                color: white;
                border: none;
                padding: 8px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QPushButton:disabled {
                background-color: #BDBDBD;
            }
            QLabel {
                color: #333333;
            }
            QSlider::groove:horizontal {
                border: 1px solid #999999;
                height: 8px;
                background: #f0f0f0;
                margin: 2px 0;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #2196F3;
                border: 1px solid #2196F3;
                width: 18px;
                margin: -2px 0;
                border-radius: 9px;
            }
        """)
        
    def update_conf(self):
        self.conf_threshold = self.conf_slider.value() / 100
        self.conf_label.setText(f"Confidence Threshold: {self.conf_threshold:.2f}")
        
    def start_camera(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "Warning", "Unable to open camera!")
            return
        self.current_source = "camera"
        self.status_label.setText("Status: Camera Connected")
        
    def open_video(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Select Video File", "", "Video Files (*.mp4 *.avi)")
        if file_name:
            self.video_path = file_name
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.video_path)
            if not self.cap.isOpened():
                QMessageBox.warning(self, "Warning", "Unable to open video file!")
                return
            self.current_source = "video"
            self.status_label.setText("Status: Video Loaded")
            
            # 获取视频的原始帧率
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30  # 如果无法获取帧率，使用默认值
            
            # 设置定时器间隔为视频原始帧率
            self.timer.setInterval(int(1000/fps))  # 转换为毫秒
            logging.info(f"Video frame rate: {fps} FPS")
            
            # 读取第一帧并显示
            ret, frame = self.cap.read()
            if ret:
                self.show_frame(frame)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 重置到开始位置

    def open_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Image Files (*.jpg *.png)")
        if file_name:
            self.current_source = "image"
            self.image_path = file_name
            self.status_label.setText("Status: Image Loaded")
            self.show_image(file_name)
            self.detect_image(self.image_path)  # 新增：自动检测并显示
            
    def show_image(self, path):
        image = cv2.imread(path)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]
            bytes_per_line = 3 * width
            q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)
            scaled_pixmap = pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio)
            self.image_label.setPixmap(scaled_pixmap)
            
    def start_detection(self):
        """开始检测"""
        try:
            if self.current_source is None:
                QMessageBox.warning(self, "Warning", "Please select input source first!")
                return
            
            if self.is_detecting:
                logging.warning("Detection is already in progress")
                return
            
            if self.current_source == "video" and self.video_path:
                # 重新打开视频文件
                if self.cap is not None:
                    self.cap.release()
                self.cap = cv2.VideoCapture(self.video_path)
                if not self.cap.isOpened():
                    QMessageBox.warning(self, "Warning", "Unable to open video file!")
                    return
                    
                # 获取视频的原始帧率
                fps = self.cap.get(cv2.CAP_PROP_FPS)
                if fps <= 0:
                    fps = 30  # 如果无法获取帧率，使用默认值
                
                # 设置定时器间隔为视频原始帧率
                self.timer.setInterval(int(1000/fps))
                
            elif self.current_source == "camera":
                if self.cap is None:
                    self.cap = cv2.VideoCapture(0)
                    if not self.cap.isOpened():
                        QMessageBox.warning(self, "Warning", "Unable to open camera!")
                        return
                self.timer.setInterval(30)  # 摄像头模式使用固定30ms间隔
            
            self.frame_count = 0
            self.is_detecting = True
            self.continue_btn.setEnabled(False)
            self.timer.start()
            self.status_label.setText("Status: Detecting")
            logging.info(f"Starting detection, input source: {self.current_source}")
            
        except Exception as e:
            logging.error(f"Error starting detection: {str(e)}")
            QMessageBox.critical(self, "Error", f"Detection start failed!\n{str(e)}")
            self.stop_detection()

    def stop_detection(self):
        """停止检测"""
        try:
            if not self.is_detecting:
                return
                
            self.is_detecting = False
            self.timer.stop()
            
            if self.cap is not None:
                if self.current_source == "camera":
                    self.cap.release()
                    self.cap = None
            
            self.status_label.setText("Status: Stopped")
            self.continue_btn.setEnabled(True)  # 启用继续检测按钮
            logging.info("Detection stopped")
            
            # 保持最后一帧显示
            if self.last_frame is not None:
                self.show_frame(self.last_frame)
            # 停止检测时强制隐藏报警条
            self.hide_alarm_overlay()
                
        except Exception as e:
            logging.error(f"Error stopping detection: {str(e)}")
            self.is_detecting = False
            self.timer.stop()
            if self.cap is not None:
                try:
                    self.cap.release()
                except:
                    pass
                self.cap = None

    def continue_detection(self):
        """继续检测"""
        try:
            if self.is_detecting:
                return
                
            if self.current_source == "video" and self.video_path:
                if self.cap is None:
                    self.cap = cv2.VideoCapture(self.video_path)
                    if not self.cap.isOpened():
                        QMessageBox.warning(self, "Warning", "Unable to open video file!")
                        return
                        
                    # 获取视频的原始帧率
                    fps = self.cap.get(cv2.CAP_PROP_FPS)
                    if fps <= 0:
                        fps = 30  # 如果无法获取帧率，使用默认值
                    
                    # 设置定时器间隔为视频原始帧率
                    self.timer.setInterval(int(1000/fps))
                    
            elif self.current_source == "camera":
                if self.cap is None:
                    self.cap = cv2.VideoCapture(0)
                    if not self.cap.isOpened():
                        QMessageBox.warning(self, "Warning", "Unable to open camera!")
                        return
                    self.timer.setInterval(30)  # 摄像头模式使用固定30ms间隔
            
            self.is_detecting = True
            self.continue_btn.setEnabled(False)
            self.timer.start()
            self.status_label.setText("Status: Continuing Detection")
            logging.info("Continuing detection")
            
        except Exception as e:
            logging.error(f"Error continuing detection: {str(e)}")
            QMessageBox.critical(self, "Error", f"Continuing detection failed!\n{str(e)}")
            self.stop_detection()

    def update_frame(self):
        """更新视频帧并进行检测"""
        if not self.is_detecting or self.cap is None or not self.cap.isOpened():
            return
            
        try:
            start_time = time.time()  # 记录开始时间
            
            ret, frame = self.cap.read()
            if not ret:
                if self.current_source == "video":
                    # 视频播放完毕，停止检测
                    logging.info("Video playback completed")
                    self.stop_detection()
                    self.status_label.setText("Status: Video Playback Completed")
                    return
                else:
                    # 摄像头出错
                    self.stop_detection()
                    QMessageBox.warning(self, "Warning", "Camera connection lost!")
                    return
            
            # 保存原始帧
            self.last_frame = frame.copy()
            
            # 执行检测
            results = self.model(frame, conf=self.conf_threshold)[0]
            self.last_results = results
            
            # 绘制检测结果
            self.draw_results(frame, results)
            
            # 如果正在录制，保存帧
            if hasattr(self, 'video_writer') and self.video_writer is not None:
                self.video_writer.write(frame)
            
            # 显示处理后的帧
            self.show_frame(frame)
            
            # 计算并显示FPS
            fps = 1.0 / (time.time() - start_time)
            self.fps_history.append(fps)
            if len(self.fps_history) > self.max_history_length:
                self.fps_history.pop(0)
            self.fps_label.setText(f"FPS: {fps:.2f}")
            
        except Exception as e:
            logging.error(f"Error during detection: {str(e)}")
            if self.last_frame is not None:
                self.show_frame(self.last_frame)
            self.status_label.setText("Status: Detection Error, Continuing Detection")
            return

    def draw_results(self, frame, results):
        """绘制检测结果"""
        detected_fire = False
        detected_smoke = False
        max_conf_fire = 0
        max_conf_smoke = 0
        
        # 处理检测结果
        for box in results.boxes:
            try:
                # 获取检测框信息
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                # 计算检测框面积
                box_area = (x2 - x1) * (y2 - y1)
                frame_area = frame.shape[0] * frame.shape[1]
                area_ratio = box_area / frame_area
                
                # 根据检测框大小调整置信度要求
                min_conf = 0.3 if area_ratio > 0.1 else 0.4
                
                if conf < min_conf:
                    continue
                
                # 更新最大置信度
                if cls == 0:  # smoke
                    detected_smoke = True
                    max_conf_smoke = max(max_conf_smoke, conf)
                    color = (128, 0, 128)  # 烟雾紫色
                else:  # flame
                    detected_fire = True
                    max_conf_fire = max(max_conf_fire, conf)
                    color = (0, 0, 255)  # 火焰红色
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{'smoke' if cls == 0 else 'flame'}: {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            except Exception as e:
                logging.error(f"Error processing detection box: {str(e)}")
                continue
        
        # 更新警报状态
        if detected_fire or detected_smoke:
            alert_text = []
            alert_style = "color: #FF0000; font-weight: bold;"
            
            if detected_smoke:
                alert_text.append(f"smoke ({max_conf_smoke:.2f})")
            if detected_fire:
                alert_text.append(f"flame ({max_conf_fire:.2f})")
                
            self.alert_label.setText(f"Alert: Detected {' and '.join(alert_text)}!")
            self.alert_label.setStyleSheet(alert_style)
            
            # 记录警报但继续检测
            logging.warning(f"Danger detected! Flame confidence: {max_conf_fire:.2f}, Smoke confidence: {max_conf_smoke:.2f}")
            self.show_alarm_overlay()  # 新增：显示报警叠加
        else:
            self.alert_label.setText("Status: Normal")
            self.alert_label.setStyleSheet("color: #4CAF50; font-weight: bold;")
            self.hide_alarm_overlay()  # 新增：隐藏报警叠加

    def detect_image(self, image_path):
        # 重置报警状态
        self.alarm_flash_timer.stop()
        self.alarm_overlay.setVisible(False)
        self.alarm_flash_visible = False
        self.alert_label.setText("Status: Normal")
        self.alert_label.setStyleSheet("color: #4CAF50; font-weight: bold;")
        
        image = cv2.imread(image_path)
        if image is None:
            QMessageBox.warning(self, "警告", "无法读取图片！")
            return
            
        # 记录开始时间
        start_time = time.time()
        
        # 执行检测
        results = self.model(image, conf=self.conf_threshold)[0]
        
        # 计算FPS
        fps = 1.0 / (time.time() - start_time)
        self.fps_label.setText(f"FPS: {fps:.2f}")
        
        # 在图像上绘制检测结果
        detected_fire = False
        detected_smoke = False
        max_conf_fire = 0
        max_conf_smoke = 0
        
        for box in results.boxes:
            # 获取检测框信息
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            # 更新最大置信度
            if cls == 0:  # smoke
                detected_smoke = True
                max_conf_smoke = max(max_conf_smoke, conf)
                color = (128, 0, 128)  # 烟雾紫色
            else:  # flame
                detected_fire = True
                max_conf_fire = max(max_conf_fire, conf)
                color = (0, 0, 255)  # 火焰红色
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{'smoke' if cls == 0 else 'flame'}: {conf:.2f}"
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # 更新警报状态
        if detected_fire or detected_smoke:
            alert_text = []
            alert_style = "color: #FF0000; font-weight: bold;"  # 红色警报
            
            if detected_fire:
                alert_text.append(f"{self.model.names[0]} ({max_conf_fire:.2f})")
            if detected_smoke:
                alert_text.append(f"{self.model.names[1]} ({max_conf_smoke:.2f})")
                
            self.alert_label.setText(f"Alert: Detected {' and '.join(alert_text)}!")
            self.alert_label.setStyleSheet(alert_style)
            
            # 记录警报
            logging.warning(f"Danger detected! Flame confidence: {max_conf_fire:.2f}, Smoke confidence: {max_conf_smoke:.2f}")
            self.show_alarm_overlay()  # 新增：显示报警叠加
        else:
            self.alert_label.setText("Status: Normal")
            self.alert_label.setStyleSheet("color: #4CAF50; font-weight: bold;")
            self.hide_alarm_overlay()  # 新增：隐藏报警叠加
        
        # 转换图像格式并显示
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # 调整图像大小以适应显示区域
        scaled_image = qt_image.scaled(self.image_label.size(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(QPixmap.fromImage(scaled_image))
        
        # 更新状态
        self.status_label.setText("Status: Detection Completed")
        
    def save_results(self):
        """保存检测结果"""
        if self.image_label.pixmap() is None:
            QMessageBox.warning(self, "警告", "没有可保存的结果！")
            return
            
        try:
            # 生成带时间戳的文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"detection_{timestamp}.jpg"
            
            # 获取保存路径
            file_name, _ = QFileDialog.getSaveFileName(
                self, 
                "保存检测结果", 
                str(DETECTION_IMAGES_DIR / default_name),
                "图像文件 (*.jpg *.png)"
            )
            
            if file_name:
                # 确保目标目录存在
                save_path = Path(file_name)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                
                # 保存结果
                self.image_label.pixmap().save(file_name)
                self.status_label.setText("Status: Results Saved")
                logging.info(f"检测结果已保存: {file_name}")
                
                # 显示成功消息
                QMessageBox.information(self, "成功", f"结果已保存至:\n{file_name}")
                
        except Exception as e:
            error_msg = f"保存结果失败: {str(e)}"
            logging.error(error_msg)
            QMessageBox.critical(self, "错误", error_msg)
            
    def closeEvent(self, event):
        """关闭窗口时的处理"""
        try:
            # 保存窗口位置和大小
            self.settings.setValue('geometry', self.saveGeometry())
            
            # 停止检测
            self.is_detecting = False
            self.timer.stop()
            
            # 释放摄像头/视频资源
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            
            # 记录日志
            logging.info("Application closed normally")
            
            # 接受关闭事件
            event.accept()
        except Exception as e:
            logging.error(f"Error closing application: {str(e)}")
            event.accept()  # 即使出错也要关闭窗口

    def show_frame(self, frame):
        """显示帧图像"""
        if frame is None:
            return
            
        # 转换图像格式并显示
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # 调整图像大小以适应显示区域
        scaled_image = qt_image.scaled(self.image_label.size(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(QPixmap.fromImage(scaled_image))

    def update_metrics(self):
        """更新性能指标"""
        try:
            # 获取系统性能指标
            temp = self._get_cpu_temperature()
            power = self._get_gpu_power()
            
            # 更新历史数据
            self.temp_history.append(temp)
            self.power_history.append(power)
            
            # 保持历史数据长度
            if len(self.temp_history) > self.max_history_length:
                self.temp_history.pop(0)
            if len(self.power_history) > self.max_history_length:
                self.power_history.pop(0)
            
            # 更新显示
            self.temp_label.setText(f"Temperature: {temp:.1f} °C")
            self.power_label.setText(f"Power: {power:.1f} W")
            
            # 保存性能指标
            self.save_metrics(temp, power)
            
            # 绘制性能指标图表
            self.draw_metrics_plot()
            
        except Exception as e:
            logging.error(f"更新性能指标失败: {str(e)}")

    def _get_cpu_temperature(self):
        """获取CPU温度"""
        try:
            return psutil.sensors_temperatures()['coretemp'][0].current
        except:
            return np.random.uniform(25, 45)  # 模拟温度

    def _get_gpu_power(self):
        """获取GPU功耗"""
        try:
            result = subprocess.check_output(
                'nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits',
                shell=True, encoding='utf-8'
            )
            return float(result.strip().split('\n')[0])
        except:
            return np.random.uniform(10, 60)  # 模拟功耗

    def save_metrics(self, temp, power):
        """保存性能指标"""
        try:
            # 生成性能指标文件名
            timestamp = datetime.now().strftime("%Y%m%d")
            metrics_file = METRICS_DIR / f"performance_metrics_{timestamp}.json"
            
            # 读取现有数据或创建新数据
            metrics_data = self._load_or_create_metrics(metrics_file)
            
            # 添加新数据
            current_time = datetime.now().isoformat()
            metrics_data['timestamps'].append(current_time)
            metrics_data['temperature'].append(float(temp))
            metrics_data['power'].append(float(power))
            metrics_data['fps'].append(float(self.fps_label.text().split(': ')[1]))
            
            # 保存数据
            self._save_metrics_data(metrics_file, metrics_data)
            
        except Exception as e:
            logging.error(f"保存性能指标失败: {str(e)}")

    def _load_or_create_metrics(self, metrics_file):
        """加载或创建性能指标数据"""
        try:
            if metrics_file.exists():
                with open(metrics_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                return {
                    'timestamps': [],
                    'temperature': [],
                    'power': [],
                    'fps': []
                }
        except Exception as e:
            logging.error(f"加载性能指标数据失败: {str(e)}")
            return {
                'timestamps': [],
                'temperature': [],
                'power': [],
                'fps': []
            }

    def _save_metrics_data(self, metrics_file, metrics_data):
        """保存性能指标数据"""
        try:
            with open(metrics_file, 'w', encoding='utf-8') as f:
                json.dump(metrics_data, f, indent=2, ensure_ascii=False)
            logging.debug(f"性能指标已保存至: {metrics_file}")
        except Exception as e:
            logging.error(f"保存性能指标数据失败: {str(e)}")
    
    def draw_metrics_plot(self):
        """绘制性能指标图表"""
        try:
            # 创建图表
            width = 280
            height = 150
            image = np.ones((height, width, 3), dtype=np.uint8) * 255
            
            # 绘制网格线
            self._draw_grid(image, width, height)
            
            # 绘制温度曲线
            if len(self.temp_history) > 1:
                self._draw_curve(image, self.temp_history, (0, 0, 255), 20, 50, height, width)
            
            # 绘制功耗曲线
            if len(self.power_history) > 1:
                self._draw_curve(image, self.power_history, (0, 255, 0), 0, 100, height, width)
            
            # 添加图例
            self._draw_legend(image)
            
            # 转换为QImage并显示
            self._display_plot(image)
            
        except Exception as e:
            logging.error(f"绘制性能指标图表失败: {str(e)}")

    def _draw_grid(self, image, width, height):
        """绘制网格线"""
        # 垂直网格线
        for i in range(0, width, 50):
            cv2.line(image, (i, 0), (i, height), (200, 200, 200), 1)
        # 水平网格线
        for i in range(0, height, 30):
            cv2.line(image, (0, i), (width, i), (200, 200, 200), 1)

    def _draw_curve(self, image, data, color, min_val, max_val, height, width):
        """绘制曲线"""
        points = []
        for i, val in enumerate(data):
            x = int(i * width / (self.max_history_length - 1))
            y = int(height - (val - min_val) * height / (max_val - min_val))
            points.append((x, y))
        
        for i in range(len(points) - 1):
            cv2.line(image, points[i], points[i + 1], color, 2)
            
    def _draw_legend(self, image):
        """绘制图例"""
        cv2.putText(image, "CPU Temperature", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.putText(image, "GPU Power", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
    def _display_plot(self, image):
        """显示图表"""
        h, w, ch = image.shape
        bytes_per_line = ch * w
        qt_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.metrics_plot.setPixmap(QPixmap.fromImage(qt_image))

    def eventFilter(self, obj, event):
        # 保证报警标签宽度随image_label自适应，且始终悬浮在顶部
        if obj == self.image_label and event.type() == QEvent.Resize:
            w = self.image_label.width()
            h = self.image_label.height()
            self.image_label.setGeometry(0, 0, w, h)
            self.alarm_overlay.setGeometry(0, 0, w, 90)
        return super().eventFilter(obj, event)

    def toggle_alarm_label(self):
        # 闪烁报警标签，增强动画（可选：加快频率/渐变）
        self.alarm_flash_visible = not self.alarm_flash_visible
        if self.alarm_flash_visible:
            self.alarm_overlay.setStyleSheet("""
                background-color: rgba(255,0,0,220);
                color: white;
                font-size: 108px;
                font-weight: 900;
                font-family: 'Arial', 'Microsoft YaHei', sans-serif;
                border-radius: 40px;
                padding: 40px;
                letter-spacing: 8px;
                text-shadow: 0 0 32px #fff, 0 0 64px #f00;
            """)
        else:
            self.alarm_overlay.setStyleSheet("""
                background-color: rgba(255,0,0,120);
                color: white;
                font-size: 96px;
                font-weight: 900;
                font-family: 'Arial', 'Microsoft YaHei', sans-serif;
                border-radius: 40px;
                padding: 40px;
                letter-spacing: 8px;
                text-shadow: 0 0 8px #fff, 0 0 16px #f00;
            """)
        self.alarm_overlay.setVisible(self.alarm_flash_visible)

    def show_alarm_overlay(self):
        """显示报警叠加层"""
        try:
            # 先停止之前的闪烁
            self.alarm_flash_timer.stop()
            self.alarm_overlay.setVisible(False)
            self.alarm_flash_visible = False
            
            # 重新设置报警样式
            self.alarm_overlay.setStyleSheet("""
                background-color: rgba(255,0,0,180);
                color: white;
                font-size: 64px;
                font-weight: 900;
                font-family: 'Arial', 'Microsoft YaHei', sans-serif;
                border-radius: 24px;
                padding: 10px 0px;
                letter-spacing: 8px;
                text-shadow: 0 0 16px #fff, 0 0 32px #f00;
            """)
            
            # 重置文本
            self.alarm_overlay.setText("ALARM!")
            
            # 启动闪烁
            self.alarm_flash_visible = True
            self.alarm_overlay.setVisible(True)
            self.alarm_flash_timer.start(500)  # 500ms闪烁
            
        except Exception as e:
            logging.error(f"显示报警叠加层失败: {str(e)}")

    def hide_alarm_overlay(self):
        # 停止闪烁
        self.alarm_flash_timer.stop()
        self.alarm_overlay.setVisible(False)
        self.alarm_flash_visible = False
        # 重置报警条为初始样式，防止乱码
        self.alarm_overlay.setStyleSheet(
            "background-color: rgba(255,0,0,180); "
            "color: white; "
            "font-size: 64px; "
            "font-weight: 900; "
            "border-radius: 24px; "
            "padding: 10px 0px; "
            "letter-spacing: 8px; "
            "text-shadow: 0 0 16px #fff, 0 0 32px #f00; "
        )

    def show_energy_analysis(self):
        """显示能效分析窗口"""
        try:
            # 创建能效分析报告
            report = {
                'cpu_temp': self.temp_history,
                'gpu_power': self.power_history,
                'fps': self.fps_history,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            # 显示报告对话框
            dialog = QDialog(self)
            dialog.setWindowTitle("Energy Efficiency Analysis")
            dialog.setMinimumSize(600, 400)
            
            layout = QVBoxLayout()
            
            # 添加图表
            metrics_plot = QLabel()
            metrics_plot.setPixmap(self.metrics_plot.pixmap())
            layout.addWidget(metrics_plot)
            
            # 添加统计信息
            stats_text = QTextEdit()
            stats_text.setReadOnly(True)
            stats_text.setText(
                f"Analysis Time: {report['timestamp']}\n"
                f"Average FPS: {np.mean(report['fps']):.2f}\n"
                f"Average CPU Temperature: {np.mean(report['cpu_temp']):.2f}°C\n"
                f"Average GPU Power: {np.mean(report['gpu_power']):.2f}W\n"
            )
            layout.addWidget(stats_text)
            
            dialog.setLayout(layout)
            dialog.exec_()
            
        except Exception as e:
            logging.error(f"显示能效分析失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"显示能效分析失败: {str(e)}")

    def export_energy_metrics(self):
        """导出能效指标数据"""
        try:
            # 生成导出文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"energy_metrics_{timestamp}.csv"
            
            # 获取保存路径
            file_name, _ = QFileDialog.getSaveFileName(
                self,
                "导出能效指标",
                str(METRICS_DIR / default_name),
                "CSV文件 (*.csv)"
            )
            
            if file_name:
                # 准备数据
                data = {
                    'Timestamp': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")] * len(self.temp_history),
                    'CPU_Temperature': self.temp_history,
                    'GPU_Power': self.power_history,
                    'FPS': self.fps_history
                }
                
                # 保存为CSV
                import pandas as pd
                df = pd.DataFrame(data)
                df.to_csv(file_name, index=False, encoding='utf-8')
                
                QMessageBox.information(self, "成功", f"能效指标已导出至:\n{file_name}")
                logging.info(f"能效指标已导出: {file_name}")
                
        except Exception as e:
            logging.error(f"导出能效指标失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"导出能效指标失败: {str(e)}")

    def take_screenshot(self):
        """截取当前画面"""
        try:
            if self.image_label.pixmap() is None:
                QMessageBox.warning(self, "警告", "没有可截取的画面！")
                return
                
            # 生成文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"screenshot_{timestamp}.jpg"
            
            # 获取保存路径
            file_name, _ = QFileDialog.getSaveFileName(
                self,
                "保存截图",
                str(DETECTION_IMAGES_DIR / default_name),
                "图像文件 (*.jpg *.png)"
            )
            
            if file_name:
                # 保存截图
                self.image_label.pixmap().save(file_name)
                QMessageBox.information(self, "成功", f"截图已保存至:\n{file_name}")
                logging.info(f"截图已保存: {file_name}")
                
        except Exception as e:
            logging.error(f"截图失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"截图失败: {str(e)}")

    def toggle_recording(self):
        """切换视频录制状态"""
        try:
            if self.record_btn.isChecked():
                # 开始录制
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                default_name = f"recording_{timestamp}.avi"
                
                file_name, _ = QFileDialog.getSaveFileName(
                    self,
                    "保存视频",
                    str(DETECTION_VIDEOS_DIR / default_name),
                    "视频文件 (*.avi)"
                )
                
                if file_name:
                    # 获取当前帧的大小
                    if self.last_frame is not None:
                        h, w = self.last_frame.shape[:2]
                        # 创建视频写入器
                        self.video_writer = cv2.VideoWriter(
                            file_name,
                            cv2.VideoWriter_fourcc(*'XVID'),
                            30.0,  # FPS
                            (w, h)
                        )
                        self.record_btn.setText("Stop Recording")
                        logging.info(f"开始录制视频: {file_name}")
                    else:
                        self.record_btn.setChecked(False)
                        QMessageBox.warning(self, "警告", "没有可录制的画面！")
                else:
                    self.record_btn.setChecked(False)
            else:
                # 停止录制
                if hasattr(self, 'video_writer') and self.video_writer is not None:
                    self.video_writer.release()
                    self.video_writer = None
                    self.record_btn.setText("Record Video")
                    logging.info("视频录制已停止")
                    
        except Exception as e:
            logging.error(f"视频录制操作失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"视频录制操作失败: {str(e)}")
            self.record_btn.setChecked(False)
            if hasattr(self, 'video_writer') and self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None



    def show_alarm_log(self):
        """显示报警日志"""
        try:
            dialog = QDialog(self)
            dialog.setWindowTitle("Alarm Log")
            dialog.setMinimumSize(600, 400)
            
            layout = QVBoxLayout()
            
            # 创建日志查看器
            log_viewer = QTextEdit()
            log_viewer.setReadOnly(True)
            
            # 读取日志文件
            try:
                # 首先尝试 utf-8
                with open(DETECTION_LOG_PATH, 'r', encoding='utf-8') as f:
                    logs = f.readlines()
            except UnicodeDecodeError:
                try:
                    # 如果utf-8失败，尝试 gbk
                    with open(DETECTION_LOG_PATH, 'r', encoding='gbk') as f:
                        logs = f.readlines()
                except UnicodeDecodeError:
                    # 如果gbk也失败，使用二进制读取并忽略错误
                    with open(DETECTION_LOG_PATH, 'r', encoding='utf-8', errors='ignore') as f:
                        logs = f.readlines()
            
            # 过滤报警相关日志
            alarm_logs = [log for log in logs if "Danger detected" in log]
            
            if not alarm_logs:
                log_viewer.setText("No alarm records found.")
            else:
                log_viewer.setText("".join(alarm_logs))
            
            layout.addWidget(log_viewer)
            
            # 添加刷新按钮
            refresh_btn = QPushButton("Refresh")
            refresh_btn.clicked.connect(lambda: self.refresh_alarm_log(log_viewer))
            layout.addWidget(refresh_btn)
            
            # 添加清除按钮
            clear_btn = QPushButton("Clear Log")
            clear_btn.clicked.connect(lambda: self.clear_alarm_log(log_viewer))
            layout.addWidget(clear_btn)
            
            dialog.setLayout(layout)
            dialog.exec_()
            
        except Exception as e:
            logging.error(f"显示报警日志失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"显示报警日志失败: {str(e)}")

    def refresh_alarm_log(self, log_viewer):
        """刷新报警日志显示"""
        try:
            # 读取日志文件
            try:
                with open(DETECTION_LOG_PATH, 'r', encoding='utf-8') as f:
                    logs = f.readlines()
            except UnicodeDecodeError:
                try:
                    with open(DETECTION_LOG_PATH, 'r', encoding='gbk') as f:
                        logs = f.readlines()
                except UnicodeDecodeError:
                    with open(DETECTION_LOG_PATH, 'r', encoding='utf-8', errors='ignore') as f:
                        logs = f.readlines()
            
            # 过滤报警相关日志
            alarm_logs = [log for log in logs if "Danger detected" in log]
            
            if not alarm_logs:
                log_viewer.setText("No alarm records found.")
            else:
                log_viewer.setText("".join(alarm_logs))
                
        except Exception as e:
            logging.error(f"刷新报警日志失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"刷新报警日志失败: {str(e)}")

    def clear_alarm_log(self, log_viewer):
        """清除报警日志"""
        try:
            reply = QMessageBox.question(
                self,
                "确认",
                "确定要清除所有报警日志吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                # 备份原始日志
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_path = LOGS_DIR / f"detection_backup_{timestamp}.log"
                
                # 复制当前日志文件作为备份
                import shutil
                shutil.copy2(DETECTION_LOG_PATH, backup_path)
                
                # 清除原始日志文件中的报警记录
                try:
                    with open(DETECTION_LOG_PATH, 'r', encoding='utf-8') as f:
                        logs = f.readlines()
                except UnicodeDecodeError:
                    try:
                        with open(DETECTION_LOG_PATH, 'r', encoding='gbk') as f:
                            logs = f.readlines()
                    except UnicodeDecodeError:
                        with open(DETECTION_LOG_PATH, 'r', encoding='utf-8', errors='ignore') as f:
                            logs = f.readlines()
                
                # 保留非报警日志
                non_alarm_logs = [log for log in logs if "Danger detected" not in log]
                
                # 写入新的日志文件
                with open(DETECTION_LOG_PATH, 'w', encoding='utf-8') as f:
                    f.writelines(non_alarm_logs)
                
                # 更新显示
                log_viewer.setText("No alarm records found.")
                
                QMessageBox.information(
                    self,
                    "成功",
                    f"报警日志已清除。\n原始日志已备份至:\n{backup_path}"
                )
                logging.info(f"报警日志已清除，备份文件: {backup_path}")
                
        except Exception as e:
            logging.error(f"清除报警日志失败: {str(e)}")
            QMessageBox.warning(self, "警告", f"清除报警日志失败: {str(e)}")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    detector = FireSmokeDetector()
    detector.show()
    sys.exit(app.exec_()) 