#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Alarm System Integration for Fire and Smoke Detection
系统集成与报警联动实现
"""

import os
import json
import cv2
import numpy as np
import time
import threading
import logging
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import requests

# 添加项目根目录到Python路径
ROOT_DIR = Path(__file__).parent.parent.parent.absolute()
import sys
sys.path.append(str(ROOT_DIR))

try:
    from configs.paths import (
        MODELS_DIR,
        BEST_MODEL_PATH,
        RESULTS_DIR,
        LOGS_DIR,
        ALARM_CONFIG_PATH,
        ALARM_HISTORY_PATH,
        ALARM_LOG_PATH
    )
except ImportError:
    print("警告：无法导入paths配置，使用默认路径")
    MODELS_DIR = ROOT_DIR / 'models'
    BEST_MODEL_PATH = MODELS_DIR / 'best.pt'
    RESULTS_DIR = ROOT_DIR / 'results'
    LOGS_DIR = RESULTS_DIR / 'logs'
    ALARM_CONFIG_PATH = ROOT_DIR / 'configs' / 'alarm_config.json'
    ALARM_HISTORY_PATH = RESULTS_DIR / 'alarm_history.json'
    ALARM_LOG_PATH = LOGS_DIR / 'alarm_system.log'

# 确保目录存在
LOGS_DIR.mkdir(parents=True, exist_ok=True)

class AlarmSystem:
    def __init__(self, model_path=BEST_MODEL_PATH, config_path=ALARM_CONFIG_PATH):
        """初始化报警系统"""
        self.model = YOLO(model_path)
        self.config = self.load_config(config_path)
        self.setup_logging()
        self.alarm_history = []
        self.is_running = False
        self.detection_thread = None
        
        # 报警状态
        self.alarm_active = False
        self.last_alarm_time = None
        self.consecutive_detections = 0
        
        self.logger.info("报警系统初始化完成")
        self.logger.info(f"使用模型: {model_path}")
        self.logger.info(f"配置文件: {config_path}")
    
    def load_config(self, config_path):
        """加载报警配置"""
        default_config = {
            "detection": {
                "confidence_threshold": 0.5,
                "nms_threshold": 0.4,
                "frame_interval": 1.0,  # 检测间隔(秒)
                "consecutive_frames": 3   # 连续检测帧数阈值
            },
            "alarm": {
                "enable_email": True,
                "enable_sms": False,
                "enable_webhook": False,
                "cooldown_period": 60,  # 报警冷却期(秒)
                "max_alarms_per_hour": 10
            },
            "email": {
                "smtp_server": "smtp.gmail.com",
                "smtp_port": 587,
                "username": "your_email@gmail.com",
                "password": "your_app_password",
                "recipients": ["admin@company.com"]
            },
            "webhook": {
                "url": "http://localhost:8080/alarm",
                "headers": {"Content-Type": "application/json"}
            },
            "logging": {
                "level": "INFO",
                "file": "alarm_system.log",
                "max_size": "10MB",
                "backup_count": 5
            }
        }
        
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
                # 合并默认配置
                for key, value in default_config.items():
                    if key not in config:
                        config[key] = value
                    elif isinstance(value, dict):
                        for sub_key, sub_value in value.items():
                            if sub_key not in config[key]:
                                config[key][sub_key] = sub_value
        else:
            config = default_config
            # 保存默认配置
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
        
        return config
    
    def setup_logging(self):
        """设置日志系统"""
        log_config = self.config['logging']
        
        # 配置日志
        logging.basicConfig(
            level=getattr(logging, log_config['level']),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(ALARM_LOG_PATH, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger('AlarmSystem')
    
    def detect_frame(self, frame):
        """检测单帧图像"""
        results = self.model(frame, conf=self.config['detection']['confidence_threshold'],
                           nms=True)
        
        detections = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    bbox = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    detections.append({
                        'bbox': bbox.tolist(),
                        'confidence': float(conf),
                        'class': cls,
                        'class_name': self.model.names[cls]
                    })
        
        return detections
    
    def should_trigger_alarm(self, detections):
        """判断是否应该触发报警"""
        if not detections:
            self.consecutive_detections = 0
            return False
        
        # 检查是否有火灾/烟雾检测
        fire_detections = [d for d in detections if d['class_name'] in ['fire', 'smoke']]
        
        if fire_detections:
            self.consecutive_detections += 1
        else:
            self.consecutive_detections = 0
        
        # 检查连续检测阈值
        if self.consecutive_detections >= self.config['detection']['consecutive_frames']:
            # 检查冷却期
            if self.last_alarm_time is None or \
               (time.time() - self.last_alarm_time) > self.config['alarm']['cooldown_period']:
                return True
        
        return False
    
    def send_email_alarm(self, detections, frame_info):
        """发送邮件报警"""
        if not self.config['alarm']['enable_email']:
            return
        
        try:
            email_config = self.config['email']
            
            # 构建邮件内容
            subject = "🚨 Fire/Smoke Detection Alert"
            
            # 统计检测结果
            class_counts = {}
            for det in detections:
                class_name = det['class_name']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            body = f"""
Fire/Smoke Detection Alert

Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Location: {frame_info.get('location', 'Unknown')}
Camera: {frame_info.get('camera_id', 'Unknown')}

Detection Results:
"""
            for class_name, count in class_counts.items():
                body += f"- {class_name}: {count} detected\n"
            
            body += f"""
Total Detections: {len(detections)}
Max Confidence: {max([d['confidence'] for d in detections]):.3f}

This is an automated alert from the Fire Detection System.
Please verify the situation immediately.
"""
            
            # 发送邮件
            msg = MIMEMultipart()
            msg['From'] = email_config['username']
            msg['To'] = ', '.join(email_config['recipients'])
            msg['Subject'] = subject
            msg.attach(MIMEText(body, 'plain'))
            
            server = smtplib.SMTP(email_config['smtp_server'], email_config['smtp_port'])
            server.starttls()
            server.login(email_config['username'], email_config['password'])
            server.send_message(msg)
            server.quit()
            
            self.logger.info(f"Email alarm sent to {email_config['recipients']}")
            
        except Exception as e:
            self.logger.error(f"Failed to send email alarm: {e}")
    
    def send_webhook_alarm(self, detections, frame_info):
        """发送Webhook报警"""
        if not self.config['alarm']['enable_webhook']:
            return
        
        try:
            webhook_config = self.config['webhook']
            
            # 构建报警数据
            alarm_data = {
                'timestamp': datetime.now().isoformat(),
                'alarm_type': 'fire_smoke_detection',
                'detections': detections,
                'frame_info': frame_info,
                'system_status': {
                    'alarm_active': self.alarm_active,
                    'consecutive_detections': self.consecutive_detections
                }
            }
            
            # 发送HTTP请求
            response = requests.post(
                webhook_config['url'],
                json=alarm_data,
                headers=webhook_config['headers'],
                timeout=10
            )
            
            if response.status_code == 200:
                self.logger.info("Webhook alarm sent successfully")
            else:
                self.logger.warning(f"Webhook alarm failed with status {response.status_code}")
                
        except Exception as e:
            self.logger.error(f"Failed to send webhook alarm: {e}")
    
    def trigger_alarm(self, detections, frame_info):
        """触发报警"""
        current_time = time.time()
        
        # 检查报警频率限制
        recent_alarms = [a for a in self.alarm_history 
                        if current_time - a['timestamp'] < 3600]  # 1小时内
        
        if len(recent_alarms) >= self.config['alarm']['max_alarms_per_hour']:
            self.logger.warning("Alarm frequency limit reached, skipping alarm")
            return
        
        # 记录报警
        alarm_record = {
            'timestamp': current_time,
            'detections': detections,
            'frame_info': frame_info,
            'consecutive_detections': self.consecutive_detections
        }
        self.alarm_history.append(alarm_record)
        
        # 更新状态
        self.alarm_active = True
        self.last_alarm_time = current_time
        
        # 发送报警
        self.send_email_alarm(detections, frame_info)
        self.send_webhook_alarm(detections, frame_info)
        
        self.logger.warning(f"ALARM TRIGGERED: {len(detections)} fire/smoke detections")
    
    def process_video_stream(self, video_source=0):
        """处理视频流"""
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            self.logger.error(f"Failed to open video source: {video_source}")
            return
        
        self.logger.info(f"Started processing video stream from source: {video_source}")
        
        frame_count = 0
        last_detection_time = 0
        
        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                self.logger.warning("Failed to read frame from video stream")
                break
            
            current_time = time.time()
            
            # 按间隔进行检测
            if current_time - last_detection_time >= self.config['detection']['frame_interval']:
                # 检测
                detections = self.detect_frame(frame)
                
                # 构建帧信息
                frame_info = {
                    'frame_number': frame_count,
                    'timestamp': current_time,
                    'camera_id': video_source,
                    'location': 'Main Building - Floor 1'
                }
                
                # 检查是否需要报警
                if self.should_trigger_alarm(detections):
                    self.trigger_alarm(detections, frame_info)
                
                # 记录检测结果
                if detections:
                    self.logger.info(f"Frame {frame_count}: {len(detections)} detections")
                
                last_detection_time = current_time
            
            frame_count += 1
            
            # 显示实时检测结果（可选）
            if self.config.get('display', {}).get('show_preview', False):
                self.draw_detections(frame, detections)
                cv2.imshow('Fire Detection System', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        cap.release()
        cv2.destroyAllWindows()
        self.logger.info("Video stream processing stopped")
    
    def draw_detections(self, frame, detections):
        """在帧上绘制检测结果"""
        for det in detections:
            bbox = det['bbox']
            conf = det['confidence']
            class_name = det['class_name']
            
            # 绘制边界框
            cv2.rectangle(frame, 
                         (int(bbox[0]), int(bbox[1])), 
                         (int(bbox[2]), int(bbox[3])), 
                         (0, 0, 255), 2)
            
            # 绘制标签
            label = f"{class_name}: {conf:.2f}"
            cv2.putText(frame, label, 
                       (int(bbox[0]), int(bbox[1]) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    def start_monitoring(self, video_source=0):
        """开始监控"""
        if self.is_running:
            self.logger.warning("Monitoring is already running")
            return
        
        self.is_running = True
        self.detection_thread = threading.Thread(
            target=self.process_video_stream, 
            args=(video_source,)
        )
        self.detection_thread.start()
        
        self.logger.info("Fire detection monitoring started")
    
    def stop_monitoring(self):
        """停止监控"""
        self.is_running = False
        
        if self.detection_thread:
            self.detection_thread.join()
        
        self.logger.info("Fire detection monitoring stopped")
    
    def get_system_status(self):
        """获取系统状态"""
        return {
            'is_running': self.is_running,
            'alarm_active': self.alarm_active,
            'consecutive_detections': self.consecutive_detections,
            'total_alarms': len(self.alarm_history),
            'last_alarm_time': self.last_alarm_time,
            'recent_alarms': self.alarm_history[-10:] if self.alarm_history else []
        }
    
    def save_alarm_history(self, filename=None):
        """保存报警历史"""
        if filename is None:
            filename = ALARM_HISTORY_PATH
            
        history_data = {
            'export_time': datetime.now().isoformat(),
            'total_alarms': len(self.alarm_history),
            'alarms': self.alarm_history
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(history_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"报警历史已保存至: {filename}")

def main():
    """主函数 - 演示报警系统"""
    print("="*50)
    print("火灾烟雾检测报警系统")
    print("="*50)
    
    # 创建报警系统
    alarm_system = AlarmSystem()
    
    try:
        # 显示系统状态
        status = alarm_system.get_system_status()
        print(f"\n系统状态:")
        print(f"- 运行状态: {'运行中' if status['is_running'] else '已停止'}")
        print(f"- 报警状态: {'激活' if status['alarm_active'] else '未激活'}")
        print(f"- 历史报警: {status['total_alarms']} 次")
        
        # 开始监控
        print("\n开始监控... (按 Ctrl+C 停止)")
        alarm_system.start_monitoring(video_source=0)  # 使用默认摄像头
        
        # 保持运行
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n正在停止监控...")
        alarm_system.stop_monitoring()
        
        # 保存报警历史
        alarm_system.save_alarm_history()
        
        print("\n系统已停止。报警历史已保存。")
    except Exception as e:
        print(f"\n系统错误: {e}")
        alarm_system.logger.error(f"系统错误: {e}")
    finally:
        if alarm_system.is_running:
            alarm_system.stop_monitoring()
            alarm_system.save_alarm_history()

if __name__ == "__main__":
    main() 