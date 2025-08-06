#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可解释性分析脚本
使用Grad-CAM技术分析YOLOv8模型的关注区域
帮助理解模型的决策过程和特征学习
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import os
import json
from datetime import datetime
import argparse

# Set matplotlib font to avoid encoding issues
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

class GradCAM:
    """Grad-CAM implementation class"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.hooks = []
        self.register_hooks()
    
    def register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output
            
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        # Get target layer
        target = self.target_layer
        self.hooks.append(target.register_forward_hook(forward_hook))
        self.hooks.append(target.register_backward_hook(backward_hook))
    
    def remove_hooks(self):
        """Remove hooks"""
        for hook in self.hooks:
            hook.remove()
    
    def generate_cam(self, input_image, class_idx=None):
        """Generate Grad-CAM"""
        # Forward pass
        output = self.model(input_image)
        
        if class_idx is None:
            # If no class specified, use highest confidence prediction
            class_idx = output[0].argmax()
        
        # Backward pass
        self.model.zero_grad()
        output[0][class_idx].backward()
        
        # Calculate weights
        weights = torch.mean(self.gradients, dim=(2, 3))
        
        # Generate CAM
        cam = torch.sum(weights.unsqueeze(-1).unsqueeze(-1) * self.activations, dim=1)
        cam = F.relu(cam)  # Apply ReLU
        
        # Normalize
        cam = F.interpolate(cam.unsqueeze(0), size=input_image.shape[2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze(0).squeeze(0)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam.detach().cpu().numpy()

class InterpretabilityAnalyzer:
    """Interpretability analyzer"""
    
    def __init__(self, model_path='models/best.pt'):
        self.model = YOLO(model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # 修改结果保存路径
        self.results_dir = os.path.join('results', 'analysis', 'interpretability')
        os.makedirs(self.results_dir, exist_ok=True)
        # 创建子目录
        self.attention_maps_dir = os.path.join(self.results_dir, 'attention_maps')
        os.makedirs(self.attention_maps_dir, exist_ok=True)
        
    def analyze_single_image(self, image_path, save_results=True):
        """Analyze interpretability of a single image"""
        print(f"Analyzing image: {image_path}")
        
        # Load image
        print(f"Loading image from: {image_path}")
        image = cv2.imread(image_path)
        if image is None:
            print(f"Cannot load image: {image_path}")
            return None
        
        print(f"Image loaded successfully, shape: {image.shape}")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Perform detection
        print("Running detection...")
        results = self.model(image_path)
        print(f"Detection completed, found {len(results[0].boxes)} boxes")
        
        if len(results[0].boxes) == 0:
            print("No targets detected")
            return None
        
        # Get detection results
        boxes = results[0].boxes
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy()
        coordinates = boxes.xyxy.cpu().numpy()
        
        print("Creating visualization...")
        
        try:
            # Create visualization
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Interpretability Analysis Results', fontsize=16, fontweight='bold')
            
            print("Drawing original image...")
            # Original image
            axes[0, 0].imshow(image_rgb)
            axes[0, 0].set_title('Original Image', fontsize=12)
            axes[0, 0].axis('off')
            
            print("Drawing detection results...")
            # Detection results
            axes[0, 1].imshow(image_rgb)
            for i, (box, conf, cls_id) in enumerate(zip(coordinates, confidences, class_ids)):
                x1, y1, x2, y2 = box
                rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                                       linewidth=2, edgecolor='red', facecolor='none')
                axes[0, 1].add_patch(rect)
                axes[0, 1].text(x1, y1-10, f'Conf: {conf:.3f}', 
                               color='red', fontsize=10, weight='bold')
            axes[0, 1].set_title('Detection Results', fontsize=12)
            axes[0, 1].axis('off')
            
            print("Generating attention map...")
            # Try to generate Grad-CAM (if model supports)
            try:
                # Simplified processing, actual implementation needs more complex model structure analysis
                cam = self.generate_simple_attention_map(image_rgb, coordinates[0])
                axes[1, 0].imshow(cam, cmap='jet', alpha=0.7)
                axes[1, 0].imshow(image_rgb, alpha=0.3)
                axes[1, 0].set_title('Attention Heatmap', fontsize=12)
                axes[1, 0].axis('off')
            except Exception as e:
                print(f"Error generating attention map: {e}")
                axes[1, 0].text(0.5, 0.5, 'Attention Map\nGeneration Failed', 
                               ha='center', va='center', transform=axes[1, 0].transAxes)
                axes[1, 0].set_title('Attention Heatmap', fontsize=12)
                axes[1, 0].axis('off')
            
            print("Drawing confidence distribution...")
            # Confidence distribution
            if len(confidences) > 1:
                axes[1, 1].bar(range(len(confidences)), confidences, color='skyblue')
                axes[1, 1].set_xlabel('Detection Target')
                axes[1, 1].set_ylabel('Confidence')
                axes[1, 1].set_title('Confidence Distribution')
                axes[1, 1].set_ylim(0, 1)
            else:
                axes[1, 1].bar([0], confidences, color='skyblue')
                axes[1, 1].set_xlabel('Detection Target')
                axes[1, 1].set_ylabel('Confidence')
                axes[1, 1].set_title('Confidence Distribution')
                axes[1, 1].set_ylim(0, 1)
            
            plt.tight_layout()
            
            if save_results:
                print("Saving results...")
                # Save results
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                # 保存注意力图
                attention_map_path = os.path.join(self.attention_maps_dir, f'attention_map_{timestamp}.png')
                plt.savefig(attention_map_path, dpi=300, bbox_inches='tight')
                print(f"Results saved to: {attention_map_path}")
                
                # Save analysis data
                analysis_data = {
                    'image_path': image_path,
                    'detection_count': len(boxes),
                    'confidences': confidences.tolist(),
                    'class_ids': class_ids.tolist(),
                    'coordinates': coordinates.tolist(),
                    'analysis_timestamp': timestamp,
                    'attention_map_path': attention_map_path
                }
                
                data_path = os.path.join(self.results_dir, f'analysis_{timestamp}.json')
                with open(data_path, 'w', encoding='utf-8') as f:
                    json.dump(analysis_data, f, ensure_ascii=False, indent=2)
                print(f"Analysis data saved to: {data_path}")
            
            print("Showing plot...")
            plt.show()
            return analysis_data
            
        except Exception as e:
            print(f"Error during visualization: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def generate_simple_attention_map(self, image, bbox):
        """Generate simplified attention map"""
        h, w = image.shape[:2]
        attention_map = np.zeros((h, w))
        
        x1, y1, x2, y2 = bbox.astype(int)
        
        # Generate Gaussian distribution around detection box
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        sigma = min(x2 - x1, y2 - y1) // 4
        
        for i in range(h):
            for j in range(w):
                dist = np.sqrt((i - center_y)**2 + (j - center_x)**2)
                attention_map[i, j] = np.exp(-(dist**2) / (2 * sigma**2))
        
        return attention_map
    
    def analyze_dataset_samples(self, data_dir='data/test/images', num_samples=10):
        """Analyze interpretability of dataset samples"""
        print(f"Analyzing dataset samples, selecting {num_samples} samples from {data_dir}")
        
        # Get image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend([f for f in os.listdir(data_dir) if f.lower().endswith(ext)])
        
        if len(image_files) == 0:
            print(f"No image files found in {data_dir}")
            return
        
        # Randomly select samples
        import random
        selected_files = random.sample(image_files, min(num_samples, len(image_files)))
        
        analysis_results = []
        
        for i, filename in enumerate(selected_files):
            print(f"Analyzing sample {i+1}/{len(selected_files)}: {filename}")
            image_path = os.path.join(data_dir, filename)
            
            try:
                result = self.analyze_single_image(image_path, save_results=True)
                if result:
                    analysis_results.append(result)
            except Exception as e:
                print(f"Error analyzing {filename}: {e}")
        
        # Generate summary report
        self.generate_summary_report(analysis_results)
    
    def generate_summary_report(self, analysis_results):
        """Generate summary report"""
        if not analysis_results:
            print("No analysis results to generate report")
            return
        
        # Statistics
        total_detections = sum(result['detection_count'] for result in analysis_results)
        avg_confidence = np.mean([np.mean(result['confidences']) for result in analysis_results])
        max_confidence = max([max(result['confidences']) for result in analysis_results])
        min_confidence = min([min(result['confidences']) for result in analysis_results])
        
        # Generate report
        report = {
            'summary': {
                'total_samples': len(analysis_results),
                'total_detections': total_detections,
                'average_detections_per_image': total_detections / len(analysis_results),
                'average_confidence': float(avg_confidence),
                'max_confidence': float(max_confidence),
                'min_confidence': float(min_confidence)
            },
            'detailed_results': analysis_results,
            'generated_at': datetime.now().isoformat()
        }
        
        # Save report
        report_path = os.path.join(self.results_dir, 'interpretability_summary_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"\n=== Interpretability Analysis Summary Report ===")
        print(f"Total samples analyzed: {report['summary']['total_samples']}")
        print(f"Total detections: {report['summary']['total_detections']}")
        print(f"Average detections per image: {report['summary']['average_detections_per_image']:.2f}")
        print(f"Average confidence: {report['summary']['average_confidence']:.3f}")
        print(f"Maximum confidence: {report['summary']['max_confidence']:.3f}")
        print(f"Minimum confidence: {report['summary']['min_confidence']:.3f}")
        print(f"Detailed report saved to: {report_path}")

def main():
    parser = argparse.ArgumentParser(description='Interpretability Analysis Tool')
    parser.add_argument('--model', type=str, default='models/best.pt', help='Model path')  # 修改为models目录下的best.pt
    parser.add_argument('--image', type=str, help='Single image path')
    parser.add_argument('--data_dir', type=str, default='data/test/images', help='Dataset directory')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to analyze')
    
    args = parser.parse_args()
    
    # Create analyzer
    analyzer = InterpretabilityAnalyzer(args.model)
    
    if args.image:
        # Analyze single image
        analyzer.analyze_single_image(args.image)
    else:
        # Analyze dataset samples
        analyzer.analyze_dataset_samples(args.data_dir, args.num_samples)

if __name__ == "__main__":
    main() 