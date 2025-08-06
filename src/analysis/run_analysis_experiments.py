#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
综合分析和实验运行脚本
统一运行可解释性分析和对比实验
"""

import os
import sys
import argparse
from datetime import datetime
import json
from pathlib import Path

# 添加项目根目录到Python路径
ROOT_DIR = Path(__file__).parent.parent.parent.absolute()
sys.path.append(str(ROOT_DIR))

try:
    from configs.paths import (
        MODELS_DIR,
        BEST_MODEL_PATH,
        TEST_IMAGES_DIR,
        INTERPRETABILITY_DIR,
        INTERPRETABILITY_REPORT_PATH,
        COMPARATIVE_DIR,
        MODEL_COMPARISON_PATH,
        DETAILED_COMPARISON_PATH,
        PERFORMANCE_ANALYSIS_PATH,
        RESULTS_DIR
    )
except ImportError:
    print("警告：无法导入paths配置，使用默认路径")
    MODELS_DIR = ROOT_DIR / 'models'
    BEST_MODEL_PATH = MODELS_DIR / 'best.pt'
    TEST_IMAGES_DIR = ROOT_DIR / 'data' / 'test' / 'images'
    RESULTS_DIR = ROOT_DIR / 'results'
    INTERPRETABILITY_DIR = RESULTS_DIR / 'analysis' / 'interpretability'
    INTERPRETABILITY_REPORT_PATH = INTERPRETABILITY_DIR / 'interpretability_report.json'
    COMPARATIVE_DIR = RESULTS_DIR / 'analysis' / 'comparative'
    MODEL_COMPARISON_PATH = COMPARATIVE_DIR / 'model_comparison.csv'
    DETAILED_COMPARISON_PATH = COMPARATIVE_DIR / 'detailed_comparison_results.json'
    PERFORMANCE_ANALYSIS_PATH = COMPARATIVE_DIR / 'performance_analysis.json'

# 确保必要的目录存在
def ensure_dirs():
    """确保所有必要的目录都存在"""
    dirs = [INTERPRETABILITY_DIR, COMPARATIVE_DIR]
    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)

ensure_dirs()

def run_interpretability_analysis(args):
    """运行可解释性分析"""
    print("=" * 50)
    print("开始可解释性分析...")
    print("=" * 50)
    
    from interpretability_analysis_en import InterpretabilityAnalyzer
    
    analyzer = InterpretabilityAnalyzer(args.model)
    
    if args.single_image:
        print(f"分析单张图片: {args.single_image}")
        analyzer.analyze_single_image(Path(args.single_image))
    else:
        print(f"分析数据集样本，数量: {args.num_samples}")
        analyzer.analyze_dataset_samples(Path(args.data_dir), args.num_samples)

def run_comparative_experiments(args):
    """运行对比实验"""
    print("=" * 50)
    print("开始对比实验...")
    print("=" * 50)
    
    from comparative_experiments_en import ComparativeExperimenter
    
    experimenter = ComparativeExperimenter(Path(args.test_dir), Path(args.results_dir))
    
    if args.analysis_only:
        print("仅进行性能分析...")
        experimenter.generate_performance_analysis()
    else:
        print("运行完整对比实验...")
        experimenter.run_comparative_experiments()
        experimenter.generate_performance_analysis()

def generate_comprehensive_report():
    """生成综合分析报告"""
    print("=" * 50)
    print("生成综合分析报告...")
    print("=" * 50)
    
    report = {
        'analysis_info': {
            'timestamp': datetime.now().isoformat(),
            'analysis_type': 'comprehensive',
            'components': ['interpretability', 'comparative_experiments']
        },
        'interpretability_results': {},
        'comparative_results': {},
        'summary': {}
    }
    
    # 读取可解释性分析结果
    if INTERPRETABILITY_REPORT_PATH.exists():
        with open(INTERPRETABILITY_REPORT_PATH, 'r', encoding='utf-8') as f:
            report['interpretability_results'] = json.load(f)
    
    # 读取对比实验结果
    if DETAILED_COMPARISON_PATH.exists():
        with open(DETAILED_COMPARISON_PATH, 'r', encoding='utf-8') as f:
            report['comparative_results'] = json.load(f)
    
    if PERFORMANCE_ANALYSIS_PATH.exists():
        with open(PERFORMANCE_ANALYSIS_PATH, 'r', encoding='utf-8') as f:
            report['performance_analysis'] = json.load(f)
    
    # 生成总结
    summary = {
        'total_models_tested': 0,
        'best_performing_model': None,
        'interpretability_insights': [],
        'key_findings': []
    }
    
    # 统计模型数量
    if 'comparative_results' in report and 'comparison_results' in report['comparative_results']:
        summary['total_models_tested'] = len(report['comparative_results']['comparison_results'])
    
    # 找出最佳模型
    if 'performance_analysis' in report and 'balanced_model' in report['performance_analysis']:
        summary['best_performing_model'] = report['performance_analysis']['balanced_model']['model_name']
    
    # 添加关键发现
    if 'interpretability_results' in report and 'summary' in report['interpretability_results']:
        interpret_summary = report['interpretability_results']['summary']
        summary['interpretability_insights'].append(f"分析了 {interpret_summary.get('total_samples', 0)} 个样本")
        summary['interpretability_insights'].append(f"平均置信度: {interpret_summary.get('average_confidence', 0):.3f}")
    
    if 'comparative_results' in report and 'comparison_results' in report['comparative_results']:
        models = report['comparative_results']['comparison_results']
        if models:
            fastest = min(models, key=lambda x: x['avg_inference_time'])
            most_accurate = max(models, key=lambda x: x['avg_confidence'])
            
            summary['key_findings'].append(f"最快模型: {fastest['model_name']} ({fastest['avg_inference_time']*1000:.1f}ms)")
            summary['key_findings'].append(f"最准确模型: {most_accurate['model_name']} (置信度: {most_accurate['avg_confidence']:.3f})")
    
    report['summary'] = summary
    
    # 保存综合报告
    report_path = RESULTS_DIR / 'comprehensive_analysis_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"综合分析报告已保存到: {report_path}")
    
    # 打印总结
    print("\n" + "=" * 50)
    print("综合分析总结")
    print("=" * 50)
    print(f"测试模型总数: {summary['total_models_tested']}")
    print(f"综合最佳模型: {summary['best_performing_model']}")
    
    if summary['interpretability_insights']:
        print("\n可解释性分析洞察:")
        for insight in summary['interpretability_insights']:
            print(f"  - {insight}")
    
    if summary['key_findings']:
        print("\n关键发现:")
        for finding in summary['key_findings']:
            print(f"  - {finding}")

def main():
    parser = argparse.ArgumentParser(description='综合分析和实验运行工具')
    parser.add_argument('--mode', type=str, choices=['interpretability', 'comparative', 'comprehensive', 'all'], 
                       default='all', help='运行模式')
    
    # 可解释性分析参数
    parser.add_argument('--model', type=str, default=str(BEST_MODEL_PATH), help='模型路径')
    parser.add_argument('--single_image', type=str, help='单张图片路径')
    parser.add_argument('--data_dir', type=str, default=str(TEST_IMAGES_DIR), help='数据集目录')
    parser.add_argument('--num_samples', type=int, default=10, help='分析样本数量')
    
    # 对比实验参数
    parser.add_argument('--test_dir', type=str, default=str(TEST_IMAGES_DIR), help='测试数据目录')
    parser.add_argument('--results_dir', type=str, default=str(COMPARATIVE_DIR), help='结果保存目录')
    parser.add_argument('--analysis_only', action='store_true', help='仅进行性能分析')
    
    args = parser.parse_args()
    
    print("工业火灾烟雾检测系统 - 综合分析和实验工具")
    print("=" * 60)
    print(f"运行模式: {args.mode}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    try:
        if args.mode in ['interpretability', 'all']:
            run_interpretability_analysis(args)
        
        if args.mode in ['comparative', 'all']:
            run_comparative_experiments(args)
        
        if args.mode in ['comprehensive', 'all']:
            generate_comprehensive_report()
        
        print("\n" + "=" * 60)
        print("所有分析和实验完成！")
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)
        
        # 显示结果文件位置
        print("\n结果文件位置:")
        print(f"  - 可解释性分析结果: {INTERPRETABILITY_DIR}/")
        print(f"  - 对比实验结果: {COMPARATIVE_DIR}/")
        report_path = RESULTS_DIR / 'comprehensive_analysis_report.json'
        if report_path.exists():
            print(f"  - 综合分析报告: {report_path}")
        
    except Exception as e:
        print(f"运行过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main() 