#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版训练流程运行脚本
包含以下步骤：
1. 构建全局平均超图
2. 训练增强版模型（包含超图重构损失和域对抗训练）
3. 测试训练好的模型在各个被试上的表现
"""

import argparse
import subprocess
import sys
import os


def run_command(cmd, description):
    """运行命令并显示进度"""
    print(f"\n{'='*60}")
    print(f"步骤: {description}")
    print(f"命令: {cmd}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print("输出:")
        print(result.stdout)
        if result.stderr:
            print("错误:")
            print(result.stderr)
        print(f"✓ {description} 完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} 失败")
        print(f"错误码: {e.returncode}")
        print("输出:")
        print(e.stdout)
        print("错误:")
        print(e.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(description='Run enhanced training pipeline for SEED-V HCoN')
    parser.add_argument('--skip-hypergraph', action='store_true', 
                       help='skip hypergraph construction (use existing file)')
    parser.add_argument('--skip-training', action='store_true', 
                       help='skip model training (use existing model)')
    parser.add_argument('--skip-testing', action='store_true', 
                       help='skip model testing')
    parser.add_argument('--epochs', type=int, default=30, help='number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='batch size')
    parser.add_argument('--quick', action='store_true', help='quick mode')
    parser.add_argument('--hypergraph-method', type=str, default='knn', 
                       choices=['knn', 'correlation', 'distance', 'clustering'],
                       help='hypergraph construction method')
    parser.add_argument('--hypergraph-edges', type=int, default=25, 
                       help='number of hyperedges')
    parser.add_argument('--hypergraph-loss-weight', type=float, default=0.1, 
                       help='weight for hypergraph reconstruction loss')
    parser.add_argument('--domain-loss-weight', type=float, default=0.1, 
                       help='weight for domain adversarial loss')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("增强版SEED-V跨被试迁移学习训练流程")
    print("包含全局平均超图、超图重构损失和域对抗训练")
    print("=" * 80)
    
    success = True
    
    # 步骤1: 构建全局平均超图
    if not args.skip_hypergraph:
        cmd = (f"python build_global_hypergraph.py "
               f"--subjects 1-16 "
               f"--num-hyperedges {args.hypergraph_edges} "
               f"--method {args.hypergraph_method} "
               f"--output global_hypergraph.npy")
        
        success = run_command(cmd, "构建全局平均超图") and success
    else:
        print("\n⏭️  跳过超图构建，使用现有文件")
    
    # 步骤2: 训练增强版模型
    if not args.skip_training and success:
        training_cmd = (f"python enhanced_training.py "
                       f"--epochs {args.epochs} "
                       f"--batch-size {args.batch_size}")
        
        if args.quick:
            training_cmd += " --quick"
        
        training_cmd += (f" --hypergraph-path global_hypergraph.npy "
                        f"--model-save-path enhanced_hcon_model.pth "
                        f"--hypergraph-loss-weight {args.hypergraph_loss_weight} "
                        f"--domain-loss-weight {args.domain_loss_weight} "
                        f"--use-domain-adaptation")
        
        success = run_command(training_cmd, "训练增强版模型") and success
    else:
        if not success:
            print("\n✗ 由于前面的步骤失败，跳过训练")
        else:
            print("\n⏭️  跳过训练，使用现有模型")
    
    # 步骤3: 测试模型
    if not args.skip_testing and success:
        testing_cmd = (f"python test_trained_model.py "
                      f"--model-path enhanced_hcon_model.pth "
                      f"--subjects 1-16 "
                      f"--batch-size {args.batch_size}")
        
        if args.quick:
            testing_cmd += " --quick"
        
        success = run_command(testing_cmd, "测试模型在各被试上的表现") and success
    else:
        if not success:
            print("\n✗ 由于前面的步骤失败，跳过测试")
        else:
            print("\n⏭️  跳过测试")
    
    # 总结
    print("\n" + "=" * 80)
    if success:
        print("🎉 增强版训练流程完成！")
        print("\n生成的文件:")
        if not args.skip_hypergraph:
            print("  - global_hypergraph.npy: 全局平均超图")
        if not args.skip_training:
            print("  - enhanced_hcon_model.pth: 训练好的模型")
            print("  - enhanced_training_curves.png: 训练曲线图")
        if not args.skip_testing:
            print("  - subject_accuracies.png: 各被试准确率图")
            print("  - combined_confusion_matrix.png: 混淆矩阵图")
            print("  - test_report.txt: 详细测试报告")
    else:
        print("❌ 增强版训练流程失败，请检查错误信息")
    print("=" * 80)


if __name__ == "__main__":
    main()