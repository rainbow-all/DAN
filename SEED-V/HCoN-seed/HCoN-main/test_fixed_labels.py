#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试修复后的标签分布
"""

import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from simple_cross_subject_training import load_real_seedv_subject, _find_seedv_path

def test_fixed_label_distribution():
    """测试修复后的标签分布"""
    dataset_path = _find_seedv_path()
    if dataset_path is None:
        print("SEED-V dataset path not found")
        return
    
    print("测试修复后的标签分布...")
    print("=" * 60)
    
    # 测试训练数据（使用前5个被试作为示例）
    train_subjects = [1, 2, 3, 4, 5]
    X_train_list, y_train_list = [], []
    
    for subject_id in train_subjects:
        try:
            X_sub, y_sub, _ = load_real_seedv_subject(subject_id, dataset_path)
            X_train_list.append(X_sub)
            y_train_list.append(y_sub)
            print(f"被试{subject_id}: {X_sub.shape}, {y_sub.shape}")
        except Exception as e:
            print(f"被试{subject_id}加载失败: {e}")
            continue
    
    # 合并训练数据
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    
    print(f"\n合并后训练数据: X={X_train.shape}, y={y_train.shape}")
    
    # 应用新的标签处理方法
    num_trials, time_points, feat_dim = X_train.shape
    total_train_samples = num_trials * time_points
    
    y_train_expanded = np.repeat(y_train, time_points, axis=0)
    np.random.seed(42)
    random_time_indices = np.random.randint(0, time_points, size=total_train_samples)
    y_train_final = np.array([y_train_expanded[i, random_time_indices[i]] for i in range(total_train_samples)])
    
    print(f"\n修复后训练标签:")
    print(f"  样本数: {len(y_train_final)}")
    print(f"  前20个标签: {y_train_final[:20]}")
    print(f"  标签分布: {np.bincount(y_train_final)}")
    
    # 测试测试数据
    print(f"\n" + "="*40)
    test_subject = 16
    X_test, y_test, _ = load_real_seedv_subject(test_subject, dataset_path)
    
    print(f"测试数据: X={X_test.shape}, y={y_test.shape}")
    
    # 应用新的标签处理方法
    num_trials_test, time_points_test, feat_dim_test = X_test.shape
    total_test_samples = num_trials_test * time_points_test
    
    y_test_expanded = np.repeat(y_test, time_points_test, axis=0)
    np.random.seed(42)
    random_time_indices_test = np.random.randint(0, time_points_test, size=total_test_samples)
    y_test_final = np.array([y_test_expanded[i, random_time_indices_test[i]] for i in range(total_test_samples)])
    
    print(f"\n修复后测试标签:")
    print(f"  样本数: {len(y_test_final)}")
    print(f"  前20个标签: {y_test_final[:20]}")
    print(f"  标签分布: {np.bincount(y_test_final)}")
    
    # 检查随机性
    print(f"\n随机性检查:")
    print(f"  训练集标签是否更随机: 前20个标签中有 {len(np.unique(y_train_final[:20]))} 个不同类别")
    print(f"  测试集标签是否更随机: 前20个标签中有 {len(np.unique(y_test_final[:20]))} 个不同类别")

if __name__ == "__main__":
    test_fixed_label_distribution()