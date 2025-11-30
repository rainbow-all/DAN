#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
详细检查标签处理过程，确认5个类别是否正确处理
"""

import sys
import os
import numpy as np
import pickle

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def _find_seedv_path():
    seedv_path = 'E:\\eeg_dataset\\SEED-V\\EEG_DE_features'
    if os.path.exists(seedv_path):
        return seedv_path
    return None

def check_subject_labels(subject_id, dataset_path=None):
    """检查单个被试的标签处理"""
    if dataset_path is None:
        dataset_path = _find_seedv_path()
        if dataset_path is None:
            raise FileNotFoundError('SEED-V dataset path not found')

    file_path = os.path.join(dataset_path, f'{subject_id}_123.npz')
    if not os.path.exists(file_path):
        raise FileNotFoundError(f'{file_path} not found')

    data_npz = np.load(file_path, allow_pickle=True)
    subject_data = pickle.loads(data_npz['data'])
    subject_label = pickle.loads(data_npz['label'])

    print(f"\n=== 被试{subject_id} 标签详细分析 ===")
    
    original_labels = []
    processed_labels = []
    
    keys = sorted(subject_data.keys())
    for k in keys:
        lab = subject_label[k]
        
        # 记录原始标签
        if isinstance(lab, (list, np.ndarray)):
            original_labels.extend(np.array(lab).flatten())
        else:
            original_labels.append(lab)
        
        # 处理标签（与load_real_seedv_subject相同的逻辑）
        if isinstance(lab, (list, np.ndarray)):
            try:
                label_array = np.array(lab).flatten().astype(int)
                print(f"  Trial {k}: 原始标签范围 {label_array.min()}-{label_array.max()}, 形状 {label_array.shape}")
                
                # SEED-V数据标签已经是0-4，不需要映射
                print(f"  Trial {k}: SEED-V标签已经从0开始，无需映射")
                    
                processed_labels.extend(label_array)
            except Exception as e:
                print(f"  Trial {k}: 处理标签数组失败: {e}")
                label_val = int(lab)
                processed_labels.append(label_val)
        else:
            label_val = int(lab)
            print(f"  Trial {k}: 标量标签 {label_val} -> 无需映射")
            processed_labels.append(label_val)
    
    # 统计原始和处理后的标签
    original_unique = sorted(set(original_labels))
    processed_unique = sorted(set(processed_labels))
    
    print(f"\n原始标签唯一值: {original_unique}")
    print(f"处理后标签唯一值: {processed_unique}")
    
    original_counts = {}
    for label in original_labels:
        original_counts[label] = original_counts.get(label, 0) + 1
    
    processed_counts = {}
    for label in processed_labels:
        processed_counts[label] = processed_counts.get(label, 0) + 1
    
    print(f"原始标签分布: {original_counts}")
    print(f"处理后标签分布: {processed_counts}")
    
    return original_counts, processed_counts

def main():
    print("=" * 60)
    print("SEED-V 标签处理详细检查")
    print("=" * 60)
    
    seedv_path = _find_seedv_path()
    if seedv_path is None:
        print("SEED-V 数据路径未找到")
        return
    
    print(f"数据路径: {seedv_path}")
    
    # 检查前几个被试的标签
    test_subjects = [1, 2, 3, 16]  # 检查几个训练被试和测试被试
    
    all_original_counts = {}
    all_processed_counts = {}
    
    for subject_id in test_subjects:
        try:
            orig_counts, proc_counts = check_subject_labels(subject_id, seedv_path)
            
            # 合并统计
            for label, count in orig_counts.items():
                all_original_counts[label] = all_original_counts.get(label, 0) + count
            for label, count in proc_counts.items():
                all_processed_counts[label] = all_processed_counts.get(label, 0) + count
                
        except Exception as e:
            print(f"被试{subject_id}检查失败: {e}")
    
    print(f"\n" + "=" * 60)
    print("总体标签统计:")
    print(f"所有检查被试的原始标签分布: {all_original_counts}")
    print(f"所有检查被试的处理后标签分布: {all_processed_counts}")
    
    # 检查是否确实有5个类别
    expected_labels = [0, 1, 2, 3, 4]  # 期望的5个类别
    actual_labels = sorted(all_processed_counts.keys())
    
    print(f"\n期望的标签: {expected_labels}")
    print(f"实际存在的标签: {actual_labels}")
    
    missing_labels = set(expected_labels) - set(actual_labels)
    extra_labels = set(actual_labels) - set(expected_labels)
    
    if missing_labels:
        print(f"缺失的标签: {missing_labels}")
    if extra_labels:
        print(f"多余的标签: {extra_labels}")
    
    if len(actual_labels) == 5:
        print("✓ 确认有5个标签类别")
    else:
        print(f"✗ 只有{len(actual_labels)}个标签类别，期望5个")

if __name__ == "__main__":
    main()