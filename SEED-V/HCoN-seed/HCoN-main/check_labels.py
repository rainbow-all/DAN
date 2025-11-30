#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查SEED-V数据集的实际标签分布
"""

import os
import sys
import numpy as np
import pickle

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def _find_seedv_path():
    # SEED-V dataset path
    seedv_path = 'E:\\eeg_dataset\\SEED-V\\EEG_DE_features'
    if os.path.exists(seedv_path):
        return seedv_path
    return None

def load_subject_labels(subject_id, dataset_path):
    """加载单个被试的标签数据"""
    file_path = os.path.join(dataset_path, f'{subject_id}_123.npz')
    if not os.path.exists(file_path):
        return None
    
    data_npz = np.load(file_path, allow_pickle=True)
    subject_label = pickle.loads(data_npz['label'])
    
    labels = []
    keys = sorted(subject_label.keys())
    for k in keys:
        lab = subject_label[k]
        if isinstance(lab, (list, np.ndarray)):
            label_array = np.array(lab).flatten().astype(int)
            labels.extend(label_array.tolist())
        else:
            labels.append(int(lab))
    
    return labels

def check_all_subjects_labels():
    """检查所有被试的标签分布"""
    dataset_path = _find_seedv_path()
    if dataset_path is None:
        print("SEED-V dataset path not found")
        return
    
    print("检查SEED-V数据集标签分布...")
    print(f"数据路径: {dataset_path}")
    print("=" * 60)
    
    all_labels = []
    subject_stats = {}
    
    for subject_id in range(1, 17):  # 检查1-16号被试
        labels = load_subject_labels(subject_id, dataset_path)
        if labels is not None:
            unique_labels = sorted(set(labels))
            label_counts = {}
            for label in unique_labels:
                label_counts[label] = labels.count(label)
            
            subject_stats[subject_id] = {
                'total': len(labels),
                'unique_labels': unique_labels,
                'counts': label_counts
            }
            
            all_labels.extend(labels)
            
            print(f"被试 {subject_id:2d}: 总样本 {len(labels):3d}, 标签范围 {min(unique_labels)}-{max(unique_labels)}, 分布 {label_counts}")
    
    print("=" * 60)
    print(f"所有被试总标签分布:")
    overall_unique = sorted(set(all_labels))
    overall_counts = {}
    for label in overall_unique:
        overall_counts[label] = all_labels.count(label)
    print(f"总样本数: {len(all_labels)}")
    print(f"标签范围: {min(overall_unique)}-{max(overall_unique)}")
    print(f"标签分布: {overall_counts}")
    print(f"类别数: {len(overall_unique)}")
    
    # 检查是否有缺失的类别
    expected_labels = list(range(1, 6))  # 期望的1-5类别
    missing_labels = [label for label in expected_labels if label not in overall_unique]
    if missing_labels:
        print(f"缺失的类别: {missing_labels}")
    else:
        print("所有1-5类别都存在")

if __name__ == "__main__":
    check_all_subjects_labels()