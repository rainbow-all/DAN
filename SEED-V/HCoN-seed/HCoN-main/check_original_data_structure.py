#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查原始数据的结构，不进行截断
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

def check_original_data_structure():
    """检查原始数据的结构"""
    dataset_path = _find_seedv_path()
    if dataset_path is None:
        print("SEED-V dataset path not found")
        return
    
    print("检查原始数据结构...")
    print("=" * 60)
    
    # 检查几个被试的数据
    for subject_id in [1, 2, 16]:
        print(f"\n被试 {subject_id}:")
        
        file_path = os.path.join(dataset_path, f'{subject_id}_123.npz')
        if not os.path.exists(file_path):
            print(f"  文件不存在: {file_path}")
            continue
        
        data_npz = np.load(file_path, allow_pickle=True)
        subject_data = pickle.loads(data_npz['data'])
        subject_label = pickle.loads(data_npz['label'])
        
        print(f"  trial数量: {len(subject_data)}")
        print(f"  trial keys: {sorted(subject_data.keys())[:10]}...")  # 只显示前10个
        
        # 检查每个trial的形状
        time_lengths = []
        feature_dims = []
        trial_shapes = {}
        
        for k in sorted(subject_data.keys()):
            trial = subject_data[k]
            lab = subject_label[k]
            
            if isinstance(trial, np.ndarray):
                time_lengths.append(trial.shape[0])
                if trial.ndim == 3:
                    feature_dims.append(trial.shape[1] * trial.shape[2])
                    trial_shapes[k] = (trial.shape[0], trial.shape[1], trial.shape[2])
                elif trial.ndim == 2:
                    feature_dims.append(trial.shape[1])
                    trial_shapes[k] = (trial.shape[0], trial.shape[1])
                else:
                    print(f"    Trial {k}: 意外的维度 {trial.ndim}")
            else:
                print(f"    Trial {k}: 不是numpy数组")
        
        print(f"  时间长度范围: {min(time_lengths)} - {max(time_lengths)}")
        print(f"  时间长度分布: {np.bincount(time_lengths)}")
        print(f"  特征维度范围: {min(feature_dims)} - {max(feature_dims)}")
        
        # 显示前几个trial的具体形状
        print(f"  前10个trial的形状:")
        for i, k in enumerate(sorted(subject_data.keys())[:10]):
            print(f"    Trial {k}: {trial_shapes[k]}")
        
        # 检查标签
        print(f"  标签信息:")
        label_lengths = []
        for k in sorted(subject_label.keys()):
            lab = subject_label[k]
            if isinstance(lab, (list, np.ndarray)):
                label_lengths.append(len(np.array(lab).flatten()))
            else:
                label_lengths.append(1)
        
        print(f"    标签长度范围: {min(label_lengths)} - {max(label_lengths)}")
        print(f"    标签长度分布: {np.bincount(label_lengths)}")

if __name__ == "__main__":
    check_original_data_structure()