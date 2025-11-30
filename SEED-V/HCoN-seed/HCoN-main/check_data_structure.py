#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查真实SEED-V数据的结构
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

def check_subject_data_structure(subject_id):
    """检查单个被试的数据结构"""
    dataset_path = _find_seedv_path()
    if dataset_path is None:
        print("SEED-V dataset path not found")
        return
    
    file_path = os.path.join(dataset_path, f'{subject_id}_123.npz')
    if not os.path.exists(file_path):
        print(f'{file_path} not found')
        return
    
    data_npz = np.load(file_path, allow_pickle=True)
    subject_data = pickle.loads(data_npz['data'])
    subject_label = pickle.loads(data_npz['label'])
    
    print(f"\n被试 {subject_id}:")
    print(f"  数据键数量: {len(subject_data)}")
    print(f"  标签键数量: {len(subject_label)}")
    
    # 检查前几个trial的结构
    keys = sorted(subject_data.keys())[:5]
    for k in keys:
        trial = subject_data[k]
        lab = subject_label[k]
        
        print(f"  Trial {k}:")
        print(f"    数据形状: {trial.shape} (类型: {type(trial)})")
        print(f"    标签: {lab} (类型: {type(lab)})")
        
        if isinstance(trial, np.ndarray):
            print(f"    数据维度: {trial.ndim}")
            if trial.ndim == 3:
                t, c, f = trial.shape
                print(f"    时间点: {t}, 通道: {c}, 特征: {f}")
                print(f"    重塑后: ({t}, {c*f})")
            elif trial.ndim == 2:
                print(f"    形状已经是: {trial.shape}")
        
        if isinstance(lab, (list, np.ndarray)):
            label_array = np.array(lab).flatten()
            print(f"    标签数组: {label_array} (长度: {len(label_array)})")
            print(f"    标签范围: {label_array.min()}-{label_array.max()}")
        else:
            print(f"    标签值: {lab}")
    
    # 检查所有trial的时间点长度
    time_lengths = []
    for k in sorted(subject_data.keys()):
        trial = subject_data[k]
        if isinstance(trial, np.ndarray):
            if trial.ndim == 3:
                time_lengths.append(trial.shape[0])
            elif trial.ndim == 2:
                time_lengths.append(trial.shape[0])
    
    if time_lengths:
        print(f"  所有trial时间点长度: {time_lengths}")
        print(f"  最小时间点: {min(time_lengths)}")
        print(f"  最大时间点: {max(time_lengths)}")
        print(f"  平均时间点: {np.mean(time_lengths):.1f}")

def check_all_subjects_structure():
    """检查所有被试的数据结构"""
    dataset_path = _find_seedv_path()
    if dataset_path is None:
        print("SEED-V dataset path not found")
        return
    
    print("检查SEED-V数据结构...")
    print("=" * 60)
    
    # 检查几个代表性的被试
    for subject_id in [1, 2, 16]:  # 检查训练和测试被试
        check_subject_data_structure(subject_id)
    
    print("\n" + "=" * 60)
    print("总结:")
    print("需要确认:")
    print("1. 每个被试有多少个trial？")
    print("2. 每个trial有多少个时间点？")
    print("3. 数据的最终维度是什么？")
    print("4. 为什么之前显示的是45*18，现在看到的是其他数字？")

if __name__ == "__main__":
    check_all_subjects_structure()