#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查原始SEED-V数据的标签分布，不做任何映射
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

def check_original_labels():
    """检查原始标签分布"""
    seedv_path = _find_seedv_path()
    if seedv_path is None:
        print("SEED-V 数据路径未找到")
        return
    
    all_labels = []
    subject_labels = {}
    
    for subject_id in range(1, 17):
        file_path = os.path.join(seedv_path, f'{subject_id}_123.npz')
        if not os.path.exists(file_path):
            print(f"被试{subject_id}文件不存在")
            continue
            
        data_npz = np.load(file_path, allow_pickle=True)
        subject_label = pickle.loads(data_npz['data'])
        labels = pickle.loads(data_npz['label'])
        
        subject_all_labels = []
        
        for k in sorted(labels.keys()):
            lab = labels[k]
            if isinstance(lab, (list, np.ndarray)):
                subject_all_labels.extend(np.array(lab).flatten())
            else:
                subject_all_labels.append(lab)
        
        subject_labels[subject_id] = subject_all_labels
        all_labels.extend(subject_all_labels)
        
        unique_labels = sorted(set(subject_all_labels))
        print(f"被试{subject_id}: 唯一标签 {unique_labels}, 数量 {len(subject_all_labels)}")
    
    # 全局统计
    unique_global = sorted(set(all_labels))
    label_counts = {}
    for label in all_labels:
        label_counts[label] = label_counts.get(label, 0) + 1
    
    print(f"\n全局标签分布:")
    for label in sorted(label_counts.keys()):
        print(f"  标签 {label}: {label_counts[label]} 次")
    
    print(f"\n唯一标签: {unique_global}")
    print(f"标签类别数: {len(unique_global)}")
    
    # 检查标签含义
    emotion_mapping = {
        0: "Disgust", 1: "Fear", 2: "Sad", 3: "Neutral", 4: "Happy"
    }
    
    print(f"\n标签含义:")
    for label in unique_global:
        if isinstance(label, (int, float)) and label in emotion_mapping:
            print(f"  {label} -> {emotion_mapping[label]}")
        else:
            print(f"  {label} -> 未知")

if __name__ == "__main__":
    check_original_labels()