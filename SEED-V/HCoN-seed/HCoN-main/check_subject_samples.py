#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查每个被试的样本数量和时间长度分布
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

def load_subject_info(subject_id, dataset_path=None):
    """加载被试信息并返回详细统计"""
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

    trials = []
    labels = []
    time_lengths = []
    
    keys = sorted(subject_data.keys())
    for k in keys:
        trial = subject_data[k]
        lab = subject_label[k]
        
        # Normalize trial shape to (time_points, 310)
        if isinstance(trial, np.ndarray):
            if trial.ndim == 3:
                t, c, f = trial.shape
                trial_reshaped = trial.reshape(t, c * f)
            elif trial.ndim == 2:
                trial_reshaped = trial
            else:
                raise ValueError(f'Unsupported trial ndim: {trial.ndim}')
        else:
            raise ValueError('Unexpected trial type')

        # Ensure feature dim is 310
        if trial_reshaped.shape[1] != 310:
            trial_reshaped = trial_reshaped.reshape(trial_reshaped.shape[0], -1)

        trials.append(trial_reshaped.astype(np.float32))
        time_lengths.append(trial_reshaped.shape[0])
        
        # 处理标签
        if isinstance(lab, (list, np.ndarray)):
            try:
                label_array = np.array(lab).flatten().astype(int)
                if label_array.min() >= 1:
                    label_array = label_array - 1
                labels.append(label_array)
            except Exception:
                label_val = int(lab)
                if label_val >= 1:
                    label_val = label_val - 1
                labels.append(np.array([label_val]))
        else:
            label_val = int(lab)
            if label_val >= 1:
                label_val = label_val - 1
            labels.append(np.array([label_val]))

    return {
        'subject_id': subject_id,
        'num_trials': len(trials),
        'time_lengths': time_lengths,
        'min_time': min(time_lengths),
        'max_time': max(time_lengths),
        'median_time': int(np.median(time_lengths)),
        'total_time_points': sum(time_lengths),
        'labels': labels
    }

def main():
    print("=" * 60)
    print("SEED-V 被试样本数量统计")
    print("=" * 60)
    
    seedv_path = _find_seedv_path()
    if seedv_path is None:
        print("SEED-V 数据路径未找到")
        return
    
    print(f"数据路径: {seedv_path}")
    
    all_subjects = list(range(1, 17))  # 1-16号被试
    total_trials = 0
    total_time_points = 0
    all_time_lengths = []
    
    for subject_id in all_subjects:
        try:
            info = load_subject_info(subject_id, seedv_path)
            
            print(f"\n被试{subject_id}:")
            print(f"  试验数量: {info['num_trials']}")
            print(f"  时间长度范围: {info['min_time']}-{info['max_time']}")
            print(f"  时间长度中位数: {info['median_time']}")
            print(f"  总时间点数: {info['total_time_points']}")
            print(f"  时间长度分布: {info['time_lengths']}")
            
            # 统计标签分布
            all_labels = []
            for label_array in info['labels']:
                all_labels.extend(label_array.flatten())
            label_counts = np.bincount(all_labels)
            print(f"  标签分布: {dict(enumerate(label_counts))}")
            
            total_trials += info['num_trials']
            total_time_points += info['total_time_points']
            all_time_lengths.extend(info['time_lengths'])
            
        except Exception as e:
            print(f"被试{subject_id}加载失败: {e}")
    
    print(f"\n" + "=" * 60)
    print("总体统计:")
    print(f"  总试验数: {total_trials}")
    print(f"  总时间点数: {total_time_points}")
    print(f"  全局时间长度范围: {min(all_time_lengths)}-{max(all_time_lengths)}")
    print(f"  全局时间长度中位数: {int(np.median(all_time_lengths))}")
    print(f"  平均每个被试时间点数: {total_time_points // 16}")
    
    print(f"\n数据扩展说明:")
    print(f"  - 每个trial的每个时间点都作为独立样本")
    print(f"  - 训练集(15个被试)总样本数: 约{total_time_points - (all_time_lengths[-1] if all_time_lengths else 0)}")
    print(f"  - 测试集(1个被试)样本数: 约{all_time_lengths[-1] if all_time_lengths else 0}")

if __name__ == "__main__":
    main()