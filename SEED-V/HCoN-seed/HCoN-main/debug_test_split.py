#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试测试集标签分布问题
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

def load_real_seedv_subject(subject_id, dataset_path=None):
    """Load real SEED-V subject NPZ and return X_sub, y_sub, H (H will be None here)."""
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

        if trial_reshaped.shape[1] != 310:
            trial_reshaped = trial_reshaped.reshape(trial_reshaped.shape[0], -1)

        trials.append(trial_reshaped.astype(np.float32))

        # label may be array or scalar, take last element if array
        if isinstance(lab, (list, np.ndarray)):
            try:
                label_array = np.array(lab).flatten().astype(int)
                # 注意：这里的数据已经在0-4范围内，不需要再减1
                labels.append(label_array)
            except Exception:
                label_val = int(lab)
                labels.append(np.array([label_val]))
        else:
            label_val = int(lab)
            labels.append(np.array([label_val]))

    # build arrays: X_sub as (num_trials, time_points, 310)
    X_sub = []
    y_sub = []
    for tr, lb in zip(trials, labels):
        X_sub.append(tr)
        y_sub.append(lb)

    # convert to arrays with ragged time lengths -> keep as list of trials
    # For compatibility with prepare_batch_data which expects fixed time length per trial,
    # we'll pad/truncate to the minimum time length across trials (safe approach)
    time_lengths = [t.shape[0] for t in X_sub]
    min_t = min(time_lengths)
    X_arr = np.stack([t[:min_t, :] for t in X_sub], axis=0)  # (num_trials, min_t, 310)
    y_arr = np.stack([l[:min_t] if l.shape[0] >= min_t else np.pad(l, (0, min_t - l.shape[0]), mode='edge') for l in y_sub], axis=0)

    return X_arr, y_arr, None

def debug_test_data():
    """调试测试数据的标签分布"""
    dataset_path = _find_seedv_path()
    if dataset_path is None:
        print("SEED-V dataset path not found")
        return
    
    print("调试测试数据标签分布...")
    print("=" * 60)
    
    # 检查测试被试（16号）
    test_subject = 16
    print(f"测试被试: {test_subject}")
    
    X_test, y_test, _ = load_real_seedv_subject(test_subject, dataset_path)
    
    print(f"原始测试数据: X={X_test.shape}, y={y_test.shape}")
    print(f"原始标签形状: {y_test.shape}")
    print(f"原始标签前5个时间步的前5个trial:")
    for i in range(min(5, y_test.shape[0])):
        print(f"  Trial {i}: {y_test[i, :5]}")
    
    # 检查重塑过程
    num_trials, time_points, feat_dim = X_test.shape
    total_test_samples = num_trials * time_points
    
    print(f"\n重塑信息:")
    print(f"  num_trials: {num_trials}")
    print(f"  time_points: {time_points}")
    print(f"  total_test_samples: {total_test_samples}")
    
    # 扩展测试标签
    y_test_expanded = np.repeat(y_test, time_points, axis=0)  # (total_samples, time_points)
    y_test_final = y_test_expanded[:, -1]  # 取每个时间点的最后标签 (total_samples,)
    
    print(f"\n扩展后标签:")
    print(f"  y_test_expanded shape: {y_test_expanded.shape}")
    print(f"  y_test_final shape: {y_test_final.shape}")
    print(f"  y_test_final 前20个: {y_test_final[:20]}")
    print(f"  y_test_final 分布: {np.bincount(y_test_final)}")
    
    # 检查是否所有时间点的标签都相同
    unique_labels_per_trial = []
    for i in range(num_trials):
        unique_labels = np.unique(y_test[i, :])
        unique_labels_per_trial.append(unique_labels)
        if i < 5:  # 只显示前5个trial
            print(f"  Trial {i} 唯一标签: {unique_labels}")
    
    # 统计每个trial的标签变化情况
    changing_trials = 0
    for i, unique_labels in enumerate(unique_labels_per_trial):
        if len(unique_labels) > 1:
            changing_trials += 1
    
    print(f"\n标签变化统计:")
    print(f"  标签有变化的trial数: {changing_trials}/{num_trials}")
    print(f"  标签固定的trial数: {num_trials - changing_trials}/{num_trials}")
    
    if changing_trials == 0:
        print("  ⚠️  所有trial的标签在时间维度上都是固定的！这可能导致测试集标签分布不随机。")
    
    # 建议改进方案
    print(f"\n改进建议:")
    print("1. 可以考虑从每个trial中随机采样时间点，而不是总是取最后一个")
    print("2. 或者使用所有时间点的标签进行更全面的评估")
    print("3. 检查数据预处理是否正确处理了时间维度的标签变化")

if __name__ == "__main__":
    debug_test_data()