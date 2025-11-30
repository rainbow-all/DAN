#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试quick模式下的标签分布问题
"""

import os
import sys
import numpy as np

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

    import pickle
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

def debug_quick_mode():
    """调试quick模式下的标签分布"""
    dataset_path = _find_seedv_path()
    if dataset_path is None:
        print("SEED-V dataset path not found")
        return
    
    print("调试quick模式下的标签分布...")
    print("=" * 60)
    
    # 检查训练数据采样
    train_subjects = list(range(1, 6))  # 只检查前5个被试
    X_train_list, y_train_list = [], []
    
    print("训练数据采样（quick模式）:")
    for subject_id in train_subjects:
        X_sub, y_sub, _ = load_real_seedv_subject(subject_id, dataset_path)
        
        print(f"\n被试{subject_id}原始数据:")
        print(f"  X形状: {X_sub.shape}, y形状: {y_sub.shape}")
        print(f"  原始标签分布: {np.bincount(y_sub.flatten())}")
        
        # Quick模式采样
        np.random.seed(42 + subject_id)
        n_samples = min(20, X_sub.shape[0])
        sample_indices = np.random.choice(X_sub.shape[0], n_samples, replace=False)
        X_sampled = X_sub[sample_indices]
        y_sampled = y_sub[sample_indices]
        
        print(f"  采样后形状: {X_sampled.shape}, {y_sampled.shape}")
        print(f"  采样后标签分布: {np.bincount(y_sampled.flatten())}")
        
        X_train_list.append(X_sampled)
        y_train_list.append(y_sampled)
    
    # 合并训练数据
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    
    print(f"\n合并后训练数据:")
    print(f"  X形状: {X_train.shape}, y形状: {y_train.shape}")
    print(f"  标签分布: {np.bincount(y_train.flatten())}")
    
    # 检查测试数据采样
    print(f"\n" + "="*40)
    print("测试数据采样（quick模式）:")
    test_subject = 16
    X_test, y_test, _ = load_real_seedv_subject(test_subject, dataset_path)
    
    print(f"测试被试{test_subject}原始数据:")
    print(f"  X形状: {X_test.shape}, y形状: {y_test.shape}")
    print(f"  原始标签分布: {np.bincount(y_test.flatten())}")
    
    # Quick模式测试采样
    np.random.seed(42)
    n_samples = min(30, X_test.shape[0])
    sample_indices = np.random.choice(X_test.shape[0], n_samples, replace=False)
    X_test_sampled = X_test[sample_indices]
    y_test_sampled = y_test[sample_indices]
    
    print(f"  采样后形状: {X_test_sampled.shape}, {y_test_sampled.shape}")
    print(f"  采样后标签分布: {np.bincount(y_test_sampled.flatten())}")
    
    # 检查重塑后的标签分布
    print(f"\n" + "="*40)
    print("重塑后的标签分布:")
    
    # 训练数据重塑
    num_trials, time_points, feat_dim = X_train.shape
    total_train_samples = num_trials * time_points
    
    y_train_expanded = np.repeat(y_train, time_points, axis=0)
    np.random.seed(42)
    random_time_indices = np.random.randint(0, time_points, size=total_train_samples)
    y_train_final = np.array([y_train_expanded[i, random_time_indices[i]] for i in range(total_train_samples)])
    
    shuffle_indices = np.random.permutation(len(y_train_final))
    y_train_final = y_train_final[shuffle_indices]
    
    print(f"训练集最终标签:")
    print(f"  样本数: {len(y_train_final)}")
    print(f"  前20个标签: {y_train_final[:20]}")
    print(f"  标签分布: {np.bincount(y_train_final)}")
    
    # 测试数据重塑
    num_trials_test, time_points_test, feat_dim_test = X_test_sampled.shape
    total_test_samples = num_trials_test * time_points_test
    
    y_test_expanded = np.repeat(y_test_sampled, time_points_test, axis=0)
    np.random.seed(42)
    random_time_indices_test = np.random.randint(0, time_points_test, size=total_test_samples)
    y_test_final = np.array([y_test_expanded[i, random_time_indices_test[i]] for i in range(total_test_samples)])
    
    shuffle_indices_test = np.random.permutation(len(y_test_final))
    y_test_final = y_test_final[shuffle_indices_test]
    
    print(f"测试集最终标签:")
    print(f"  样本数: {len(y_test_final)}")
    print(f"  前20个标签: {y_test_final[:20]}")
    print(f"  标签分布: {np.bincount(y_test_final)}")
    
    # 问题诊断
    print(f"\n" + "="*40)
    print("问题诊断:")
    train_unique = len(np.unique(y_train_final))
    test_unique = len(np.unique(y_test_final))
    
    print(f"训练集类别数: {train_unique}/5")
    print(f"测试集类别数: {test_unique}/5")
    
    if train_unique < 5:
        missing_train = set(range(5)) - set(np.unique(y_train_final))
        print(f"训练集缺失类别: {missing_train}")
    
    if test_unique < 5:
        missing_test = set(range(5)) - set(np.unique(y_test_final))
        print(f"测试集缺失类别: {missing_test}")
    
    # 建议
    print(f"\n改进建议:")
    if train_unique < 5 or test_unique < 5:
        print("1. 增加quick模式的采样数量")
        print("2. 使用分层采样确保每个类别都有代表")
        print("3. 考虑使用完整数据集进行训练")
    else:
        print("✓ 类别分布良好")

if __name__ == "__main__":
    debug_quick_mode()