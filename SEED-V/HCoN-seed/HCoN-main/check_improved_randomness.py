#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查改进后的随机性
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

def check_improved_randomness():
    """检查改进后的随机性"""
    dataset_path = _find_seedv_path()
    if dataset_path is None:
        print("SEED-V dataset path not found")
        return
    
    print("检查改进后的随机性...")
    print("=" * 60)
    
    # 训练被试
    train_subjects = [1, 2]  # 只检查前2个被试
    X_train_list, y_train_list = [], []
    
    for subject_id in train_subjects:
        X_sub, y_sub, _ = load_real_seedv_subject(subject_id, dataset_path)
        X_train_list.append(X_sub)
        y_train_list.append(y_sub)
        print(f"被试{subject_id}: X={X_sub.shape}, y={y_sub.shape}")
    
    # 合并训练数据
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    
    # 重塑数据
    num_nodes = 62
    num_bands = 5
    num_trials, time_points, feat_dim = X_train.shape
    total_train_samples = num_trials * time_points
    
    X_train_reshaped = X_train.reshape(total_train_samples, feat_dim)
    X_train_nodes = X_train_reshaped.reshape(-1, num_nodes, num_bands)
    
    # 改进的标签处理方法（包含随机打乱）
    y_train_expanded = np.repeat(y_train, time_points, axis=0)
    np.random.seed(42)
    random_time_indices = np.random.randint(0, time_points, size=total_train_samples)
    y_train_final = np.array([y_train_expanded[i, random_time_indices[i]] for i in range(total_train_samples)])
    
    # 额外随机打乱所有样本的顺序
    shuffle_indices = np.random.permutation(len(y_train_final))
    y_train_final = y_train_final[shuffle_indices]
    X_train_nodes = X_train_nodes[shuffle_indices]
    
    print(f"\n改进后的训练数据:")
    print(f"  样本数: {len(y_train_final)}")
    print(f"  前20个标签: {y_train_final[:20]}")
    print(f"  前20个标签中的类别数: {len(np.unique(y_train_final[:20]))}")
    print(f"  标签分布: {np.bincount(y_train_final)}")
    
    # 测试数据
    print(f"\n" + "="*40)
    test_subject = 16
    X_test, y_test, _ = load_real_seedv_subject(test_subject, dataset_path)
    
    # 重塑测试数据
    num_trials_test, time_points_test, feat_dim_test = X_test.shape
    total_test_samples = num_trials_test * time_points_test
    
    X_test_reshaped = X_test.reshape(total_test_samples, feat_dim_test)
    X_test_nodes = X_test_reshaped.reshape(-1, num_nodes, num_bands)
    
    # 改进的测试标签处理（包含随机打乱）
    y_test_expanded = np.repeat(y_test, time_points_test, axis=0)
    np.random.seed(42)
    random_time_indices_test = np.random.randint(0, time_points_test, size=total_test_samples)
    y_test_final = np.array([y_test_expanded[i, random_time_indices_test[i]] for i in range(total_test_samples)])
    
    # 额外随机打乱所有样本的顺序
    shuffle_indices_test = np.random.permutation(len(y_test_final))
    y_test_final = y_test_final[shuffle_indices_test]
    X_test_nodes = X_test_nodes[shuffle_indices_test]
    
    print(f"改进后的测试数据:")
    print(f"  样本数: {len(y_test_final)}")
    print(f"  前20个标签: {y_test_final[:20]}")
    print(f"  前20个标签中的类别数: {len(np.unique(y_test_final[:20]))}")
    print(f"  标签分布: {np.bincount(y_test_final)}")
    
    # 随机性评估
    print(f"\n随机性评估:")
    print(f"  训练集前20个标签类别数: {len(np.unique(y_train_final[:20]))} / 5")
    print(f"  测试集前20个标签类别数: {len(np.unique(y_test_final[:20]))} / 5")
    print(f"  训练集前50个标签类别数: {len(np.unique(y_train_final[:50]))} / 5")
    print(f"  测试集前50个标签类别数: {len(np.unique(y_test_final[:50]))} / 5")
    
    # 计算连续相同标签的最大长度
    def max_consecutive_same(labels):
        max_len = 1
        current_len = 1
        for i in range(1, len(labels)):
            if labels[i] == labels[i-1]:
                current_len += 1
                max_len = max(max_len, current_len)
            else:
                current_len = 1
        return max_len
    
    print(f"  训练集最大连续相同标签长度: {max_consecutive_same(y_train_final[:50])}")
    print(f"  测试集最大连续相同标签长度: {max_consecutive_same(y_test_final[:50])}")

if __name__ == "__main__":
    check_improved_randomness()