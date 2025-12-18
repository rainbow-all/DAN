#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
构建全局平均超图脚本
用于所有训练数据共享同一个超图
"""

import argparse
import torch
import numpy as np
import sys
import os
import pickle
from real_hypergraph import create_eeg_hypergraph_from_data

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def _find_seedv_path():
    # SEED-V dataset path
    seedv_path = 'E:\\eeg_dataset\\SEED-V\\EEG_DE_features'
    if os.path.exists(seedv_path):
        return seedv_path
    return None

def load_real_seedv_subject(subject_id, dataset_path=None):
    """Load real SEED-V subject NPZ and return X_sub, y_sub"""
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

    # subject_data expected to be dict keyed by trial index
    trials = []
    labels = []
    keys = sorted(subject_data.keys())
    for k in keys:
        trial = subject_data[k]
        lab = subject_label[k]
        # Normalize trial shape to (time_points, 310)
        if isinstance(trial, np.ndarray):
            if trial.ndim == 3:
                # (time, channels, features) -> reshape to (time, channels*features)
                t, c, f = trial.shape
                trial_reshaped = trial.reshape(t, c * f)
            elif trial.ndim == 2:
                # already (time, feat) or (samples, 310)
                trial_reshaped = trial
            else:
                raise ValueError(f'Unsupported trial ndim: {trial.ndim}')
        else:
            raise ValueError('Unexpected trial type')

        # Ensure feature dim is 310
        if trial_reshaped.shape[1] != 310:
            # try transpose if necessary
            trial_reshaped = trial_reshaped.reshape(trial_reshaped.shape[0], -1)

        trials.append(trial_reshaped.astype(np.float32))

        # label may be array or scalar, take last element if array
        if isinstance(lab, (list, np.ndarray)):
            try:
                label_array = np.array(lab).flatten().astype(int)
                # SEED-V数据标签已经是0-4，不需要映射
                labels.append(label_array)
            except Exception:
                label_val = int(lab)
                # SEED-V数据标签已经是0-4，不需要映射
                labels.append(np.array([label_val]))
        else:
            label_val = int(lab)
            # SEED-V数据标签已经是0-4，不需要映射
            labels.append(np.array([label_val]))

    # build arrays: X_sub as (num_trials, time_points, 310)
    X_sub = []
    y_sub = []
    for tr, lb in zip(trials, labels):
        X_sub.append(tr)
        y_sub.append(lb)

    # 保持原始时间长度，不进行统一处理
    X_arr = X_sub  # 保持原始形状 (num_trials, original_time_points, 310)
    y_arr = y_sub  # 保持原始形状 (num_trials, original_time_points)
    
    X_arr = np.array(X_arr, dtype=object)  # 使用object数组支持不同形状
    y_arr = np.array(y_arr, dtype=object)

    return X_arr, y_arr

def build_global_hypergraph(subjects=None, num_hyperedges=25, method='knn', output_path='global_hypergraph.npy'):
    """
    构建全局平均超图
    
    Args:
        subjects: 被试列表，默认使用1-16号被试
        num_hyperedges: 超边数量
        method: 构建方法
        output_path: 输出文件路径
    """
    if subjects is None:
        subjects = list(range(1, 17))  # 1-16号被试
    
    print("=" * 60)
    print("构建全局平均超图")
    print(f"被试: {subjects}")
    print(f"超边数量: {num_hyperedges}")
    print(f"构建方法: {method}")
    print("=" * 60)
    
    # 加载数据路径
    seedv_path = _find_seedv_path()
    if seedv_path is None:
        raise FileNotFoundError('SEED-V 数据路径未找到')
    
    print(f"检测到真实SEED-V数据路径: {seedv_path}")
    
    # 收集所有被试的数据用于构建全局超图
    all_subject_data = []
    
    for subject_id in subjects:
        try:
            X_sub, y_sub = load_real_seedv_subject(subject_id, dataset_path=seedv_path)
            
            # 将被试数据转换为连续数组
            subject_trials = []
            for trial_idx in range(X_sub.shape[0]):
                trial = X_sub[trial_idx]  # (time_points, 310)
                subject_trials.append(trial)
            
            if subject_trials:
                # 合并所有trial的时间点
                subject_continuous = np.concatenate(subject_trials, axis=0)  # (total_time_points, 310)
                all_subject_data.append(subject_continuous)
                print(f"  被试{subject_id}: {subject_continuous.shape}")
                
        except Exception as e:
            print(f"  被试{subject_id}加载失败: {e}")
            continue
    
    if not all_subject_data:
        print("错误：没有成功加载任何数据！")
        return None
    
    # 合并所有被试的数据
    print("\n合并所有被试数据...")
    global_data = np.concatenate(all_subject_data, axis=0)
    print(f"全局数据形状: {global_data.shape}")
    
    # 重塑为图结构格式
    num_nodes = 62  # EEG通道数
    num_bands = 5
    try:
        # 重塑为 (total_samples, num_nodes, num_bands)
        X_nodes = global_data.reshape(-1, num_nodes, num_bands)
        print(f"重塑后数据: {X_nodes.shape}")
        
        # 构建全局超图
        print(f"\n使用{method}方法构建全局超图...")
        H_global = create_eeg_hypergraph_from_data(X_nodes, num_hyperedges=num_hyperedges, method=method)
        
        print(f"全局超图构建完成:")
        print(f"  形状: {H_global.shape}")
        print(f"  非零元素: {H_global.sum():.0f}")
        print(f"  平均每超边节点数: {H_global.sum(axis=0).mean():.1f}")
        print(f"  平均每节点超边数: {H_global.sum(axis=1).mean():.1f}")
        
        # 保存全局超图
        np.save(output_path, H_global)
        print(f"\n全局超图已保存到: {output_path}")
        
        # 验证保存
        H_loaded = np.load(output_path)
        print(f"验证加载: {H_loaded.shape}, 匹配: {np.allclose(H_global, H_loaded)}")
        
        return H_global
        
    except Exception as e:
        print(f"构建全局超图失败: {e}")
        raise

def main():
    parser = argparse.ArgumentParser(description='Build global hypergraph for SEED-V data')
    parser.add_argument('--subjects', type=str, default='1-16', 
                       help='subjects range (e.g., 1-16, 1,3,5, or 1,2,3)')
    parser.add_argument('--num-hyperedges', type=int, default=25, 
                       help='number of hyperedges')
    parser.add_argument('--method', type=str, default='knn', 
                       choices=['knn', 'correlation', 'distance', 'clustering'],
                       help='hypergraph construction method')
    parser.add_argument('--output', type=str, default='global_hypergraph.npy', 
                       help='output file path')
    
    args = parser.parse_args()
    
    # 解析被试列表
    if '-' in args.subjects:
        start, end = map(int, args.subjects.split('-'))
        subjects = list(range(start, end + 1))
    else:
        subjects = [int(s.strip()) for s in args.subjects.split(',')]
    
    # 构建全局超图
    H_global = build_global_hypergraph(
        subjects=subjects,
        num_hyperedges=args.num_hyperedges,
        method=args.method,
        output_path=args.output
    )
    
    if H_global is not None:
        print("\n全局超图构建成功！")
    else:
        print("\n全局超图构建失败！")

if __name__ == "__main__":
    main()