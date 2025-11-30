#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析真实SEED-V数据集结构
"""

import numpy as np
import pickle
import os

def analyze_real_seedv():
    """分析真实SEED-V数据"""
    print("=" * 60)
    print("真实SEED-V数据集结构分析")
    print("=" * 60)
    
    # 检查多个可能的数据路径
    possible_paths = [
        'E:\\\\eeg_dataset\\\\SEED-V\\\\EEG_DE_features',
        '../seed-vii-H',
        '../../seed-vii-H'
    ]
    
    dataset_path = None
    for path in possible_paths:
        if os.path.exists(path):
            dataset_path = path
            break
    
    if not dataset_path:
        print("未找到SEED-V数据集路径")
        return
    
    print(f"使用数据路径: {dataset_path}")
    
    if dataset_path.endswith('EEG_DE_features'):
        # NPZ格式数据
        analyze_npz_format(dataset_path)
    else:
        # 其他格式数据
        analyze_other_format(dataset_path)

def analyze_npz_format(dataset_path):
    """分析NPZ格式的SEED-V数据"""
    files = [f for f in os.listdir(dataset_path) if f.endswith('.npz')]
    files.sort()
    
    print(f"找到 {len(files)} 个NPZ文件")
    
    # 分析第一个文件
    first_file = os.path.join(dataset_path, files[0])
    print(f"\n分析文件: {files[0]}")
    
    data_npz = np.load(first_file, allow_pickle=True)
    subject_data = pickle.loads(data_npz['data'])
    subject_label = pickle.loads(data_npz['label'])
    
    print(f"\n=== 数据结构 ===")
    print(f"数据类型: {type(subject_data)}")
    print(f"标签类型: {type(subject_label)}")
    
    # 分析数据
    if isinstance(subject_data, dict):
        keys = list(subject_data.keys())
        print(f"总共有 {len(keys)} 个trial (键: 0-{len(keys)-1})")
        
        # 分析第一个trial
        first_trial_key = keys[0]
        first_trial_data = subject_data[first_trial_key]
        first_trial_label = subject_label[first_trial_key]
        
        print(f"\n=== 第一个Trial分析 ===")
        print(f"Trial {first_trial_key}:")
        print(f"  数据形状: {first_trial_data.shape}")
        print(f"  标签形状: {first_trial_label.shape}")
        print(f"  标签值: {first_trial_label}")
        
        # 分析数据维度含义
        if len(first_trial_data.shape) == 3:
            print(f"  维度解释: (时间点, EEG通道, 特征维度)")
            print(f"  时间点数: {first_trial_data.shape[0]}")
            print(f"  EEG通道数: {first_trial_data.shape[1]}")
            print(f"  特征维度: {first_trial_data.shape[2]}")
        
        # 分析多个trial
        print(f"\n=== 多个Trial对比 ===")
        for i in range(min(5, len(keys))):
            key = keys[i]
            data = subject_data[key]
            label = subject_label[key]
            print(f"Trial {key:2d}: 形状{data.shape}, 标签={label}")
        
        # 分析标签分布
        all_labels = []
        for key in keys:
            label = subject_label[key]
            if isinstance(label, np.ndarray):
                all_labels.extend(label.flatten())
            else:
                all_labels.append(label)
        
        unique_labels, counts = np.unique(all_labels, return_counts=True)
        print(f"\n=== 标签分布 ===")
        emotion_names = ["Disgust", "Fear", "Sad", "Neutral", "Happy"]
        for label, count in zip(unique_labels, counts):
            if label < len(emotion_names):
                print(f"  {emotion_names[int(label)]} ({label}): {count}")
            else:
                print(f"  未知 ({label}): {count}")
        
        # 分析session结构
        print(f"\n=== Session结构 ===")
        trials_per_session = 15
        num_sessions = len(keys) // trials_per_session
        
        for session in range(num_sessions):
            start_trial = session * trials_per_session
            end_trial = (session + 1) * trials_per_session
            session_labels = [subject_label[i] for i in range(start_trial, end_trial)]
            session_unique = np.unique(session_labels)
            print(f"Session {session}: trials {start_trial}-{end_trial-1}, 情感类别: {session_unique}")

def analyze_other_format(dataset_path):
    """分析其他格式的数据"""
    files = os.listdir(dataset_path)
    print(f"找到文件: {len(files)} 个")
    
    # 分析第一个文件
    if files:
        first_file = os.path.join(dataset_path, files[0])
        print(f"\n分析文件: {first_file}")
        
        try:
            if first_file.endswith('.npz'):
                data = np.load(first_file, allow_pickle=True)
                print(f"NPZ文件键: {list(data.keys())}")
                
                for key in data.keys():
                    item = data[key]
                    if hasattr(item, 'shape'):
                        print(f"  {key}: shape={item.shape}")
                    else:
                        print(f"  {key}: type={type(item)}")
            
            elif first_file.endswith('.mat'):
                import scipy.io as sio
                data = sio.loadmat(first_file)
                print(f"MAT文件键: {list(data.keys())}")
                
                for key in data.keys():
                    if not key.startswith('__'):
                        item = data[key]
                        if hasattr(item, 'shape'):
                            print(f"  {key}: shape={item.shape}")
                        else:
                            print(f"  {key}: type={type(item)}")
        
        except Exception as e:
            print(f"读取文件错误: {e}")

def summarize_seedv_format():
    """总结SEED-V数据格式"""
    print(f"\n{'='*60}")
    print("SEED-V数据集格式总结")
    print(f"{'='*60}")
    
    print("根据分析，真实SEED-V数据格式为:")
    print("1. 每个被试一个NPZ文件")
    print("2. 每个文件包含45个trial (15个trial × 3个session)")
    print("3. 每个trial格式:")
    print("   - 数据: (时间点, 62通道, 特征维度)")
    print("   - 标签: 情感类别 (0-4)")
    print("4. 5类情感: Disgust(0), Fear(1), Sad(2), Neutral(3), Happy(4)")
    print("5. 特征可能是DE (Differential Entropy) 特征")
    
    print("\n与我们模拟数据的对比:")
    print("- 真实数据: (时间点, 62通道, 特征)")
    print("- 模拟数据: (样本数, 62通道, 62特征)")
    print("- 需要调整数据加载逻辑以匹配真实格式")

if __name__ == "__main__":
    analyze_real_seedv()
    summarize_seedv_format()