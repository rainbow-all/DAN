#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试改进的HCoN模型 - 使用Transformer+CNN替代LSTM
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model_with_adaptation import HCoN_With_Adaptation
from real_hypergraph import create_eeg_hypergraph_from_data
from utils_adaptation import prepare_batch_data
import pickle

def _find_seedv_path():
    # SEED-V dataset path
    seedv_path = 'E:\\eeg_dataset\\SEED-V\\EEG_DE_features'
    if os.path.exists(seedv_path):
        return seedv_path
    return None

def load_real_seedv_subject(subject_id, dataset_path=None):
    """Load real SEED-V subject NPZ and return X_sub, y_sub, H"""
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

        if isinstance(lab, (list, np.ndarray)):
            try:
                labels.append(np.array(lab).flatten().astype(int))
            except Exception:
                labels.append(np.array([int(lab)]))
        else:
            labels.append(np.array([int(lab)]))

    X_sub = []
    y_sub = []
    for tr, lb in zip(trials, labels):
        X_sub.append(tr)
        y_sub.append(lb)

    time_lengths = [t.shape[0] for t in X_sub]
    min_t = min(time_lengths)
    X_arr = np.stack([t[:min_t, :] for t in X_sub], axis=0)
    y_arr = np.stack([l[:min_t] if l.shape[0] >= min_t else np.pad(l, (0, min_t - l.shape[0]), mode='edge') for l in y_sub], axis=0)

    return X_arr, y_arr, None

def quick_test_improved_model():
    """快速测试改进的模型"""
    print("=" * 60)
    print("快速测试改进的HCoN模型 (Transformer+CNN)")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    emotions = ["Disgust", "Fear", "Sad", "Neutral", "Happy"]
    print(f"情感类别: {emotions}")

    # 使用少量被试进行快速测试
    train_subjects = [1, 2, 3]  # 3个被试用于训练
    test_subject = 4  # 1个被试用于测试

    print(f"训练被试: {train_subjects}")
    print(f"测试被试: {test_subject}")

    # 加载数据
    seedv_path = _find_seedv_path()
    if seedv_path is None:
        print("错误：找不到SEED-V数据路径")
        return

    print("\n加载训练数据...")
    X_train_list, y_train_list = [], []

    for subject_id in train_subjects:
        try:
            X_sub, y_sub, _ = load_real_seedv_subject(subject_id, dataset_path=seedv_path)
            X_train_list.append(X_sub[:5])  # 只使用前5个样本
            y_train_list.append(y_sub[:5])
            print(f"  被试{subject_id}: {X_sub[:5].shape}, {y_sub[:5].shape}")
        except Exception as e:
            print(f"  被试{subject_id}加载失败: {e}")
            continue

    if not X_train_list:
        print("错误：没有成功加载任何训练数据！")
        return

    # 合并训练数据
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    print(f"\n总训练数据: X={X_train.shape}, y={y_train.shape}")

    # 重塑数据为810*62*5格式
    num_nodes = 62
    num_bands = 5
    num_trials, time_points, feat_dim = X_train.shape
    X_train_reshaped = X_train.reshape(num_trials * time_points, feat_dim)
    X_train_nodes = X_train_reshaped.reshape(-1, num_nodes, num_bands)
    print(f"重塑后训练数据: {X_train_nodes.shape}")

    y_train_expanded = np.repeat(y_train, time_points, axis=0)
    y_train_final = y_train_expanded[:, -1]

    # 加载测试数据
    print("\n加载测试数据...")
    try:
        X_test, y_test, _ = load_real_seedv_subject(test_subject, dataset_path=seedv_path)
        X_test = X_test[:5]  # 只使用前5个样本
        y_test = y_test[:5]
        print(f"测试数据: {X_test.shape}, {y_test.shape}")

        # 重塑测试数据
        num_trials_test, time_points_test, feat_dim_test = X_test.shape
        X_test_reshaped = X_test.reshape(num_trials_test * time_points_test, feat_dim_test)
        X_test_nodes = X_test_reshaped.reshape(-1, num_nodes, num_bands)
        print(f"重塑后测试数据: {X_test_nodes.shape}")

        y_test_expanded = np.repeat(y_test, time_points_test, axis=0)
        y_test_final = y_test_expanded[:, -1]

    except Exception as e:
        print(f"测试数据加载失败: {e}")
        return

    # 创建超图
    print("\n创建超图...")
    try:
        H_train = create_eeg_hypergraph_from_data(X_train_nodes, num_hyperedges=62, method='knn')
        H_test = create_eeg_hypergraph_from_data(X_test_nodes, num_hyperedges=62, method='knn')
        print("超图创建成功")
    except Exception as e:
        print(f"超图创建失败: {e}")
        return

    # 创建改进的模型
    print("\n创建改进的HCoN模型...")
    model = HCoN_With_Adaptation(
        input_feat_x_dim=num_bands,   # 5个频带特征
        input_feat_y_dim=num_nodes,   # 62个节点/通道
        dim_l1=128,
        nclass=5,
        fc_out_dim=64,
        num_domains=2,
        use_domain_adaptation=True,
        adaptation_type='dann'
    ).to(device)

    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

    # 训练设置
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # 快速训练
    print("\n开始快速训练...")
    model.train()
    for epoch in range(3):  # 只训练3个epoch
        total_loss = 0
        correct = 0
        total = 0

        for i in range(0, len(X_train_nodes), 4):  # 小批次
            batch_X = X_train_nodes[i:i+4]
            batch_y = y_train_final[i:i+4]
            
            if len(batch_X) < 2:
                continue

            # 准备数据
            batch_X_tensor = torch.FloatTensor(batch_X).to(device)
            batch_y_tensor = torch.LongTensor(batch_y).to(device)

            try:
                # 准备超图数据
                hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y = prepare_batch_data(
                    batch_X, H_train, device
                )
                
                outputs, domain_loss, _ = model(
                    hx1, hx2, hx3, X_tensor,
                    hy1, hy2, hy3, Y,
                    domain_id=0
                )

                loss = criterion(outputs, batch_y_tensor) + 0.1 * domain_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y_tensor.size(0)
                correct += (predicted == batch_y_tensor).sum().item()

            except Exception as e:
                print(f"  批次训练错误: {e}")
                continue

        accuracy = 100 * correct / total if total > 0 else 0
        print(f"Epoch {epoch+1}: Loss={total_loss:.4f}, Accuracy={accuracy:.2f}%")

    # 测试
    print("\n测试模型...")
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for i in range(0, len(X_test_nodes), 4):
            batch_X = X_test_nodes[i:i+4]
            batch_y = y_test_final[i:i+4]
            
            if len(batch_X) < 1:
                continue

            batch_X_tensor = torch.FloatTensor(batch_X).to(device)
            batch_y_tensor = torch.LongTensor(batch_y).to(device)

            try:
                # 准备超图数据
                hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y = prepare_batch_data(
                    batch_X, H_test, device
                )
                
                outputs, _, _ = model(
                    hx1, hx2, hx3, X_tensor,
                    hy1, hy2, hy3, Y,
                    domain_id=1
                )

                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y_tensor.cpu().numpy())

            except Exception as e:
                print(f"  批次测试错误: {e}")
                continue

    # 计算测试准确率
    if all_labels and all_preds:
        test_accuracy = accuracy_score(all_labels, all_preds) * 100
        print(f"\n测试准确率: {test_accuracy:.2f}%")
        print("\n分类报告:")
        print(classification_report(all_labels, all_preds, target_names=emotions, zero_division=0))
    else:
        print("\n没有有效的测试结果")

    print("\n✅ 改进模型快速测试完成！")

if __name__ == "__main__":
    quick_test_improved_model()