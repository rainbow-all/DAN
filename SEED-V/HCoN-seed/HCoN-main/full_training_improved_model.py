#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整的跨被试迁移学习训练 - 使用改进的HCoN模型 (Transformer+CNN)
15个被试训练，1个被试测试
支持 CLI 参数：--epochs, --batch-size, --quick, --use-domain-adaptation
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import sys
import os
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model_with_adaptation import HCoN_With_Adaptation
from real_hypergraph import create_eeg_hypergraph_from_data
import pickle


def _find_seedv_path():
    # SEED-V dataset path
    seedv_path = 'E:\\eeg_dataset\\SEED-V\\EEG_DE_features'
    if os.path.exists(seedv_path):
        return seedv_path
    return None


def load_real_seedv_subject(subject_id, dataset_path=None):
    """Load real SEED-V subject NPZ and return X_sub, y_sub, H (H will be None here).

    Returns:
        X_sub: numpy array (num_trials, time_points, 310)
        y_sub: numpy array (num_trials, time_points) or (num_trials,)
        H: None (constructed later from train set)
    """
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
                labels.append(np.array(lab).flatten().astype(int))
            except Exception:
                labels.append(np.array([int(lab)]))
        else:
            labels.append(np.array([int(lab)]))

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


def full_training_improved_model(epochs=30, batch_size=8, quick=False, use_domain_adaptation=True):
    """使用改进模型的完整跨被试迁移学习训练

    Args:
        epochs (int): 训练轮数
        batch_size (int): 批次大小
        quick (bool): 如果为 True，则只使用每个被试前 10 个样本（用于快速调试）
        use_domain_adaptation (bool): 是否启用域适应模块

    Returns:
        model: 训练后的模型
        test_accuracy (float): 测试集准确率（百分比）或 0
    """
    print("=" * 60)
    print("SEED-V 改进模型跨被试迁移学习训练")
    print("使用Transformer+CNN替代LSTM")
    print("15个被试训练，1个被试测试")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    # 情感类别
    emotions = ["Disgust", "Fear", "Sad", "Neutral", "Happy"]
    print(f"情感类别: {emotions}")

    # 被试分配 - 使用15个源域被试训练，1个被试测试
    train_subjects = list(range(1, 16))  # 1-15号被试用于训练
    test_subject = 16  # 16号被试用于测试

    print(f"训练被试: {train_subjects}")
    print(f"测试被试: {test_subject}")

    # 加载训练数据
    print("\n加载训练数据...")
    X_train_list, y_train_list = [], []

    seedv_path = _find_seedv_path()
    if seedv_path is None:
        raise FileNotFoundError('SEED-V 数据路径未找到，请把数据放到预期位置或修改 _find_seedv_path 函数以指向数据目录')
    print(f"检测到真实SEED-V数据路径: {seedv_path}，将使用真实数据进行训练")

    for subject_id in train_subjects:
        try:
            X_sub, y_sub, _ = load_real_seedv_subject(subject_id, dataset_path=seedv_path)

            if quick:
                X_train_list.append(X_sub[:10])
                y_train_list.append(y_sub[:10])
                print(f"  被试{subject_id}: {X_sub[:10].shape}, {y_sub[:10].shape}")
            else:
                X_train_list.append(X_sub)
                y_train_list.append(y_sub)
                print(f"  被试{subject_id}: {X_sub.shape}, {y_sub.shape}")
        except Exception as e:
            print(f"  被试{subject_id}加载失败: {e}")
            continue

    if not X_train_list:
        print("错误：没有成功加载任何训练数据！")
        return None, 0

    # 合并训练数据
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)

    print(f"\n总训练数据: X={X_train.shape}, y={y_train.shape}")

    # 将45*18*310重塑为810*62*5格式
    num_nodes = 62
    num_bands = 5
    try:
        # 重塑为 (num_trials * time_points, num_nodes, num_bands)
        num_trials, time_points, feat_dim = X_train.shape
        X_train_reshaped = X_train.reshape(num_trials * time_points, feat_dim)  # (810, 310)
        X_train_nodes = X_train_reshaped.reshape(-1, num_nodes, num_bands)      # (810, 62, 5)
        print(f"重塑后训练数据: {X_train_nodes.shape}")
        
        # 对应的标签也需要扩展到每个时间点
        y_train_expanded = np.repeat(y_train, time_points, axis=0)  # (810, time_points)
        y_train_final = y_train_expanded[:, -1]  # 取每个时间点的最后标签 (810,)
        
    except Exception as e:
        print(f"数据重塑失败: {e}")
        return None, 0

    # 加载测试数据
    print("\n加载测试数据...")
    try:
        X_test, y_test, _ = load_real_seedv_subject(test_subject, dataset_path=seedv_path)
        if quick:
            X_test = X_test[:5]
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
        return None, 0

    # 创建超图
    print("\n创建超图...")
    try:
        H_train = create_eeg_hypergraph_from_data(X_train_nodes, k=3)
        print("训练超图创建成功")
    except Exception as e:
        print(f"超图创建失败: {e}")
        return None, 0

    # 创建改进的模型
    print("\n创建改进的HCoN模型...")
    model = HCoN_With_Adaptation(
        input_feat_x_dim=num_nodes,
        input_feat_y_dim=num_bands,
        dim_l1=128,
        nclass=5,
        fc_out_dim=64,
        num_domains=2,
        use_domain_adaptation=use_domain_adaptation,
        adaptation_type='dann' if use_domain_adaptation else None
    ).to(device)

    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

    # 训练设置
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    # 训练历史记录
    train_losses = []
    train_accuracies = []

    print(f"\n开始训练 ({epochs} epochs, batch_size={batch_size})...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        # 批量训练
        indices = np.random.permutation(len(X_train_nodes))
        for i in range(0, len(X_train_nodes), batch_size):
            batch_indices = indices[i:i+batch_size]
            if len(batch_indices) < 2:
                continue

            batch_X = X_train_nodes[batch_indices]
            batch_y = y_train_final[batch_indices]

            # 准备数据
            batch_X_tensor = torch.FloatTensor(batch_X).to(device)
            batch_y_tensor = torch.LongTensor(batch_y).to(device)

            try:
                outputs, domain_loss, _ = model(
                    H_train[0].to(device), H_train[1].to(device), H_train[2].to(device),
                    batch_X_tensor,
                    H_train[3].to(device), H_train[4].to(device), H_train[5].to(device),
                    batch_X_tensor,
                    domain_id=0
                )

                loss = criterion(outputs, batch_y_tensor)
                if use_domain_adaptation:
                    loss += 0.1 * domain_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y_tensor.size(0)
                correct += (predicted == batch_y_tensor).sum().item()

            except Exception as e:
                print(f"  批次训练错误: {e}")
                continue

        epoch_loss = total_loss / max(1, len(indices) // batch_size)
        epoch_accuracy = 100 * correct / total if total > 0 else 0
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_accuracy)

        print(f"Epoch {epoch+1:2d}: Loss={epoch_loss:.4f}, Accuracy={epoch_accuracy:.2f}%")

        # 学习率调度
        scheduler.step(epoch_accuracy)

    # 测试
    print("\n测试模型...")
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for i in range(0, len(X_test_nodes), batch_size):
            batch_X = X_test_nodes[i:i+batch_size]
            batch_y = y_test_final[i:i+batch_size]

            if len(batch_X) < 1:
                continue

            batch_X_tensor = torch.FloatTensor(batch_X).to(device)
            batch_y_tensor = torch.LongTensor(batch_y).to(device)

            try:
                outputs, _, _ = model(
                    H_train[0].to(device), H_train[1].to(device), H_train[2].to(device),
                    batch_X_tensor,
                    H_train[3].to(device), H_train[4].to(device), H_train[5].to(device),
                    batch_X_tensor,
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

        # 绘制混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=emotions, yticklabels=emotions)
        plt.title('改进模型 - 混淆矩阵')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        plt.tight_layout()
        plt.savefig('improved_model_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 绘制训练曲线
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(train_losses)
        plt.title('训练损失')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        
        plt.subplot(1, 2, 2)
        plt.plot(train_accuracies)
        plt.title('训练准确率')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        
        plt.tight_layout()
        plt.savefig('improved_model_training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()

        print("✅ 可视化结果已保存")

        return model, test_accuracy
    else:
        print("\n没有有效的测试结果")
        return model, 0


def main():
    parser = argparse.ArgumentParser(description='改进的HCoN模型完整训练')
    parser.add_argument('--epochs', type=int, default=30, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=8, help='批次大小')
    parser.add_argument('--quick', action='store_true', help='快速模式（使用少量数据）')
    parser.add_argument('--no-domain-adaptation', action='store_true', help='禁用域适应')
    
    args = parser.parse_args()
    
    use_domain_adaptation = not args.no_domain_adaptation
    
    model, accuracy = full_training_improved_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        quick=args.quick,
        use_domain_adaptation=use_domain_adaptation
    )
    
    print(f"\n最终测试准确率: {accuracy:.2f}%")
    
    if model is not None:
        torch.save(model.state_dict(), 'improved_hcon_model.pth')
        print("模型已保存到 improved_hcon_model.pth")


if __name__ == "__main__":
    main()