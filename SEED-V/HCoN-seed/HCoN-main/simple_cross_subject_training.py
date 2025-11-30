#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的跨被试迁移学习训练 - 使用KNN超图构建
15个被试训练，1个被试测试
支持 CLI 参数：--epochs, --batch-size, --quick, --use-domain-adaptation

默认行为：full run（quick=False），即使用每个被试的全部样本进行训练。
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

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model_with_adaptation import HCoN_With_Adaptation
from utils_adaptation import prepare_batch_data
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
    time_lengths = [t.shape[0] for t in X_sub]
    X_arr = X_sub  # 保持原始形状 (num_trials, original_time_points, 310)
    y_arr = y_sub  # 保持原始形状 (num_trials, original_time_points)
    
    print(f"    时间长度范围: {min(time_lengths)}-{max(time_lengths)}, 保持原始长度")
    
    X_arr = np.array(X_arr, dtype=object)  # 使用object数组支持不同形状
    y_arr = np.array(y_arr, dtype=object)

    return X_arr, y_arr, None


def simple_cross_subject_training(epochs=30, batch_size=8, quick=False, use_domain_adaptation=False):
    """简化的跨被试迁移学习训练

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
    print("SEED-V 简化跨被试迁移学习训练")
    print("15个被试训练，1个被试测试")
    print("使用KNN方法构建超图")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    # 情感类别 - 根据实际数据调整
    emotions = ["Disgust", "Fear", "Sad", "Neutral", "Happy"]  # 5个类别
    print(f"情感类别: {emotions}")

    # 被试分配 - 使用15个源域被试训练，1个被试测试
    train_subjects = list(range(1, 16))  # 1-15号被试用于训练
    test_subject = 16  # 16号被试用于测试

    print(f"训练被试: {train_subjects}")
    print(f"测试被试: {test_subject}")

    # 加载训练数据
    print("\n加载训练数据...")
    X_train_list, y_train_list = [], []

    # 尝试定位真实SEED-V数据路径；若找到则使用真实数据加载器
    seedv_path = _find_seedv_path()
    if seedv_path is None:
        raise FileNotFoundError('SEED-V 数据路径未找到，请把数据放到预期位置或修改 _find_seedv_path 函数以指向数据目录')
    print(f"检测到真实SEED-V数据路径: {seedv_path}，将使用真实数据进行训练")

    for subject_id in train_subjects:
        try:
            X_sub, y_sub, _ = load_real_seedv_subject(subject_id, dataset_path=seedv_path)

            if quick:
                # 在quick模式下，确保每个类别都有样本，随机采样而不是只取前10个
                np.random.seed(42 + subject_id)  # 为每个被试设置不同的随机种子
                n_samples = min(20, X_sub.shape[0])  # 取20个样本而不是10个
                sample_indices = np.random.choice(X_sub.shape[0], n_samples, replace=False)
                X_train_list.append(X_sub[sample_indices])
                y_train_list.append(y_sub[sample_indices])
                print(f"  被试{subject_id}: {X_sub[sample_indices].shape}, {y_train_list[-1].shape}")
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

    # 合并训练数据，保持可变时间长度
    X_train_list_expanded = []
    y_train_list_expanded = []
    
    print("\n扩展训练数据到每个时间点...")
    for X_sub, y_sub in zip(X_train_list, y_train_list):
        # 对于每个被试的每个trial，保持原始时间长度
        for trial_idx in range(X_sub.shape[0]):
            trial_data = X_sub[trial_idx]  # (time_points, 310)
            trial_labels = y_sub[trial_idx]  # (time_points,)
            
            # 将每个时间点作为独立样本
            for t in range(trial_data.shape[0]):
                X_train_list_expanded.append(trial_data[t])  # (310,)
                y_train_list_expanded.append(trial_labels[t])  # scalar
    
    X_train_all = np.array(X_train_list_expanded)  # (total_samples, 310)
    y_train_all = np.array(y_train_list_expanded)  # (total_samples,)
    print(f"扩展后训练数据: X={X_train_all.shape}, y={y_train_all.shape}")
    
    # 检查标签分布
    print(f"训练标签分布: {np.bincount(y_train_all)}")
    
    # 重塑数据为图结构格式
    num_nodes = 62  # EEG通道数
    num_bands = 5
    try:
        # 重塑为 (total_samples, num_nodes, num_bands)
        X_train_nodes = X_train_all.reshape(-1, num_nodes, num_bands)  # (total_samples, 62, 5)
        print(f"重塑后训练数据: {X_train_nodes.shape}")
        
        # 随机打乱所有样本的顺序
        shuffle_indices = np.random.permutation(len(y_train_all))
        y_train_final = y_train_all[shuffle_indices]
        X_train_nodes = X_train_nodes[shuffle_indices]
        print(f"打乱后训练标签分布: {np.bincount(y_train_final)}")
        
    except Exception as e:
        print(f"重塑训练数据到 (num_samples, num_nodes, num_bands) 失败: {e}")
        raise

    # 为每个训练被试构建独立的超图（减少到25个超边）
    print("\n为每个训练被试构建独立超图...")
    train_hypergraphs = {}
    num_hyperedges = 25  # 减少超边数
    
    for i, subject_id in enumerate(train_subjects):
        if i < len(X_train_list):
            subject_data = X_train_list[i]
            # 将被试数据转换为连续数组用于构建超图
            subject_trials = []
            for trial_idx in range(subject_data.shape[0]):
                trial = subject_data[trial_idx]  # (time_points, 310)
                subject_trials.append(trial)
            if subject_trials:
                # 合并所有trial的时间点
                subject_continuous = np.concatenate(subject_trials, axis=0)  # (total_time_points, 310)
                # 为每个被试构建超图
                H_subject = create_eeg_hypergraph_from_data(subject_continuous, num_hyperedges=num_hyperedges, method='knn')
                train_hypergraphs[subject_id] = H_subject
                print(f"  被试{subject_id}: 超图形状 {H_subject.shape}, 非零元素 {H_subject.sum():.0f}")
    
    # 使用训练数据的平均超图作为训练时的超图
    if train_hypergraphs:
        H = np.mean(list(train_hypergraphs.values()), axis=0)
        print(f"平均训练超图形状: {H.shape}")
    else:
        # 备用方案：使用扩展后的训练数据构建一个超图
        # 将数据重新组织为 (num_trials, time_points, 310) 格式用于构建超图
        H = create_eeg_hypergraph_from_data(X_train_nodes, num_hyperedges=num_hyperedges, method='knn')

    # 加载测试数据
    print("\n加载测试数据...")
    try:
        X_test, y_test, _ = load_real_seedv_subject(test_subject, dataset_path=seedv_path)
        if quick:
            # 在quick模式下，确保测试集也有足够的样本和类别多样性
            np.random.seed(42)  # 固定随机种子确保可重现
            n_samples = min(30, X_test.shape[0])  # 取30个测试样本而不是10个
            sample_indices = np.random.choice(X_test.shape[0], n_samples, replace=False)
            X_test = X_test[sample_indices]
            y_test = y_test[sample_indices]
            print(f"  Quick模式测试采样: {n_samples}个样本")
        # 扩展测试数据到每个时间点
        X_test_list_expanded = []
        y_test_list_expanded = []
        
        print("  扩展测试数据到每个时间点...")
        for trial_idx in range(X_test.shape[0]):
            trial_data = X_test[trial_idx]  # (time_points, 310)
            trial_labels = y_test[trial_idx]  # (time_points,)
            
            # 将每个时间点作为独立样本
            for t in range(trial_data.shape[0]):
                X_test_list_expanded.append(trial_data[t])  # (310,)
                y_test_list_expanded.append(trial_labels[t])  # scalar
        
        X_test_all = np.array(X_test_list_expanded)  # (total_samples, 310)
        y_test_all = np.array(y_test_list_expanded)  # (total_samples,)
        
        try:
            # 重塑为 (total_samples, num_nodes, num_bands)
            X_test_nodes = X_test_all.reshape(-1, num_nodes, num_bands)  # (total_samples, 62, 5)
            
            # 随机打乱所有样本的顺序
            shuffle_indices = np.random.permutation(len(y_test_all))
            y_test_final = y_test_all[shuffle_indices]
            X_test_nodes = X_test_nodes[shuffle_indices]
            
        except Exception as e:
            print(f"重塑测试数据到 (num_samples, num_nodes, num_bands) 失败: {e}")
            raise
        print(f"测试数据 (nodes): X={X_test_nodes.shape}, y={y_test_final.shape}")
        
        # 为测试被试构建独立超图
        print(f"为测试被试{test_subject}构建独立超图...")
        H_test = create_eeg_hypergraph_from_data(X_test_nodes, num_hyperedges=num_hyperedges, method='knn')
        print(f"测试被试{test_subject}超图形状: {H_test.shape}, 非零元素 {H_test.sum():.0f}")
        
        if quick and X_test.shape[0] < 30:
            print("注意: 当前处于 quick 模式，测试集样本较少，评估结果可能不稳定。若要完整训练请去掉 --quick 参数。")
    except Exception as e:
        print(f"测试数据加载失败: {e}")
        return None, 0

    # 创建模型 - 使用较小的参数以便更快训练
    print("\n创建模型...")
    model = HCoN_With_Adaptation(
        input_feat_x_dim=5,   # 5个频带特征
        input_feat_y_dim=num_hyperedges,  # 25个边（超边）
        dim_l1=32,            # 较小的特征维度
        nclass=5,             # 5个类别
        fc_out_dim=5,         # 5个输出
        num_domains=3,
        use_domain_adaptation=use_domain_adaptation,
        adaptation_type='mmd',
        edge_dim=num_hyperedges,  # 25个边维度
        num_nodes=62,         # 62个EEG通道
        num_bands=5           # 5个频带
    )
    model = model.to(device)

    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

    # 计算类别权重以应对不平衡（基于扩展后的训练集标签分布）
    unique, counts = np.unique(y_train_final, return_counts=True)
    class_counts = np.zeros(len(emotions), dtype=np.float32)
    class_counts[unique] = counts
    print(f"训练集中各类样本数 (扩展后)：{class_counts.tolist()}")
    # 避免除零
    class_weights = (class_counts.sum() / (class_counts + 1e-6))
    class_weights = class_weights / class_weights.sum() * len(emotions)
    class_weights_tensor = torch.FloatTensor(class_weights).to(device)

    # 训练配置（带类别权重）
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)  # 增加学习率

    # 训练参数
    num_epochs = epochs
    print(f"\n训练配置: {num_epochs} epochs, batch_size={batch_size}, quick={quick}, use_domain_adaptation={use_domain_adaptation}")

    # 训练循环
    train_losses = []
    train_accuracies = []

    print("\n开始训练...")
    model.train()

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0

        # 随机打乱训练数据 (使用重塑后的数据)
        indices = np.random.permutation(len(X_train_nodes))

        for i in range(0, len(X_train_nodes), batch_size):
            batch_indices = indices[i:i+batch_size]
            if len(batch_indices) < batch_size:
                continue  # 跳过不完整的批次

            X_batch = X_train_nodes[batch_indices]
            y_batch = y_train_final[batch_indices]

            try:
                # 准备批次数据 - 使用测试被试的超图
                hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, _ = prepare_batch_data(
                    X_batch, H_test, device
                )

                # 准备标签 (使用扩展后的标签，已经是1维)
                labels = torch.LongTensor(y_batch).to(device)

                # 前向传播
                optimizer.zero_grad()

                outputs = model(hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, _)

                if isinstance(outputs, tuple):
                    main_output = outputs[0]
                    domain_loss = outputs[1] if len(outputs) > 1 else 0
                else:
                    main_output = outputs
                    domain_loss = 0

                # 计算分类损失 - 需要调整输出维度
                if main_output.shape[0] != labels.shape[0]:
                    # 如果输出batch size不匹配，重复输出以匹配标签
                    repeat_times = labels.shape[0] // main_output.shape[0] + 1
                    main_output = main_output.repeat(repeat_times, 1)[:labels.shape[0]]

                # 调试检查：如果输出含 NaN，打印并停止训练以便定位
                if torch.isnan(main_output).any():
                    print(f"Detected NaN in model outputs at epoch {epoch+1}, batch start idx {i}")
                    # 打印一些诊断信息
                    print('main_output sample:', main_output[:2])
                    return model, 0

                loss = criterion(main_output, labels) + 0.1 * domain_loss

                # 反向传播
                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()

                # 统计
                epoch_loss += loss.item()
                _, predicted = torch.max(main_output.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                num_batches += 1

            except Exception as e:
                print(f"批次 {i} 训练失败: {e}")
                continue

        if num_batches > 0:
            # 计算epoch指标
            avg_loss = epoch_loss / num_batches
            accuracy = 100 * correct / total if total > 0 else 0

            train_losses.append(avg_loss)
            train_accuracies.append(accuracy)

            print(f"Epoch [{epoch+1:2d}/{num_epochs}] "
                  f"Loss: {avg_loss:.4f} "
                  f"Acc: {accuracy:.2f}%")
        else:
            print(f"Epoch [{epoch+1:2d}/{num_epochs}] 没有成功训练的批次")

    print("\n训练完成！")

    # 测试模型
    print("\n开始测试...")
    model.eval()

    all_predictions = []
    all_labels = []
    test_loss = 0.0
    num_test_batches = 0

    with torch.no_grad():
        for i in range(0, len(X_test_nodes), batch_size):
            if i + batch_size > len(X_test):
                continue  # 跳过不完整的批次

            X_batch = X_test_nodes[i:i+batch_size]
            y_batch = y_test_final[i:i+batch_size]

            try:
                # 准备批次数据 - 使用测试被试的超图
                hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, _ = prepare_batch_data(
                    X_batch, H_test, device
                )

                # 准备标签 (使用扩展后的标签，已经是1维)
                labels = torch.LongTensor(y_batch).to(device)

                # 前向传播
                outputs = model(hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, _)

                if isinstance(outputs, tuple):
                    main_output = outputs[0]
                    domain_loss = outputs[1] if len(outputs) > 1 else 0
                else:
                    main_output = outputs
                    domain_loss = 0

                # 计算分类损失 - 需要调整输出维度
                if main_output.shape[0] != labels.shape[0]:
                    # 如果输出batch size不匹配，重复输出以匹配标签
                    repeat_times = labels.shape[0] // main_output.shape[0] + 1
                    main_output = main_output.repeat(repeat_times, 1)[:labels.shape[0]]

                loss = criterion(main_output, labels) + 0.1 * domain_loss
                test_loss += loss.item()

                _, predicted = torch.max(main_output.data, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                num_test_batches += 1

            except Exception as e:
                print(f"测试批次 {i} 失败: {e}")
                continue

    if num_test_batches > 0:
        # 计算测试指标
        test_accuracy = accuracy_score(all_labels, all_predictions) * 100
        avg_test_loss = test_loss / num_test_batches

        print(f"\n测试结果:")
        print(f"测试损失: {avg_test_loss:.4f}")
        print(f"测试准确率: {test_accuracy:.2f}%")
        
        # 详细标签分析
        print(f"\n详细标签分析:")
        print(f"真实标签分布: {np.bincount(all_labels)}")
        print(f"预测标签分布: {np.bincount(all_predictions)}")
        print(f"真实标签: {all_labels[:20]}...")  # 显示前20个
        print(f"预测标签: {all_predictions[:20]}...")  # 显示前20个

        # 详细分类报告
        if len(all_labels) > 0:
            print(f"\n分类报告:")
            print(f"实际标签分布: {np.bincount(all_labels)}")
            print(f"预测标签分布: {np.bincount(all_predictions)}")
            
            # 检查标签范围
            unique_labels = np.unique(all_labels)
            unique_preds = np.unique(all_predictions)
            print(f"实际标签范围: {unique_labels}")
            print(f"预测标签范围: {unique_preds}")
            
            # 明确指定 labels 以避免 sklearn 对 target_names 长度与实际类数不匹配时报错
            try:
                print(classification_report(all_labels, all_predictions, 
                                          labels=list(range(len(emotions))),
                                          target_names=emotions, digits=4,
                                          zero_division=0))
            except Exception as e:
                print(f"分类报告生成失败: {e}")
                # 使用简化版本
                print(classification_report(all_labels, all_predictions, zero_division=0))

            # 混淆矩阵
            cm = confusion_matrix(all_labels, all_predictions)
            plt.figure(figsize=(8, 6))
            plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            plt.title('Confusion Matrix - Cross-Subject Test')
            plt.colorbar()

            tick_marks = np.arange(len(emotions))
            plt.xticks(tick_marks, emotions, rotation=45)
            plt.yticks(tick_marks, emotions)

            # 添加数字标签
            thresh = cm.max() / 2.
            for i, j in np.ndindex(cm.shape):
                plt.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")

            plt.ylabel('True')
            plt.xlabel('Predicted')
            plt.tight_layout()
            plt.savefig('simple_cross_subject_confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.show()
    else:
        print("没有成功测试的批次")

    # 绘制训练曲线
    if len(train_losses) > 0:
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(train_losses, 'b-', label='Training Loss')
        plt.title('Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(train_accuracies, 'g-', label='Training Accuracy')
        plt.title('Training Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('simple_training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()

    print("\n" + "=" * 60)
    print("简化跨被试迁移学习训练完成！")
    if num_test_batches > 0:
        print(f"最终测试准确率: {test_accuracy:.2f}%")
    print("=" * 60)

    return model, test_accuracy if num_test_batches > 0 else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Simple cross-subject training for SEED-V HCoN')
    parser.add_argument('--epochs', type=int, default=30, help='number of training epochs')
    parser.add_argument('--batch-size', type=int, default=8, help='training batch size')
    parser.add_argument('--quick', action='store_true', help='quick mode: use only first 10 samples per subject')
    parser.add_argument('--use-domain-adaptation', action='store_true', help='enable domain adaptation during training')

    args = parser.parse_args()

    model, accuracy = simple_cross_subject_training(epochs=args.epochs,
                                                    batch_size=args.batch_size,
                                                    quick=args.quick,
                                                    use_domain_adaptation=args.use_domain_adaptation)
    print(f"Done. Test accuracy: {accuracy:.2f}%")