#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试训练好的模型在各个被试上的表现
"""

import argparse
import torch
import torch.nn as nn
import numpy as np
import sys
import os
import pickle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    print("Warning: seaborn not found, using matplotlib for plotting")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from enhanced_training import EnhancedHCoNModel
from utils_adaptation import prepare_batch_data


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


def load_trained_model(model_path):
    """加载训练好的模型"""
    print(f"加载模型: {model_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件 {model_path} 不存在")
    
    checkpoint = torch.load(model_path, map_location='cpu')
    model_config = checkpoint['model_config']
    hypergraph = checkpoint['hypergraph']
    emotions = checkpoint['emotions']
    
    # 创建模型
    model = EnhancedHCoNModel(**model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"模型加载成功！")
    print(f"训练准确率: {checkpoint['train_accuracy']:.2f}%")
    
    return model, hypergraph, emotions


def test_subject(model, subject_id, hypergraph, emotions, batch_size=32, quick=False):
    """测试单个被试"""
    print(f"\n{'='*40}")
    print(f"测试被试 {subject_id}")
    print(f"{'='*40}")
    
    device = next(model.parameters()).device
    
    # 加载被试数据
    try:
        X_sub, y_sub = load_real_seedv_subject(subject_id)
        
        if quick:
            np.random.seed(42)
            n_samples = min(30, X_sub.shape[0])
            sample_indices = np.random.choice(X_sub.shape[0], n_samples, replace=False)
            X_sub = X_sub[sample_indices]
            y_sub = y_sub[sample_indices]
            print(f"Quick模式: {n_samples}个样本")
        
    except Exception as e:
        print(f"被试{subject_id}数据加载失败: {e}")
        return None, None, None
    
    # 扩展测试数据到每个时间点
    X_test_list_expanded = []
    y_test_list_expanded = []
    
    for trial_idx in range(X_sub.shape[0]):
        trial_data = X_sub[trial_idx]  # (time_points, 310)
        trial_labels = y_sub[trial_idx]  # (time_points,)
        
        for t in range(trial_data.shape[0]):
            X_test_list_expanded.append(trial_data[t])  # (310,)
            y_test_list_expanded.append(trial_labels[t])  # scalar
    
    X_test_all = np.array(X_test_list_expanded)  # (total_samples, 310)
    y_test_all = np.array(y_test_list_expanded)  # (total_samples,)
    
    # 重塑为图结构格式
    num_nodes = 62
    num_bands = 5
    X_test_nodes = X_test_all.reshape(-1, num_nodes, num_bands)
    
    # 测试模型
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for i in range(0, len(X_test_nodes), batch_size):
            if i + batch_size > len(X_test_nodes):
                continue  # 跳过不完整的批次

            X_batch = X_test_nodes[i:i+batch_size]
            y_batch = y_test_all[i:i+batch_size]

            try:
                # 准备批次数据
                hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, y0 = prepare_batch_data(
                    X_batch, hypergraph, device
                )

                # 准备标签
                labels = torch.LongTensor(y_batch).to(device)

                # 前向传播
                outputs, _, _ = model(
                    hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, y0,
                    domain_id=0,  # 测试时域ID不重要
                    original_hypergraph=torch.FloatTensor(hypergraph).to(device),
                    alpha=0.0  # 测试时不使用梯度反转
                )

                # 调整输出维度
                if outputs.shape[0] != labels.shape[0]:
                    repeat_times = labels.shape[0] // outputs.shape[0] + 1
                    outputs = outputs.repeat(repeat_times, 1)[:labels.shape[0]]

                _, predicted = torch.max(outputs.data, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            except Exception as e:
                print(f"测试批次 {i} 失败: {e}")
                continue

    if len(all_labels) == 0:
        print("没有成功测试的样本")
        return None, None, None
    
    # 计算指标
    accuracy = accuracy_score(all_labels, all_predictions) * 100
    
    print(f"\n测试结果:")
    print(f"测试准确率: {accuracy:.2f}%")
    print(f"真实标签分布: {np.bincount(all_labels)}")
    print(f"预测标签分布: {np.bincount(all_predictions)}")
    
    # 详细分类报告
    if len(all_labels) > 0:
        try:
            print(f"\n分类报告:")
            report = classification_report(all_labels, all_predictions, 
                                        labels=list(range(len(emotions))),
                                        target_names=emotions, digits=4,
                                        zero_division=0)
            print(report)
            
            # 混淆矩阵
            cm = confusion_matrix(all_labels, all_predictions)
            
            return accuracy, cm, report
            
        except Exception as e:
            print(f"分类报告生成失败: {e}")
            return accuracy, None, None
    
    return accuracy, None, None


def plot_subject_accuracies(subject_accuracies, save_path='subject_accuracies.png'):
    """绘制各被试准确率"""
    plt.figure(figsize=(12, 6))
    
    subjects = list(subject_accuracies.keys())
    accuracies = list(subject_accuracies.values())
    
    # 柱状图
    plt.subplot(1, 2, 1)
    bars = plt.bar(subjects, accuracies, color='skyblue', alpha=0.7)
    plt.xlabel('被试编号')
    plt.ylabel('准确率 (%)')
    plt.title('各被试分类准确率')
    plt.xticks(subjects)
    plt.grid(axis='y', alpha=0.3)
    
    # 在柱子上显示数值
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{acc:.1f}%', ha='center', va='bottom')
    
    # 平均值线
    mean_acc = np.mean(accuracies)
    plt.axhline(y=mean_acc, color='red', linestyle='--', alpha=0.7, label=f'平均: {mean_acc:.2f}%')
    plt.legend()
    
    # 箱线图
    plt.subplot(1, 2, 2)
    plt.boxplot(accuracies, patch_artist=True, boxprops=dict(facecolor='lightblue'))
    plt.ylabel('准确率 (%)')
    plt.title('准确率分布')
    plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_combined_confusion_matrix(all_confusion_matrices, subject_ids, emotions, save_path='combined_confusion_matrix.png'):
    """绘制组合混淆矩阵"""
    if not all_confusion_matrices:
        return
    
    # 计算平均混淆矩阵
    avg_cm = np.mean(all_confusion_matrices, axis=0).astype(int)
    
    plt.figure(figsize=(15, 8))
    
    # 平均混淆矩阵
    plt.subplot(2, 3, 1)
    if HAS_SEABORN:
        sns.heatmap(avg_cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=emotions, yticklabels=emotions)
    else:
        # 使用 matplotlib 作为备用方案
        plt.imshow(avg_cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('平均混淆矩阵')
        plt.colorbar()
        tick_marks = np.arange(len(emotions))
        plt.xticks(tick_marks, emotions, rotation=45)
        plt.yticks(tick_marks, emotions)
        # 添加数字标签
        thresh = avg_cm.max() / 2.
        for i, j in np.ndindex(avg_cm.shape):
            plt.text(j, i, format(avg_cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if avg_cm[i, j] > thresh else "black")
    plt.title('平均混淆矩阵')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    
    # 显示几个代表性被试的混淆矩阵
    for i, (cm, subject_id) in enumerate(zip(all_confusion_matrices[:4], subject_ids[:4])):
        plt.subplot(2, 3, i+2)
        if HAS_SEABORN:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=emotions, yticklabels=emotions)
        else:
            # 使用 matplotlib 作为备用方案
            plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            plt.colorbar()
            tick_marks = np.arange(len(emotions))
            plt.xticks(tick_marks, emotions, rotation=45)
            plt.yticks(tick_marks, emotions)
            # 添加数字标签
            thresh = cm.max() / 2.
            for j, k in np.ndindex(cm.shape):
                plt.text(k, j, format(cm[j, k], 'd'),
                        ha="center", va="center",
                        color="white" if cm[j, k] > thresh else "black")
        plt.title(f'被试 {subject_id}')
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def test_all_subjects(model_path, test_subjects=None, batch_size=8, quick=False):
    """测试所有被试"""
    
    # 加载模型
    model, hypergraph, emotions = load_trained_model(model_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # 确定测试被试
    if test_subjects is None:
        test_subjects = list(range(1, 17))  # 1-16号被试
    
    print("=" * 60)
    print("测试训练好的模型在各被试上的表现")
    print(f"测试被试: {test_subjects}")
    print(f"情感类别: {emotions}")
    print("=" * 60)
    
    # 测试每个被试
    subject_accuracies = {}
    subject_reports = {}
    subject_confusion_matrices = []
    
    for subject_id in test_subjects:
        accuracy, cm, report = test_subject(
            model, subject_id, hypergraph, emotions, batch_size, quick
        )
        
        if accuracy is not None:
            subject_accuracies[subject_id] = accuracy
            subject_reports[subject_id] = report
            
            if cm is not None:
                subject_confusion_matrices.append(cm)
        
        print(f"\n{'='*40}")
    
    # 统计结果
    if subject_accuracies:
        accuracies = list(subject_accuracies.values())
        
        print("\n" + "=" * 60)
        print("测试结果统计")
        print("=" * 60)
        print(f"平均准确率: {np.mean(accuracies):.2f}%")
        print(f"最高准确率: {np.max(accuracies):.2f}% (被试{list(subject_accuracies.keys())[np.argmax(accuracies)]})")
        print(f"最低准确率: {np.min(accuracies):.2f}% (被试{list(subject_accuracies.keys())[np.argmin(accuracies)]})")
        print(f"标准差: {np.std(accuracies):.2f}%")
        
        # 绘制准确率图
        plot_subject_accuracies(subject_accuracies)
        
        # 绘制混淆矩阵
        if subject_confusion_matrices:
            plot_combined_confusion_matrix(
                subject_confusion_matrices, 
                list(subject_accuracies.keys()),
                emotions
            )
        
        # 保存详细报告
        with open('test_report.txt', 'w', encoding='utf-8') as f:
            f.write("各被试详细测试报告\n")
            f.write("=" * 60 + "\n\n")
            
            for subject_id in sorted(subject_accuracies.keys()):
                f.write(f"被试 {subject_id}:\n")
                f.write(f"准确率: {subject_accuracies[subject_id]:.2f}%\n")
                if subject_id in subject_reports and subject_reports[subject_id]:
                    f.write("分类报告:\n")
                    f.write(subject_reports[subject_id])
                f.write("\n" + "-" * 40 + "\n\n")
            
            f.write(f"\n总结:\n")
            f.write(f"平均准确率: {np.mean(accuracies):.2f}%\n")
            f.write(f"准确率范围: {np.min(accuracies):.2f}% - {np.max(accuracies):.2f}%\n")
            f.write(f"标准差: {np.std(accuracies):.2f}%\n")
        
        print("\n详细测试报告已保存到: test_report.txt")
    
    else:
        print("\n没有成功的测试结果")


def main():
    parser = argparse.ArgumentParser(description='Test trained HCoN model on individual subjects')
    parser.add_argument('--model-path', type=str, default='enhanced_hcon_model.pth', 
                       help='path to trained model file')
    parser.add_argument('--subjects', type=str, default='1-16', 
                       help='subjects to test (e.g., 1-16, 1,3,5, or 1,2,3)')
    parser.add_argument('--batch-size', type=int, default=32, help='test batch size')
    parser.add_argument('--quick', action='store_true', 
                       help='quick mode: test with fewer samples')
    
    args = parser.parse_args()
    
    # 解析被试列表
    if '-' in args.subjects:
        start, end = map(int, args.subjects.split('-'))
        test_subjects = list(range(start, end + 1))
    else:
        test_subjects = [int(s.strip()) for s in args.subjects.split(',')]
    
    # 测试所有被试
    test_all_subjects(
        model_path=args.model_path,
        test_subjects=test_subjects,
        batch_size=args.batch_size,
        quick=args.quick
    )


if __name__ == "__main__":
    main()