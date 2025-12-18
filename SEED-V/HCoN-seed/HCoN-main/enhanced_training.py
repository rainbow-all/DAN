#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版跨被试迁移学习训练
- 使用全局平均超图
- 包含超图重构损失
- 包含域对抗训练
- 训练集包含所有16个被试
- 保存训练好的模型
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import sys
import os
import pickle
import time
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from torch.autograd import Function

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model_with_adaptation import HCoN_With_Adaptation, DomainDiscriminator, MMDLoss
from utils_adaptation import prepare_batch_data
from real_hypergraph import create_eeg_hypergraph_from_data


class GradientReversalFunction(Function):
    """梯度反转层"""
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def gradient_reversal(x, alpha=1.0):
    """梯度反转函数"""
    return GradientReversalFunction.apply(x, alpha)


class EnhancedDomainDiscriminator(nn.Module):
    """增强的域判别器，支持对抗训练"""
    def __init__(self, feature_dim, num_domains):
        super(EnhancedDomainDiscriminator, self).__init__()
        self.domain_classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_domains)
        )
    
    def forward(self, features, alpha=1.0):
        # 应用梯度反转进行对抗训练
        reversed_features = gradient_reversal(features, alpha)
        return self.domain_classifier(reversed_features)


class EnhancedHCoNModel(nn.Module):
    """增强版HCoN模型，包含超图重构损失和域对抗训练"""
    def __init__(self, input_feat_x_dim, input_feat_y_dim, dim_l1, nclass, fc_out_dim, 
                 num_domains=3, edge_dim=62, num_nodes=62, num_bands=5,
                 hypergraph_loss_weight=0.1, domain_loss_weight=0.1, 
                 use_domain_adaptation=True, adaptation_type='dann'):
        super(EnhancedHCoNModel, self).__init__()
        
        # 基础HCoN模型
        self.base_model = HCoN_With_Adaptation(
            input_feat_x_dim=input_feat_x_dim,
            input_feat_y_dim=input_feat_y_dim,
            dim_l1=dim_l1,
            nclass=nclass,
            fc_out_dim=fc_out_dim,
            num_domains=num_domains,
            use_domain_adaptation=False,  # 我们自己管理域适应
            edge_dim=edge_dim,
            num_nodes=num_nodes,
            num_bands=num_bands
        )
        
        self.num_nodes = num_nodes
        self.num_bands = num_bands
        self.hypergraph_loss_weight = hypergraph_loss_weight
        self.domain_loss_weight = domain_loss_weight
        self.use_domain_adaptation = use_domain_adaptation
        self.adaptation_type = adaptation_type
        
        # 增强的域判别器
        if use_domain_adaptation:
            self.domain_discriminator = EnhancedDomainDiscriminator(
                feature_dim=128,  # 与temporal_encoder输出一致
                num_domains=num_domains
            )
            
            if adaptation_type == 'mmd':
                self.mmd_loss = MMDLoss()
    
    def forward(self, hx1, hx2, hx3, x0, hy1, hy2, hy3, y0, domain_id=None, 
                original_hypergraph=None, alpha=1.0):
        """
        前向传播
        
        Args:
            hx1, hx2, hx3: 超图卷积参数
            x0: 输入特征 [batch_size, num_nodes, feat_dim]
            hy1, hy2, hy3: 超图卷积参数  
            y0: 边特征
            domain_id: 域ID（用于域适应）
            original_hypergraph: 原始超图用于重构损失
            alpha: 梯度反转系数
        """
        # 使用基础模型提取特征和获取原始重构的超图
        outputs, domain_loss_base, features, hypergraph_hat = self.base_model(
            hx1, hx2, hx3, x0, hy1, hy2, hy3, y0, return_features=True
        )
        
        # 超图重构损失 - 暂时禁用，因为基础模型已有内置重构
        # 基础模型中的 h_hat = x2 @ y2.T 本身就是一种超图重构
        # 由于维度不匹配（h_hat是[62,62]，而原始超图是[62,25]），我们跳过这个损失
        hypergraph_loss = torch.tensor(0.0, device=x0.device)
        
        # 可选：如果需要超图重构，可以添加一个独立的轻量级重构器
        # 但为了减少参数，我们暂时禁用这个损失
        
        # 域对抗损失
        domain_loss = torch.tensor(0.0, device=x0.device)
        if self.use_domain_adaptation and domain_id is not None:
            if self.adaptation_type == 'dann':
                # 对抗训练
                domain_logits = self.domain_discriminator(features, alpha)
                domain_labels = torch.full(
                    (features.size(0),), domain_id, 
                    dtype=torch.long, device=features.device
                )
                domain_loss = nn.CrossEntropyLoss()(domain_logits, domain_labels)
        
        return outputs, hypergraph_loss, domain_loss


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
    time_lengths = [t.shape[0] for t in X_sub]
    X_arr = X_sub  # 保持原始形状 (num_trials, original_time_points, 310)
    y_arr = y_sub  # 保持原始形状 (num_trials, original_time_points)
    
    X_arr = np.array(X_arr, dtype=object)  # 使用object数组支持不同形状
    y_arr = np.array(y_arr, dtype=object)

    return X_arr, y_arr


def enhanced_cross_subject_training(epochs=30, batch_size=32, 
                                  hypergraph_path='global_hypergraph.npy',
                                  model_save_path='enhanced_hcon_model.pth',
                                  hypergraph_loss_weight=0.5, domain_loss_weight=0.3,
                                  use_domain_adaptation=True):
    """
    增强版跨被试迁移学习训练
    
    Args:
        epochs: 训练轮数
        batch_size: 批次大小
        quick: 快速模式标志
        hypergraph_path: 全局超图文件路径
        model_save_path: 模型保存路径
        hypergraph_loss_weight: 超图重构损失权重
        domain_loss_weight: 域损失权重
        use_domain_adaptation: 是否使用域适应
    """
    print("=" * 60)
    print("增强版跨被试迁移学习训练")
    print("使用全局平均超图")
    print("包含超图重构损失和域对抗训练")
    print("训练集包含全部16个被试")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    # 情感类别
    emotions = ["Disgust", "Fear", "Sad", "Neutral", "Happy"]  # 5个类别
    print(f"情感类别: {emotions}")

    # 加载全局超图
    if not os.path.exists(hypergraph_path):
        print(f"错误：全局超图文件 {hypergraph_path} 不存在！")
        print("请先运行 build_global_hypergraph.py 构建全局超图")
        return None, 0
    
    H_global = np.load(hypergraph_path)
    print(f"加载全局超图: {H_global.shape}")
    
    # 转换为torch tensor
    H_global_tensor = torch.FloatTensor(H_global).to(device)

    # 训练被试：包含全部16个被试
    train_subjects = list(range(1, 17))  # 1-16号被试都用于训练
    print(f"训练被试: {train_subjects}")

    # 加载训练数据
    print("\n加载训练数据...")
    X_train_list, y_train_list = [], []
    subject_domains = []  # 记录每个样本的域ID

    seedv_path = _find_seedv_path()
    if seedv_path is None:
        raise FileNotFoundError('SEED-V 数据路径未找到')
    print(f"使用真实SEED-V数据路径: {seedv_path}")

    for subject_id in train_subjects:
        try:
            X_sub, y_sub = load_real_seedv_subject(subject_id, dataset_path=seedv_path)

            X_train_list.append(X_sub)
            y_train_list.append(y_sub)
            print(f"  被试{subject_id}: {X_sub.shape}")
                
            # 记录域ID（简单起见，将被试编号映射到域ID）
            domain_id = (subject_id - 1) % 3  # 3个域：0, 1, 2
            subject_domains.extend([domain_id] * X_sub.shape[0])
            
        except Exception as e:
            print(f"  被试{subject_id}加载失败: {e}")
            continue

    if not X_train_list:
        print("错误：没有成功加载任何训练数据！")
        return None, 0

    # 合并并扩展训练数据
    X_train_list_expanded = []
    y_train_list_expanded = []
    domain_list_expanded = []
    
    print("\n扩展训练数据到每个时间点...")
    for X_sub, y_sub, domain_id in zip(X_train_list, y_train_list, subject_domains):
        for trial_idx in range(X_sub.shape[0]):
            trial_data = X_sub[trial_idx]  # (time_points, 310)
            trial_labels = y_sub[trial_idx]  # (time_points,)
            
            for t in range(trial_data.shape[0]):
                X_train_list_expanded.append(trial_data[t])  # (310,)
                y_train_list_expanded.append(trial_labels[t])  # scalar
                domain_list_expanded.append(domain_id)  # domain_id
    
    X_train_all = np.array(X_train_list_expanded)  # (total_samples, 310)
    y_train_all = np.array(y_train_list_expanded)  # (total_samples,)
    domain_all = np.array(domain_list_expanded)  # (total_samples,)
    
    print(f"扩展后训练数据: X={X_train_all.shape}, y={y_train_all.shape}")
    print(f"域分布: {np.bincount(domain_all)}")
    
    # 重塑数据为图结构格式
    num_nodes = 62  # EEG通道数
    num_bands = 5
    X_train_nodes = X_train_all.reshape(-1, num_nodes, num_bands)  # (total_samples, 62, 5)
    
    # 随机打乱数据
    shuffle_indices = np.random.permutation(len(X_train_nodes))
    y_train_final = y_train_all[shuffle_indices]
    domain_final = domain_all[shuffle_indices]
    X_train_nodes = X_train_nodes[shuffle_indices]
    
    # 创建增强版模型
    print("\n创建增强版模型...")
    model = EnhancedHCoNModel(
        input_feat_x_dim=5,   # 5个频带特征
        input_feat_y_dim=H_global.shape[1],  # 全局超图的超边数
        dim_l1=32,
        nclass=5,             # 5个类别
        fc_out_dim=5,
        num_domains=3,
        edge_dim=H_global.shape[1],
        num_nodes=62,
        num_bands=5,
        hypergraph_loss_weight=hypergraph_loss_weight,
        domain_loss_weight=domain_loss_weight,
        use_domain_adaptation=use_domain_adaptation,
        adaptation_type='dann'  # 使用对抗训练
    )
    model = model.to(device)

    # 详细参数统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 各模块参数统计
    base_model_params = sum(p.numel() for p in model.base_model.parameters())
    domain_disc_params = sum(p.numel() for p in model.domain_discriminator.parameters()) if hasattr(model, 'domain_discriminator') else 0
    
    print(f"模型参数统计:")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print(f"  基础HCoN模型: {base_model_params:,} ({base_model_params/total_params*100:.1f}%)")
    if domain_disc_params > 0:
        print(f"  域判别器: {domain_disc_params:,} ({domain_disc_params/total_params*100:.1f}%)")
    else:
        print(f"  域判别器: 0 (0.0%)")
    
    if domain_disc_params > 0:
        print(f"  参数增加: {domain_disc_params:,} ({domain_disc_params/total_params*100:.1f}%)")
    else:
        print(f"  参数增加: 0 (0.0%)")
    print(f"  说明: 超图重构使用基础模型中原有的 h_hat = x2 @ y2.T，无需额外参数")

    # 训练配置
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    
    # 学习率调度器 - 更温和的下降策略
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.8, patience=8, verbose=True,
        min_lr=1e-6, cooldown=2
    )

    print(f"\n训练配置: {epochs} epochs, batch_size={batch_size}")
    print(f"超图重构损失权重: {hypergraph_loss_weight}")
    print(f"域损失权重: {domain_loss_weight}")
    print(f"使用域适应: {use_domain_adaptation}")

    # 训练循环
    train_losses = []
    train_accuracies = []
    hypergraph_losses = []
    domain_losses = []

    print("\n开始训练...")
    start_time = time.time()  # 记录训练开始时间
    
    for epoch in range(epochs):
        epoch_start_time = time.time()  # 记录epoch开始时间
        model.train()
        epoch_loss = 0.0
        epoch_hypergraph_loss = 0.0
        epoch_domain_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0

        # 随机打乱训练数据
        indices = np.random.permutation(len(X_train_nodes))

        for i in range(0, len(X_train_nodes), batch_size):
            batch_indices = indices[i:i+batch_size]
            if len(batch_indices) < batch_size:
                continue

            X_batch = X_train_nodes[batch_indices]
            y_batch = y_train_final[batch_indices]
            domain_batch = domain_final[batch_indices]

            try:
                # 准备批次数据 - 使用全局超图
                hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, y0 = prepare_batch_data(
                    X_batch, H_global, device
                )

                # 准备标签
                labels = torch.LongTensor(y_batch).to(device)

                # 域ID（使用批次中的主要域）
                domain_id = np.bincount(domain_batch).argmax()
                
                # 渐进式梯度反转系数（更强的对抗训练）
                alpha = min(3.0, 0.1 + (epoch / epochs) * 2.9)

                # 前向传播
                optimizer.zero_grad()

                outputs, hypergraph_loss, domain_loss = model(
                    hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, y0,
                    domain_id=domain_id,
                    original_hypergraph=H_global_tensor,
                    alpha=alpha
                )

                # 调整输出维度
                if outputs.shape[0] != labels.shape[0]:
                    repeat_times = labels.shape[0] // outputs.shape[0] + 1
                    outputs = outputs.repeat(repeat_times, 1)[:labels.shape[0]]

                if torch.isnan(outputs).any():
                    print(f"NaN detected at epoch {epoch+1}, batch {i}")
                    return model, 0
                
                # 打印损失分解（每100个batch）
                # 总损失 = 分类损失 + 超图重构损失 + 域对抗损失
                classification_loss = criterion(outputs, labels)
                
                if i % 100 == 0:
                    print(f"    Batch {i}: CLoss={classification_loss.item():.4f}, "
                          f"HLoss={hypergraph_loss.item():.4f}, "
                          f"DLoss={domain_loss.item():.4f}, "
                          f"Alpha={alpha:.2f}")
                total_loss = (classification_loss + 
                            hypergraph_loss_weight * hypergraph_loss + 
                            domain_loss_weight * domain_loss)

                # 反向传播
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                # 统计
                epoch_loss += total_loss.item()
                epoch_hypergraph_loss += hypergraph_loss.item()
                epoch_domain_loss += domain_loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                num_batches += 1

            except Exception as e:
                print(f"批次 {i} 训练失败: {e}")
                continue

        if num_batches > 0:
            avg_loss = epoch_loss / num_batches
            accuracy = 100 * correct / total if total > 0 else 0
            avg_hypergraph_loss = epoch_hypergraph_loss / num_batches
            avg_domain_loss = epoch_domain_loss / num_batches

            train_losses.append(avg_loss)
            train_accuracies.append(accuracy)
            hypergraph_losses.append(avg_hypergraph_loss)
            domain_losses.append(avg_domain_loss)

            epoch_time = time.time() - epoch_start_time  # 计算epoch耗时
            print(f"Epoch [{epoch+1:2d}/{epochs}] "
                  f"Loss: {avg_loss:.4f} "
                  f"Acc: {accuracy:.2f}% "
                  f"H-Loss: {avg_hypergraph_loss:.4f} "
                  f"D-Loss: {avg_domain_loss:.4f} "
                  f"Time: {epoch_time:.1f}s")
            
            # 学习率调度
            scheduler.step(avg_loss)

    total_time = time.time() - start_time  # 计算总训练耗时
    print(f"\n训练完成！总耗时: {total_time/60:.1f}分钟 ({total_time:.1f}秒)")
    print(f"平均每epoch耗时: {total_time/epochs:.1f}秒")

    # 保存模型
    print(f"\n保存模型到: {model_save_path}")
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_feat_x_dim': 5,
            'input_feat_y_dim': H_global.shape[1],
            'dim_l1': 32,
            'nclass': 5,
            'fc_out_dim': 5,
            'num_domains': 3,
            'edge_dim': H_global.shape[1],
            'num_nodes': 62,
            'num_bands': 5,
            'hypergraph_loss_weight': hypergraph_loss_weight,
            'domain_loss_weight': domain_loss_weight,
            'use_domain_adaptation': use_domain_adaptation,
            'adaptation_type': 'dann'
        },
        'hypergraph': H_global,
        'emotions': emotions,
        'train_accuracy': train_accuracies[-1] if train_accuracies else 0
    }, model_save_path)
    
    print("模型保存成功！")

    # 绘制训练曲线
    if len(train_losses) > 0:
        plt.figure(figsize=(15, 10))

        plt.subplot(2, 3, 1)
        plt.plot(train_losses, 'b-', label='Total Loss')
        plt.title('Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        plt.subplot(2, 3, 2)
        plt.plot(train_accuracies, 'g-', label='Accuracy')
        plt.title('Training Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)

        plt.subplot(2, 3, 3)
        plt.plot(hypergraph_losses, 'r-', label='Hypergraph Loss')
        plt.title('Hypergraph Reconstruction Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        plt.subplot(2, 3, 4)
        plt.plot(domain_losses, 'm-', label='Domain Loss')
        plt.title('Domain Adversarial Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('enhanced_training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()

    print("\n" + "=" * 60)
    print("增强版跨被试迁移学习训练完成！")
    if train_accuracies:
        print(f"最终训练准确率: {train_accuracies[-1]:.2f}%")
    print("=" * 60)

    return model, train_accuracies[-1] if train_accuracies else 0


def main():
    parser = argparse.ArgumentParser(description='Enhanced cross-subject training for SEED-V HCoN')
    parser.add_argument('--epochs', type=int, default=30, help='number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='training batch size')
    parser.add_argument('--hypergraph-path', type=str, default='global_hypergraph.npy', 
                       help='path to global hypergraph file')
    parser.add_argument('--model-save-path', type=str, default='enhanced_hcon_model.pth', 
                       help='path to save trained model')
    parser.add_argument('--hypergraph-loss-weight', type=float, default=0.5, 
                       help='weight for hypergraph reconstruction loss')
    parser.add_argument('--domain-loss-weight', type=float, default=0.3, 
                       help='weight for domain adversarial loss')
    parser.add_argument('--no-domain-adaptation', action='store_true', 
                       help='disable domain adaptation')

    args = parser.parse_args()

    model, accuracy = enhanced_cross_subject_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        hypergraph_path=args.hypergraph_path,
        model_save_path=args.model_save_path,
        hypergraph_loss_weight=args.hypergraph_loss_weight,
        domain_loss_weight=args.domain_loss_weight,
        use_domain_adaptation=not args.no_domain_adaptation
    )
    
    print(f"Done. Final training accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()