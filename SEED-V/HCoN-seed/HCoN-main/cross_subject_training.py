#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨被试迁移学习训练 - 使用KNN超图构建
15个被试训练，1个被试测试
"""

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
from utils_adaptation import load_seed_data, prepare_batch_data
from real_hypergraph import create_eeg_hypergraph_from_data

def cross_subject_training():
    """跨被试迁移学习训练"""
    print("=" * 60)
    print("SEED-V 跨被试迁移学习训练")
    print("15个被试训练，1个被试测试")
    print("使用KNN方法构建超图")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 情感类别
    emotions = ["Disgust", "Fear", "Sad", "Neutral", "Happy"]
    print(f"情感类别: {emotions}")
    
    # 被试分配
    train_subjects = list(range(1, 16))  # 1-15号被试用于训练
    test_subject = 16  # 16号被试用于测试
    
    print(f"训练被试: {train_subjects}")
    print(f"测试被试: {test_subject}")
    
    # 加载训练数据
    print("\n加载训练数据...")
    X_train_list, y_train_list = [], []
    
    for subject_id in train_subjects:
        try:
            X_sub, y_sub, _ = load_seed_data(subject_id=subject_id, seq_len=5)
            X_train_list.append(X_sub)
            y_train_list.append(y_sub)
            print(f"  被试{subject_id}: {X_sub.shape}, {y_sub.shape}")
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
    
    # 使用KNN方法基于训练数据构建超图
    print("\n使用KNN方法构建超图...")
    H = create_eeg_hypergraph_from_data(X_train, num_hyperedges=62, method='knn')
    
    # 加载测试数据
    print("\n加载测试数据...")
    try:
        X_test, y_test, _ = load_seed_data(subject_id=test_subject, seq_len=5)
        print(f"测试数据: X={X_test.shape}, y={y_test.shape}")
    except Exception as e:
        print(f"测试数据加载失败: {e}")
        return
    
    # 创建模型
    print("\n创建模型...")
    model = HCoN_With_Adaptation(
        input_feat_x_dim=5,   # 5个频带特征
        input_feat_y_dim=62,  # 62个边（超边）
        dim_l1=128,           # 增大特征维度
        nclass=5,
        fc_out_dim=5,
        num_domains=3,
        use_domain_adaptation=True,
        adaptation_type='mmd',
        num_nodes=62,         # 62个EEG通道
        num_bands=5           # 5个频带
    )
    model = model.to(device)
    
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 训练配置
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    # 训练参数
    num_epochs = 50
    batch_size = 8
    print(f"\n训练配置: {num_epochs} epochs, batch_size={batch_size}")
    
    # 训练循环
    train_losses = []
    train_accuracies = []
    
    print("\n开始训练...")
    model.train()
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        # 随机打乱训练数据
        indices = np.random.permutation(len(X_train))
        
        for i in range(0, len(X_train), batch_size):
            batch_indices = indices[i:i+batch_size]
            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]
            
            # 准备批次数据
            hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, _ = prepare_batch_data(
                X_batch, H, device
            )
            
            # 准备标签
            labels = torch.LongTensor(y_batch[:, -1]).to(device)
            
            # 前向传播
            optimizer.zero_grad()
            
            outputs = model(hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, labels)
            
            if isinstance(outputs, tuple):
                main_output = outputs[0]
                domain_loss = outputs[1] if len(outputs) > 1 else 0
                # 总损失 = 分类损失 + 域适应损失
                classification_loss = criterion(main_output, labels)
                total_loss = classification_loss + 0.1 * domain_loss
            else:
                main_output = outputs
                total_loss = criterion(main_output, labels)
                domain_loss = 0
            
            # 反向传播
            total_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # 统计
            epoch_loss += total_loss.item()
            _, predicted = torch.max(main_output.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        # 计算epoch指标
        avg_loss = epoch_loss / (len(X_train) // batch_size + 1)
        accuracy = 100 * correct / total
        
        train_losses.append(avg_loss)
        train_accuracies.append(accuracy)
        
        # 学习率调度
        scheduler.step(avg_loss)
        
        print(f"Epoch [{epoch+1:2d}/{num_epochs}] "
              f"Loss: {avg_loss:.4f} "
              f"Acc: {accuracy:.2f}% "
              f"DomainLoss: {domain_loss:.4f}")
    
    print("\n训练完成！")
    
    # 测试模型
    print("\n开始测试...")
    model.eval()
    
    all_predictions = []
    all_labels = []
    test_loss = 0.0
    
    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):
            X_batch = X_test[i:i+batch_size]
            y_batch = y_test[i:i+batch_size]
            
            # 准备批次数据
            hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, _ = prepare_batch_data(
                X_batch, H, device
            )
            
            # 准备标签
            labels = torch.LongTensor(y_batch[:, -1]).to(device)
            
            # 前向传播
            outputs = model(hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, labels)
            
            if isinstance(outputs, tuple):
                main_output = outputs[0]
            else:
                main_output = outputs
            
            loss = criterion(main_output, labels)
            test_loss += loss.item()
            
            _, predicted = torch.max(main_output.data, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算测试指标
    test_accuracy = accuracy_score(all_labels, all_predictions) * 100
    avg_test_loss = test_loss / (len(X_test) // batch_size + 1)
    
    print(f"\n测试结果:")
    print(f"测试损失: {avg_test_loss:.4f}")
    print(f"测试准确率: {test_accuracy:.2f}%")
    
    # 详细分类报告
    print(f"\n分类报告:")
    print(classification_report(all_labels, all_predictions, 
                              target_names=emotions, digits=4))
    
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
    plt.savefig('cross_subject_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 绘制训练曲线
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
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n" + "=" * 60)
    print("跨被试迁移学习训练完成！")
    print(f"最终测试准确率: {test_accuracy:.2f}%")
    print("=" * 60)
    
    return model, test_accuracy

if __name__ == "__main__":
    model, accuracy = cross_subject_training()