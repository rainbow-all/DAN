#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨被试训练和测试 - SEED-V 5分类情感识别
使用15个被试训练，1个被试测试进行跨被试迁移学习
"""

import torch
import numpy as np
import sys
import os
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model_with_adaptation import HCoN_With_Adaptation
from utils_adaptation import load_seed_data, prepare_batch_data

class CrossSubjectTrainer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.emotions = ["Disgust", "Fear", "Sad", "Neutral", "Happy"]
        print(f"使用设备: {self.device}")
        
    def load_cross_subject_data(self, train_subjects, test_subject, seq_len=5):
        """加载跨被试数据"""
        print(f"训练被试: {train_subjects}")
        print(f"测试被试: {test_subject}")
        
        # 加载训练数据
        X_train_list, y_train_list = [], []
        for subject_id in train_subjects:
            X_sub, y_sub, H = load_seed_data(subject_id=subject_id, seq_len=seq_len)
            # 使用所有可用数据
            X_train_list.append(X_sub)
            y_train_list.append(y_sub)
        
        X_train = np.concatenate(X_train_list, axis=0)
        y_train = np.concatenate(y_train_list, axis=0)
        
        # 加载测试数据
        X_test, y_test, H = load_seed_data(subject_id=test_subject, seq_len=seq_len)
        
        print(f"训练数据: X={X_train.shape}, y={y_train.shape}")
        print(f"测试数据: X={X_test.shape}, y={y_test.shape}")
        
        return X_train, y_train, X_test, y_test, H
    
    def create_model(self):
        """创建模型"""
        model = HCoN_With_Adaptation(
            input_feat_x_dim=62,
            input_feat_y_dim=62,
            dim_l1=96,
            nclass=5,
            fc_out_dim=5,
            num_domains=16,  # 16个被试作为16个域
            use_domain_adaptation=True,  # 启用域适应
            adaptation_type='mmd'
        )
        
        model = model.to(self.device)
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
        return model
    
    def train_epoch(self, model, X_batch, y_batch, H, optimizer, criterion):
        """训练一个epoch"""
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        # 准备数据
        hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y = prepare_batch_data(
            X_batch, H, self.device
        )
        
        optimizer.zero_grad()
        
        # 前向传播
        outputs = model(hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y)
        
        if isinstance(outputs, tuple):
            main_output = outputs[0]
            domain_loss = outputs[1] if len(outputs) > 1 else 0
        else:
            main_output = outputs
            domain_loss = 0
        
        # 处理维度不匹配
        if main_output.shape[0] != X_batch.shape[0]:
            repeat_times = X_batch.shape[0] // main_output.shape[0] + 1
            main_output = main_output.repeat(repeat_times, 1)[:X_batch.shape[0]]
        
        # 计算分类损失
        true_labels = torch.tensor(y_batch[:, -1], dtype=torch.long, device=self.device)
        classification_loss = criterion(main_output, true_labels)
        
        # 总损失
        total_loss_batch = classification_loss + 0.1 * domain_loss if isinstance(domain_loss, torch.Tensor) else classification_loss
        
        # 反向传播
        total_loss_batch.backward()
        optimizer.step()
        
        # 计算准确率
        _, predicted = torch.max(main_output.data, 1)
        total += true_labels.size(0)
        correct += (predicted == true_labels).sum().item()
        
        return total_loss_batch.item(), 100 * correct / total
    
    def evaluate(self, model, X_test, y_test, H):
        """评估模型"""
        model.eval()
        correct = 0
        total = 0
        all_predictions = []
        all_true_labels = []
        
        with torch.no_grad():
            # 分批处理测试数据
            batch_size = 8
            for i in range(0, len(X_test), batch_size):
                X_batch = X_test[i:i+batch_size]
                y_batch = y_test[i:i+batch_size]
                
                # 准备数据
                hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y = prepare_batch_data(
                    X_batch, H, self.device
                )
                
                # 前向传播
                outputs = model(hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y)
                
                if isinstance(outputs, tuple):
                    main_output = outputs[0]
                else:
                    main_output = outputs
                
                # 处理维度不匹配
                if main_output.shape[0] != X_batch.shape[0]:
                    repeat_times = X_batch.shape[0] // main_output.shape[0] + 1
                    main_output = main_output.repeat(repeat_times, 1)[:X_batch.shape[0]]
                
                # 预测
                probabilities = torch.softmax(main_output, dim=1)
                predicted = torch.argmax(probabilities, dim=1)
                
                true_labels = torch.tensor(y_batch[:, -1], dtype=torch.long)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_true_labels.extend(true_labels.numpy())
                
                total += true_labels.size(0)
                correct += (predicted.cpu() == true_labels).sum().item()
        
        accuracy = 100 * correct / total
        return accuracy, all_predictions, all_true_labels
    
    def run_cross_subject_experiment(self):
        """运行跨被试实验"""
        print("=" * 60)
        print("SEED-V 跨被试情感识别实验")
        print("=" * 60)
        
        # 定义被试分组
        all_subjects = list(range(1, 17))  # 16个被试
        results = []
        
        # 对每个被试作为测试集进行实验
        for test_subject in all_subjects:
            train_subjects = [s for s in all_subjects if s != test_subject]
            
            print(f"\n{'='*40}")
            print(f"测试被试 {test_subject}")
            print(f"{'='*40}")
            
            # 加载数据
            X_train, y_train, X_test, y_test, H = self.load_cross_subject_data(
                train_subjects, test_subject
            )
            
            # 创建模型
            model = self.create_model()
            
            # 定义优化器和损失函数
            optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
            criterion = nn.CrossEntropyLoss()
            
            # 训练参数
            epochs = 15
            batch_size = 8  # 减小batch size避免内存问题
            
            print(f"开始训练 {epochs} 个epoch...")
            
            # 训练循环
            for epoch in range(epochs):
                # 随机打乱训练数据
                indices = np.random.permutation(len(X_train))
                
                epoch_loss = 0
                epoch_acc = 0
                num_batches = 0
                
                # 分批训练
                for i in range(0, len(X_train), batch_size):
                    batch_indices = indices[i:i+batch_size]
                    X_batch = X_train[batch_indices]
                    y_batch = y_train[batch_indices]
                    
                    loss, acc = self.train_epoch(model, X_batch, y_batch, H, optimizer, criterion)
                    epoch_loss += loss
                    epoch_acc += acc
                    num_batches += 1
                
                avg_loss = epoch_loss / num_batches
                avg_acc = epoch_acc / num_batches
                
                if (epoch + 1) % 5 == 0:
                    print(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}, Acc={avg_acc:.1f}%")
            
            # 测试
            print("开始测试...")
            test_acc, predictions, true_labels = self.evaluate(model, X_test, y_test, H)
            
            print(f"测试被试 {test_subject} 准确率: {test_acc:.1f}%")
            results.append({
                'test_subject': test_subject,
                'accuracy': test_acc,
                'predictions': predictions,
                'true_labels': true_labels
            })
        
        # 输出总体结果
        print(f"\n{'='*60}")
        print("跨被试实验结果汇总")
        print(f"{'='*60}")
        
        accuracies = [r['accuracy'] for r in results]
        avg_accuracy = np.mean(accuracies)
        std_accuracy = np.std(accuracies)
        
        print(f"平均准确率: {avg_accuracy:.1f}% ± {std_accuracy:.1f}%")
        print(f"最高准确率: {max(accuracies):.1f}%")
        print(f"最低准确率: {min(accuracies):.1f}%")
        
        print("\n各被试详细结果:")
        for r in results:
            print(f"被试 {r['test_subject']:2d}: {r['accuracy']:5.1f}%")
        
        return results

def main():
    """主函数"""
    trainer = CrossSubjectTrainer()
    results = trainer.run_cross_subject_experiment()
    
    print("\n实验完成！")
    print("注：模型仍然使用超图结构，域适应是在图卷积特征提取之后进行的。")

if __name__ == "__main__":
    main()