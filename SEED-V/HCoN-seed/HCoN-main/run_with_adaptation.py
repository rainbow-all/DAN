#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HCoN with Graph Convolution and Transfer Learning
保留图卷积结构，添加迁移学习和批处理功能的训练脚本
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import argparse
import os
from tqdm import tqdm

from model_with_adaptation import HCoN_With_Adaptation, MultiSourceHCoN_Adaptation
from utils_adaptation import (
    seed_everything, load_seed_data, create_domain_splits, 
    prepare_batch_data, EarlyStopping, evaluate_model,
    create_synthetic_batch_data
)

class SEEDDataset:
    """SEED数据集包装器"""
    def __init__(self, subjects, seq_len=5):
        self.subjects = subjects
        self.seq_len = seq_len
        self.data = []
        self.labels = []
        self.hypergraphs = []
        
        # 加载所有被试数据
        for subject_id in subjects:
            X, y, H = load_seed_data(subject_id=subject_id, seq_len=seq_len)
            self.data.append(X)
            self.labels.append(y)
            self.hypergraphs.append(H)
        
        # 合并数据
        if len(self.data) > 1:
            self.X = np.concatenate(self.data, axis=0)
            self.y = np.concatenate(self.labels, axis=0)
        else:
            self.X = self.data[0]
            self.y = self.labels[0]
        
        # 使用第一个超图（在实际应用中可能需要更复杂的处理）
        self.H = self.hypergraphs[0]
        
        print(f"Loaded {len(self.subjects)} subjects, total samples: {self.X.shape[0]}")
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.H

def train_single_domain(model, dataloader, optimizer, device, adaptation_weight=0.1):
    """训练单域模型"""
    model.train()
    total_loss = 0
    classification_loss = 0
    domain_loss_total = 0
    
    for batch_idx, (X_batch, y_batch, H_data) in enumerate(dataloader):
        optimizer.zero_grad()
        
        # 准备数据
        hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y = prepare_batch_data(
            X_batch, H_data, device
        )
        
        # 前向传播
        outputs, domain_loss, features = model(
            hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y,
            domain_id=0, return_features=True
        )
        
        # 分类损失
        y_true = y_batch[:, -1]  # 使用最后一个时间步的标签
        cls_loss = F.cross_entropy(outputs, y_true)
        
        # 总损失
        total_loss_batch = cls_loss + adaptation_weight * domain_loss
        
        # 反向传播
        total_loss_batch.backward()
        optimizer.step()
        
        total_loss += total_loss_batch.item()
        classification_loss += cls_loss.item()
        domain_loss_total += domain_loss.item()
    
    return total_loss / len(dataloader), classification_loss / len(dataloader), domain_loss_total / len(dataloader)

def train_multi_source(model, source_loaders, optimizer, device, adaptation_weight=0.1):
    """训练多源域模型"""
    model.train()
    total_loss = 0
    
    # 随机选择一个源域进行训练
    domain_id = np.random.randint(len(source_loaders))
    dataloader = source_loaders[domain_id]
    
    for batch_idx, (X_batch, y_batch, H_data) in enumerate(dataloader):
        optimizer.zero_grad()
        
        # 准备数据
        hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y = prepare_batch_data(
            X_batch, H_data, device
        )
        
        # 前向传播
        outputs, domain_loss, features = model(
            hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y,
            mode='train', source_domain_id=domain_id
        )
        
        # 分类损失
        y_true = y_batch[:, -1]
        cls_loss = F.cross_entropy(outputs, y_true)
        
        # 总损失
        total_loss_batch = cls_loss + adaptation_weight * domain_loss
        
        # 反向传播
        total_loss_batch.backward()
        optimizer.step()
        
        total_loss += total_loss_batch.item()
    
    return total_loss / len(dataloader)

def main():
    parser = argparse.ArgumentParser(description='HCoN with Graph Convolution and Transfer Learning')
    parser.add_argument('--subjects', type=int, nargs='+', default=[1, 2, 3, 4, 5],
                        help='Source subject IDs')
    parser.add_argument('--target_subject', type=int, default=15,
                        help='Target subject ID')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--adaptation_type', type=str, default='mmd',
                        choices=['mmd', 'dann'], help='Domain adaptation type')
    parser.add_argument('--multi_source', action='store_true',
                        help='Use multi-source adaptation')
    parser.add_argument('--adaptation_weight', type=float, default=0.1,
                        help='Domain adaptation loss weight')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use')
    
    args = parser.parse_args()
    
    # 设置随机种子
    seed_everything(args.seed)
    
    # 设备设置
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建域划分
    source_domains, target_domain = create_domain_splits(args.subjects, args.target_subject)
    print(f"Source domains: {source_domains}")
    print(f"Target domain: {target_domain}")
    
    # 加载数据
    print("Loading data...")
    source_datasets = []
    source_loaders = []
    
    for subject_id in source_domains:
        dataset = SEEDDataset([subject_id], seq_len=5)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
        source_datasets.append(dataset)
        source_loaders.append(loader)
    
    # 目标域数据
    target_dataset = SEEDDataset(target_domain, seq_len=5)
    target_loader = DataLoader(target_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 创建模型
    print("Creating model...")
    model_params = {
        'input_feat_x_dim': 62,
        'input_feat_y_dim': 62,
        'dim_l1': 64,
        'nclass': 3,  # 3类情感
        'fc_out_dim': 3,
        'num_domains': len(source_domains) + 1,
        'use_domain_adaptation': True,
        'adaptation_type': args.adaptation_type
    }
    
    if args.multi_source:
        model = MultiSourceHCoN_Adaptation(
            num_source_domains=len(source_domains),
            adaptation_type=args.adaptation_type,
            **{k: v for k, v in model_params.items() if k not in ['num_domains', 'use_domain_adaptation', 'adaptation_type']}
        )
    else:
        model = HCoN_With_Adaptation(**model_params)
    
    model = model.to(device)
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    # 早停
    early_stopping = EarlyStopping(patience=10, verbose=True)
    
    # 训练循环
    print("Starting training...")
    best_acc = 0.0
    
    for epoch in range(args.epochs):
        # 训练阶段
        if args.multi_source:
            train_loss = train_multi_source(
                model, source_loaders, optimizer, device, args.adaptation_weight
            )
        else:
            # 单源域训练，使用第一个源域
            train_loss, cls_loss, dom_loss = train_single_domain(
                model, source_loaders[0], optimizer, device, args.adaptation_weight
            )
            print(f"Epoch {epoch+1}/{args.epochs}: Train Loss: {train_loss:.4f}, "
                  f"Cls Loss: {cls_loss:.4f}, Dom Loss: {dom_loss:.4f}")
        
        # 验证阶段
        val_loss, val_acc = evaluate_model(model, target_loader, device)
        print(f"Validation Loss: {val_loss:.4f}, Accuracy: {val_acc:.2f}%")
        
        # 更新最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_model_with_adaptation.pth')
            print(f"New best accuracy: {best_acc:.2f}%")
        
        # 早停检查
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping")
            break
        
        # 更新学习率
        scheduler.step()
    
    # 测试最佳模型
    print("Loading best model for testing...")
    if args.multi_source:
        best_model = MultiSourceHCoN_Adaptation(
            num_source_domains=len(source_domains),
            adaptation_type=args.adaptation_type,
            **{k: v for k, v in model_params.items() if k not in ['num_domains', 'use_domain_adaptation', 'adaptation_type']}
        )
    else:
        best_model = HCoN_With_Adaptation(**model_params)
    
    best_model.load_state_dict(torch.load('best_model_with_adaptation.pth'))
    best_model = best_model.to(device)
    
    test_loss, test_acc = evaluate_model(best_model, target_loader, device)
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    
    # 保存结果
    results = {
        'best_accuracy': best_acc,
        'test_accuracy': test_acc,
        'model_params': model_params,
        'training_args': vars(args)
    }
    
    np.save('training_results_with_adaptation.npy', results)
    print("Training completed successfully!")

if __name__ == "__main__":
    main()