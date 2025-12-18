#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试修复后的代码是否能正常运行
"""

import sys
import os
import numpy as np

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    # 测试导入所有模块
    print("测试导入模块...")
    from utils_adaptation import prepare_batch_data
    from model_with_adaptation import HCoN_With_Adaptation
    from real_hypergraph import create_eeg_hypergraph_from_data
    print("✓ 所有模块导入成功")
    
    # 测试 prepare_batch_data 函数
    print("\n测试 prepare_batch_data 函数...")
    batch_size = 4
    num_nodes = 62
    feat_dim = 5
    X_batch = np.random.randn(batch_size, num_nodes, feat_dim).astype(np.float32)
    H_data = create_eeg_hypergraph_from_data(X_batch.reshape(-1, feat_dim), num_hyperedges=25, method='knn')
    
    # 调用函数并检查返回值数量
    result = prepare_batch_data(X_batch, H_data, device='cpu')
    print(f"✓ prepare_batch_data 返回 {len(result)} 个值")
    
    # 测试模型创建
    print("\n测试模型创建...")
    model = HCoN_With_Adaptation(
        input_feat_x_dim=5,
        input_feat_y_dim=25,
        dim_l1=32,
        nclass=5,
        fc_out_dim=5,
        num_domains=3,
        use_domain_adaptation=False,
        adaptation_type='mmd',
        edge_dim=25,
        num_nodes=62,
        num_bands=5
    )
    print("✓ 模型创建成功")
    
    # 测试前向传播
    print("\n测试前向传播...")
    hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y = result
    
    outputs = model(hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y)
    if isinstance(outputs, tuple):
        print(f"✓ 模型返回 tuple，包含 {len(outputs)} 个元素")
        print(f"  - 主输出形状: {outputs[0].shape}")
    else:
        print(f"✓ 模型返回单个输出，形状: {outputs.shape}")
    
    print("\n🎉 所有测试通过！修复有效。")
    
except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()