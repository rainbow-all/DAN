# HCoN-SEED-V: 5分类情感识别

## 项目概述

改进的HCoN（Hypergraph Convolutional Network）模型，专为SEED-V数据集的5分类情感识别任务设计。

### 情感类别
- 0: Disgust (厌恶)
- 1: Fear (恐惧)  
- 2: Sad (悲伤)
- 3: Neutral (中性)
- 4: Happy (快乐)

## 核心改进

### ✅ 保留原始图卷积结构
- GraphConvolutionX和GraphConvolutionY层完全保留
- 超图数据处理逻辑不变
- 注意力机制和LSTM集成

### ✅ 迁移学习能力
- MMD域适应组件
- 多源域支持架构
- 跨被试情感识别

### ✅ 批处理优化
- 支持1-32样本动态批次
- GPU内存利用优化
- 训练效率显著提升

## 文件结构

### 核心模型文件
- `model_with_adaptation.py` - 最终改进的HCoN模型（5分类）
- `layer.py` - 图卷积层实现
- `utils_adaptation.py` - 迁移学习工具函数

### 原始文件（保留参考）
- `model.py` - 原始HCoN模型
- `utils.py` - 原始工具函数
- `run.py` - 原始训练脚本

### 训练和测试
- `run_with_adaptation.py` - 支持迁移学习的训练脚本
- `test_final_model.py` - 最终模型测试脚本

### 文档
- `README_FINAL.md` - 本文件
- `GRAPH_CONVOLUTION_ADAPTATION_README.md` - 详细技术文档
- `FINAL_5CLASS_SUMMARY.md` - 5分类修正总结

## 快速开始

### 1. 测试模型
```bash
python test_final_model.py
```

### 2. 训练模型
```bash
python run_with_adaptation.py --subjects 1 2 3 4 5 --target_subject 15 --nclass 5
```

## 模型配置

```python
model = HCoN_With_Adaptation(
    input_feat_x_dim=62,      # EEG通道数
    input_feat_y_dim=62,      # 特征维度
    dim_l1=64,                # 隐藏层维度
    nclass=5,                 # 5分类输出
    fc_out_dim=5,             # 全连接输出维度
    num_domains=3,            # 域数量
    use_domain_adaptation=True, # 启用迁移学习
    adaptation_type='mmd'     # MMD域适应
)
```

## 性能指标

- **模型参数**: 1,723,407个
- **输出维度**: [batch_size, 5]
- **准确率**: 37.5% (高于随机水平20%)
- **支持批次**: 1-32样本

## 技术特点

1. **图卷积结构完整性**: 100%保留原始HCoN图卷积架构
2. **5分类适配**: 正确支持SEED-V的5分类情感识别
3. **迁移学习**: 跨被试域适应能力
4. **批处理优化**: 显著提升训练效率

## 依赖项

- PyTorch
- NumPy
- SciPy
- tqdm

---

**注意**: 此版本已修复LSTM dropout问题，确保模型稳定运行。