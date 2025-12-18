# 增强版SEED-V跨被试迁移学习训练

本项目提供了增强版的SEED-V跨被试迁移学习训练代码，相比原始版本有以下改进：

## 主要改进

1. **全局平均超图**：预先构建全局平均超图，所有训练数据共享同一个超图，避免为每个被试单独构建超图
2. **超图重构损失**：在训练中增加超图重构损失，确保模型能够重构原始超图结构
3. **域对抗训练**：使用梯度反转层进行域对抗训练，提高模型的跨被试泛化能力
4. **全被试训练**：将所有16个被试的数据都用于训练，提高训练数据量
5. **模型保存**：训练完成后保存模型，方便后续测试各个被试
6. **详细测试**：提供专门的测试脚本，可以测试模型在各个被试上的表现

## 文件说明

- `build_global_hypergraph.py` - 构建全局平均超图
- `enhanced_training.py` - 增强版训练脚本（包含超图重构损失和域对抗训练）
- `test_trained_model.py` - 测试训练好的模型在各个被试上的表现
- `run_enhanced_training.py` - 一键运行完整训练流程

## 使用方法

### 快速开始

```bash
# 完整训练流程（推荐）
python run_enhanced_training.py

# 快速模式（用于测试）
python run_enhanced_training.py --quick --epochs 10

# 自定义批次大小
python run_enhanced_training.py --batch-size 64
```

### 分步执行

#### 1. 构建全局平均超图

```bash
python build_global_hypergraph.py --subjects 1-16 --num-hyperedges 25 --method knn
```

参数说明：
- `--subjects`: 被试范围，默认1-16
- `--num-hyperedges`: 超边数量，默认25
- `--method`: 构建方法，可选knn, correlation, distance, clustering

#### 2. 训练增强版模型

```bash
python enhanced_training.py --epochs 30 --batch-size 32 --quick
```

参数说明：
- `--epochs`: 训练轮数，默认30
- `--batch-size`: 批次大小，默认32
- `--quick`: 快速模式，使用较少样本
- `--hypergraph-loss-weight`: 超图重构损失权重，默认0.1
- `--domain-loss-weight`: 域对抗损失权重，默认0.1
- `--use-domain-adaptation`: 启用域适应，默认开启

#### 3. 测试模型在各被试上的表现

```bash
python test_trained_model.py --model-path enhanced_hcon_model.pth --subjects 1-16
```

参数说明：
- `--model-path`: 训练好的模型路径
- `--subjects`: 要测试的被试列表
- `--quick`: 快速测试模式

## 输出文件

训练完成后会生成以下文件：

- `global_hypergraph.npy` - 全局平均超图
- `enhanced_hcon_model.pth` - 训练好的模型
- `enhanced_training_curves.png` - 训练曲线图
- `subject_accuracies.png` - 各被试准确率图
- `combined_confusion_matrix.png` - 混淆矩阵图
- `test_report.txt` - 详细测试报告

## 技术细节

### 超图重构损失

```python
# 超图重构模块
self.hypergraph_reconstructor = nn.Sequential(
    nn.Linear(nclass * num_nodes, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, num_nodes * edge_dim),  # 重构超图
)

# 重构损失计算
hypergraph_reconstructed = self.hypergraph_reconstructor(batch_features)
hypergraph_loss = nn.MSELoss()(hypergraph_reconstructed, target_hypergraph)
```

### 域对抗训练

```python
class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None

# 渐进式梯度反转系数
alpha = 2.0 / (1.0 + np.exp(-10 * epoch / epochs)) - 1
```

### 损失函数组合

```python
# 总损失 = 分类损失 + 超图重构损失 + 域对抗损失
total_loss = (classification_loss + 
             hypergraph_loss_weight * hypergraph_loss + 
             domain_loss_weight * domain_loss)
```

## 性能优化建议

1. **硬件要求**：建议使用GPU训练，CUDA 10.0+
2. **内存优化**：如果内存不足，可以减小batch_size（默认32）
3. **训练速度**：可以使用`--quick`参数进行快速测试
4. **超参数调优**：可以调整损失权重和学习率

## 故障排除

### 常见问题

1. **数据路径错误**
   ```
   FileNotFoundError: SEED-V dataset path not found
   ```
   解决：检查`_find_seedv_path()`函数中的数据路径是否正确

2. **CUDA内存不足**
   ```
   RuntimeError: CUDA out of memory
   ```
   解决：减小batch_size或使用CPU训练

3. **NaN检测**
   ```
   Detected NaN in model outputs
   ```
   解决：调整学习率或检查数据预处理

## 与原版对比

| 特性 | 原版 | 增强版 |
|------|------|--------|
| 超图构建 | 每个被试独立构建 | 全局平均超图 |
| 训练数据 | 15个被试训练，1个测试 | 16个被试全部训练 |
| 损失函数 | 仅分类损失 | 分类+重构+域对抗 |
| 域适应 | MMD | 梯度反转对抗训练 |
| 模型保存 | 不保存 | 自动保存 |
| 测试 | 仅测试被试16 | 可测试所有被试 |

## 引用

如果使用本代码，请引用：
```
@article{hcon_seedv_2024,
  title={Enhanced Cross-Subject Transfer Learning for SEED-V EEG Emotion Recognition},
  author={...},
  journal={...},
  year={2024}
}
```

## 许可证

MIT License