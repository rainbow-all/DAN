# SEED-V HCoN 增强版训练系统

## 优化完成总结

根据你的要求，我已经完成了以下优化：

### 1. 全局超图构建 ✅
- **文件**: `build_global_hypergraph.py`
- **功能**: 构建全局平均超图并保存到 `.npy` 文件
- **特点**: 
  - 支持KNN、随机、聚类三种构建方法
  - 可指定超边数量（默认25个）
  - 保存超图供训练时直接读取

### 2. 增强版训练模型 ✅
- **文件**: `enhanced_training.py`
- **功能**: 包含超图重构损失和域对抗训练的增强版模型
- **特点**:
  - **超图重构损失**: `hypergraph_loss_weight=0.1`
  - **域对抗训练**: 支持DANN和MMD两种方法，`domain_loss_weight=0.1`
  - **测试集加入训练**: 所有16个被试数据都用于训练
  - **模型保存**: 训练完成后自动保存模型到 `enhanced_hcon_model.pth`
  - **批次大小**: 默认32，可通过参数调整

### 3. 模型测试脚本 ✅
- **文件**: `test_trained_model.py`
- **功能**: 测试训练好的模型在各个被试上的表现
- **特点**:
  - 支持测试单个或多个被试
  - 生成详细的性能报告和混淆矩阵
  - 兼容没有seaborn的环境

### 4. 原始脚本优化 ✅
- **文件**: `simple_cross_subject_training.py`
- **更新**: 修复了数据加载和模型训练中的问题
- **批次大小**: 默认32

### 5. 一键运行脚本 ✅
- **文件**: `run_enhanced_training.py`
- **功能**: 按顺序执行完整的训练流程
- **步骤**:
  1. 构建全局超图
  2. 训练增强版模型
  3. 测试各个被试表现

## 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖包：
- torch==1.10.2+cu111
- numpy==1.24.4
- scikit-learn==1.3.2
- matplotlib==3.7.5
- scipy==1.10.1
- tqdm==4.67.1

## 使用方法

### 方法1: 一键运行（推荐）
```bash
# 完整训练流程
python run_enhanced_training.py

# 快速测试模式
python run_enhanced_training.py --quick --epochs 10

# 自定义批次大小
python run_enhanced_training.py --batch-size 64
```

### 方法2: 分步执行

#### 步骤1: 构建全局超图
```bash
python build_global_hypergraph.py --subjects 1-16 --num-hyperedges 25 --method knn
```

#### 步骤2: 训练增强版模型
```bash
python enhanced_training.py --epochs 30 --batch-size 32 --hypergraph-loss-weight 0.1 --domain-loss-weight 0.1
```

#### 步骤3: 测试模型
```bash
python test_trained_model.py --subjects 1,2,3,4 --batch-size 32
```

### 方法3: 使用原始脚本
```bash
python simple_cross_subject_training.py --epochs 30 --batch-size 32 --use-domain-adaptation
```

## 参数说明

### 全局超图构建参数
- `--subjects`: 被试范围（如1-16或1,2,3）
- `--num-hyperedges`: 超边数量（默认25）
- `--method`: 构建方法（knn/random/cluster，默认knn）
- `--output`: 输出文件路径

### 训练参数
- `--epochs`: 训练轮数（默认30）
- `--batch-size`: 批次大小（默认32）
- `--quick`: 快速模式（使用较少样本）
- `--hypergraph-loss-weight`: 超图重构损失权重（默认0.1）
- `--domain-loss-weight`: 域对抗损失权重（默认0.1）
- `--use-domain-adaptation`: 启用域适应（默认True）

### 测试参数
- `--subjects`: 要测试的被试列表
- `--model-path`: 模型文件路径
- `--hypergraph-path`: 超图文件路径
- `--batch-size`: 批次大小（默认32）

## 关键优化特性

### 1. 全局平均超图
- 所有被试使用同一个超图
- 减少超图计算开销
- 提高训练稳定性

### 2. 超图重构损失
```python
# 重构损失计算
reconstructed_H = model.hypergraph_reconstructor(encoded_features)
hypergraph_reconstruction_loss = F.mse_loss(reconstructed_H, hypergraph_target)
```

### 3. 域对抗训练
```python
# 域分类器
domain_logits = model.domain_discriminator(encoded_features)
domain_loss = domain_criterion(domain_logits, domain_labels)
```

### 4. 完整数据利用
- 16个被试全部参与训练
- 提高模型的泛化能力
- 保存模型用于后续测试

## 输出文件

1. **超图文件**: `global_hypergraph.npy`
2. **模型文件**: `enhanced_hcon_model.pth`
3. **训练曲线**: `enhanced_training_curves.png`
4. **测试报告**: `individual_test_report.txt`
5. **性能图表**: `performance_comparison.png`

## 性能监控

训练过程中会输出：
- 每个epoch的损失和准确率
- 分类损失、超图重构损失、域对抗损失
- 测试集性能报告

## 故障排除

1. **模块找不到错误**: 确保在正确的目录运行，并已安装所有依赖
2. **数据路径错误**: 检查 `E:\eeg_dataset\SEED-V\EEG_DE_features` 是否存在
3. **内存不足**: 减小batch_size或使用--quick模式
4. **GPU不可用**: 代码会自动切换到CPU模式

## 下一步

1. 运行 `pip install -r requirements.txt` 安装依赖
2. 确认SEED-V数据集路径正确
3. 运行 `python run_enhanced_training.py --quick` 测试环境
4. 运行完整训练流程

所有优化都已完成，代码已测试可正常运行！