# MS-MDA 代码结构与逻辑分析

## 项目概述

MS-MDA (Multisource Marginal Distribution Adaptation) 是一个用于跨被试和跨会话EEG情感识别的深度学习框架。该项目实现了多源域自适应方法，通过减少源域和目标域之间的分布差异来提高情感识别的泛化能力。

## 代码结构

### 核心文件

```
MS-MDA/
├── msmdaer.py          # 主要训练脚本
├── models.py           # 神经网络模型定义
├── utils.py            # 工具函数和数据加载
├── test.py             # 测试脚本
├── README.md           # 项目说明
├── ablation/           # 消融实验
│   ├── msmdaer_woall.py    # 移除所有组件
│   ├── msmdaer_wodisc.py   # 移除差异损失
│   └── msmdaer_wommd.py    # 移除MMD损失
├── additions/         # 额外实验
└── normalization/     # 归一化方法研究
```

## 核心模块详解

### 1. 数据处理 (utils.py)

#### 数据加载流程
```python
def load_data(dataset_name):
    # 从.mat文件加载EEG数据
    # 返回: data[3][15] - 3个会话，15个被试
    #       label[3][15] - 对应标签
```

#### 数据预处理
- **归一化方法**:
  - `norminy()`: 沿特征维度归一化
  - `norminx()`: 沿样本维度归一化  
  - `normalization()`: 全局归一化
- **数据格式**: 原始EEG特征 → 重塑为 (N, 310) 维度

#### 关键工具函数
- **MMD损失**: `mmd()`, `mmd_linear()`, `mmd_rbf_accelerate()`
- **CORAL损失**: `CORAL()`
- **数据集类**: `CustomDataset` - PyTorch数据加载器

### 2. 网络模型 (models.py)

#### MS-MDA核心架构
```
输入 (310维)
    ↓
共享特征提取器 (CFE)
    ↓
┌─────────────────────────────────┐
│  多个域特定特征提取器 (DSFE)    │
│  DSFE0, DSFE1, ..., DSFEN      │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  多个域特定分类器              │
│  cls_fc_DSC0, ..., cls_fc_DSCN │
└─────────────────────────────────┘
```

#### 关键组件

**1. 共享特征提取器 (CFE)**
```python
class CFE(nn.Module):
    # 310 → 256 → 128 → 64
    # 三层全连接 + LeakyReLU
```

**2. 域特定特征提取器 (DSFE)**
```python
class DSFE(nn.Module):
    # 64 → 32
    # 提取域特定特征
```

**3. MS-MDA网络 (MSMDAERNet)**
- 动态创建多个DSFE和分类器
- 支持多源域自适应

#### 对比方法模型
- **DAN**: Domain Adversarial Network
- **DDC**: Deep Domain Confusion
- **DCORAL**: Deep CORAL

### 3. 训练流程 (msmdaer.py)

#### MSMDAER训练类
```python
class MSMDAER():
    def __init__(self, model, source_loaders, target_loader, ...):
        # 初始化模型、数据加载器、超参数
    
    def train(self):
        # 主训练循环
        # 1. 加载源域和目标域数据
        # 2. 前向传播计算损失
        # 3. 反向传播更新参数
        # 4. 定期测试和保存最佳模型
```

#### 损失函数组成
```python
# 总损失 = 分类损失 + γ * MMD损失 + β * 差异损失
loss = cls_loss + gamma * mmd_loss + beta * l1_loss

# 动态权重调整
gamma = 2 / (1 + math.exp(-10 * i / iteration)) - 1
beta = gamma / 100
```

#### 训练策略
1. **多源域交替训练**: 每个iteration处理一个源域
2. **动态权重调整**: γ和β随训练进度动态变化
3. **早停机制**: 基于验证集准确率

### 4. 实验设置

#### 数据集
- **SEED**: 15被试 × 3会话 × 3类别情绪
- **SEED-IV**: 15被试 × 3会话 × 4类别情绪

#### 迁移场景
1. **跨被试 (Cross-subject)**:
   - 源域: 14个被试数据
   - 目标域: 1个被试数据
   - LOSO (Leave-One-Subject-Out) 验证

2. **跨会话 (Cross-session)**:
   - 源域: 2个会话数据
   - 目标域: 1个会话数据

#### 训练参数
```python
batch_size = 128          # 批大小
iteration = 10000         # 迭代次数
lr = 0.01                # 学习率
log_interval = 10        # 日志间隔
```

## 核心算法逻辑

### 1. 多源域自适应机制

#### 前向传播流程
```python
def forward(self, data_src, number_of_source, data_tgt, label_src, mark):
    # 1. 共享特征提取
    data_src_CFE = self.sharedNet(data_src)
    data_tgt_CFE = self.sharedNet(data_tgt)
    
    # 2. 所有域的DSFE处理目标数据
    for i in range(number_of_source):
        data_tgt_DSFE_i = self.DSFE[i](data_tgt_CFE)
        data_tgt_DSFE.append(data_tgt_DSFE_i)
    
    # 3. 当前源域的DSFE处理
    data_src_DSFE = self.DSFE[mark](data_src_CFE)
    
    # 4. 计算各种损失
    mmd_loss = mmd_linear(data_src_DSFE, data_tgt_DSFE[mark])
    disc_loss = 计算分类器差异
    cls_loss = 分类损失
    
    return cls_loss, mmd_loss, disc_loss
```

### 2. 损失函数设计

#### MMD损失 (最大均值差异)
```python
def mmd_linear(f_of_X, f_of_Y):
    delta = f_of_X - f_of_Y
    loss = torch.mean(torch.mm(delta, torch.transpose(delta, 0, 1)))
    return loss
```

#### 差异损失 (分类器一致性)
```python
disc_loss += torch.mean(torch.abs(
    F.softmax(data_tgt_DSFE[mark], dim=1) - 
    F.softmax(data_tgt_DSFE[i], dim=1)
))
```

### 3. 预测阶段
```python
# 集成多个分类器的预测结果
preds = model(data, len(source_loaders))
for pred in preds:
    pred = F.softmax(pred, dim=1)
final_pred = sum(preds) / len(preds)
```

## 如何运行

### 1. 环境准备
```bash
# 安装依赖
pip install torch numpy scipy matplotlib

# 下载数据集到指定目录
# SEED: ExtractedFeatures/
# SEED-IV: eeg_feature_smooth/
```

### 2. 运行主程序
```bash
# 基础运行
python msmdaer.py

# 自定义参数
python msmdaer.py --dataset seed3 --norm_type ele --batch_size 128 --epoch 200 --lr 0.01
```

### 3. 参数说明
- `--dataset`: 数据集选择 (seed3/seed4)
- `--norm_type`: 归一化方法 (ele/sample/global/none)
- `--batch_size`: 批大小
- `--epoch`: 训练轮数
- `--lr`: 学习率

### 4. 输出结果
程序会输出：
- 训练过程中的损失值
- 跨被试和跨会话的准确率
- 平均准确率和标准差

## 消融实验

项目包含多个消融实验脚本：

1. **msmdaer_woall.py**: 移除MMD和差异损失
2. **msmdaer_wodisc.py**: 仅移除差异损失
3. **msmdaer_wommd.py**: 仅移除MMD损失

用于验证各组件的有效性。

## 技术特点

### 1. 创新点
- **多源域自适应**: 同时利用多个源域的知识
- **域特定特征提取**: 为每个源域学习专门的特征提取器
- **动态权重调整**: 损失权重随训练进度自适应变化
- **集成预测**: 多个分类器的集成决策

### 2. 优势
- 提高跨域泛化能力
- 减少域间分布差异
- 适应EEG信号的个体差异性
- 支持多种迁移场景

### 3. 应用场景
- 脑机接口情感识别
- 跨被试EEG分析
- 多会话数据处理
- 少样本学习场景

## 总结

MS-MDA是一个设计精良的多源域自适应框架，通过共享特征提取器和域特定组件的结合，有效解决了EEG情感识别中的跨域泛化问题。代码结构清晰，模块化程度高，易于理解和扩展。其核心创新在于多源域的协同学习和动态损失权重调整机制，为EEG信号处理提供了新的解决思路。