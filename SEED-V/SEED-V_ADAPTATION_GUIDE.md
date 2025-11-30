# MS-MDA 适配 SEED-V 数据集指南

## 概述

SEED-V 数据集相比 SEED 和 SEED-IV 有以下主要差异：
- **被试数量**: 16个被试（1_123.npz 到 16_123.npz）
- **情感类别**: 5类情感（Disgust, Fear, Sad, Neutral, Happy）
- **数据格式**: .npz文件，包含pickle序列化的data和label
- **数据结构**: 每个文件包含45个trial（3会话×15trial）

## 数据格式分析

### SEED-V 数据结构
```python
# 文件命名: {subject_id}_123.npz
# 例如: 1_123.npz, 2_123.npz, ..., 16_123.npz

# 数据加载方式
data_npz = np.load('1_123.npz')
data = pickle.loads(data_npz['data'])    # 字典，键为0-44
label = pickle.loads(data_npz['label'])  # 字典，键为0-44

# 键值映射
# 0-14:   Session 1, Trial 1-15
# 15-29:  Session 2, Trial 1-15  
# 30-44:  Session 3, Trial 1-15

# 情感标签映射
label_dict = {0:'Disgust', 1:'Fear', 2:'Sad', 3:'Neutral', 4:'Happy'}
```

### 与现有数据集对比

| 特征 | SEED | SEED-IV | SEED-V |
|------|------|---------|--------|
| 被试数量 | 15 | 15 | 16 |
| 情感类别 | 3 | 4 | 5 |
| 会话数量 | 3 | 3 | 3 |
| 每会话trial | 15 | 24 | 15 |
| 数据格式 | .mat | .mat | .npz |

## 适配方案

### 1. 修改 utils.py

#### 1.1 添加数据集路径配置
```python
# 在 utils.py 开头添加
dataset_path = {
    'seed4': 'eeg_feature_smooth', 
    'seed3': 'ExtractedFeatures',
    'seed5': 'E:\\eeg_dataset\\SEED-V\\EEG_DE_features'  # 新增SEED-V路径
}
```

#### 1.2 修改标签和试验数量函数
```python
def get_number_of_label_n_trial(dataset_name):
    '''
    修改此函数以支持SEED-V
    '''
    # 现有代码保持不变...
    label_seed4 = [[1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
                   [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
                   [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0]]
    label_seed3 = [[2, 1, 0, 0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0],
                   [2, 1, 0, 0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0],
                   [2, 1, 0, 0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0]]
    
    # 新增SEED-V标签（根据实际数据确定）
    # 这里需要根据实际数据文件中的标签分布来确定
    label_seed5 = [
        # Session 1: 15 trials
        [4, 1, 3, 2, 0, 4, 1, 3, 2, 0, 4, 1, 3, 2, 0],
        # Session 2: 15 trials  
        [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
        # Session 3: 15 trials
        [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0]
    ]
    
    if dataset_name == 'seed3':
        label = 3
        trial = 15
        return trial, label, label_seed3
    elif dataset_name == 'seed4':
        label = 4
        trial = 24
        return trial, label, label_seed4
    elif dataset_name == 'seed5':  # 新增SEED-V支持
        label = 5
        trial = 15
        return trial, label, label_seed5
    else:
        print('Unexpected dataset name')
```

#### 1.3 添加SEED-V数据加载函数
```python
def load_seed5_data():
    '''
    加载SEED-V数据
    返回: data[3][16], label[3][16]
    '''
    path = dataset_path['seed5']
    data = [([0] * 16) for i in range(3)]  # 3 sessions, 16 subjects
    label = [([0] * 16) for i in range(3)]
    
    # 遍历所有被试文件
    for subject_id in range(1, 17):  # 1-16
        file_path = f"{path}\\{subject_id}_123.npz"
        data_npz = np.load(file_path)
        subject_data = pickle.loads(data_npz['data'])
        subject_label = pickle.loads(data_npz['label'])
        
        # 按会话组织数据
        for session_id in range(3):
            session_data = []
            session_label = []
            
            for trial_idx in range(15):  # 每会话15个trial
                key = session_id * 15 + trial_idx
                trial_data = subject_data[key]  # 假设已经是正确格式
                trial_label = subject_label[key][0]
                
                session_data.append(trial_data)
                session_label.append(trial_label)
            
            # 重塑数据格式
            reshaped_data, reshaped_label = reshape_data(session_data, session_label)
            data[session_id][subject_id-1] = reshaped_data
            label[session_id][subject_id-1] = reshaped_label
    
    return np.array(data), np.array(label)
```

#### 1.4 修改主加载函数
```python
def load_data(dataset_name):
    '''
    修改主数据加载函数
    '''
    if dataset_name in ['seed3', 'seed4']:
        # 保持原有逻辑
        path, allmats = get_allmats_name(dataset_name)
        data = [([0] * 15) for i in range(3)]
        label = [([0] * 15) for i in range(3)]
        # ... 原有代码 ...
    elif dataset_name == 'seed5':
        # 使用新的SEED-V加载函数
        return load_seed5_data()
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
```

### 2. 修改模型参数

#### 2.1 修改 models.py
```python
# 在MSMDAERNet类中修改默认参数
class MSMDAERNet(nn.Module):
    def __init__(self, pretrained=False, number_of_source=16, number_of_category=5):  # 修改默认值
        super(MSMDAERNet, self).__init__()
        # ... 其余代码保持不变 ...
```

#### 2.2 修改其他模型类
```python
# 同样修改DAN、DDC、DeepCoral等模型的默认参数
class DAN(nn.Module):
    def __init__(self, pretrained=False, number_of_category=5):  # 修改为5类
        # ...

class DDC(nn.Module):
    def __init__(self, pretrained=False, number_of_category=5):  # 修改为5类
        # ...

class DeepCoral(nn.Module):
    def __init__(self, pretrained=False, number_of_category=5):  # 修改为5类
        # ...
```

### 3. 修改训练脚本

#### 3.1 修改 msmdaer.py
```python
# 在__main__部分添加对SEED-V的支持
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MS-MDAER parameters')
    parser.add_argument('--dataset', type=str, default='seed3',
                        help='the dataset used for MS-MDAER, "seed3", "seed4", or "seed5"')
    # ... 其余参数保持不变 ...
    
    dataset_name = args.dataset
    bn = args.norm_type

    # 数据准备
    print('Model name: MS-MDAER. Dataset name: ', dataset_name)
    data, label = utils.load_data(dataset_name)
    
    # 对于SEED-V，需要调整迭代次数计算
    if dataset_name == 'seed5':
        iteration = math.ceil(epoch * 3394 / batch_size)  # 根据实际数据量调整
    elif dataset_name == 'seed3':
        iteration = math.ceil(epoch * 3394 / batch_size)
    elif dataset_name == 'seed4':
        iteration = math.ceil(epoch * 820 / batch_size)
    else:
        iteration = 5000
```

#### 3.2 修改跨被试函数
```python
def cross_subject(data, label, session_id, subject_id, category_number, batch_size, iteration, lr, momentum, log_interval):
    # 对于SEED-V，需要调整被试数量
    one_session_data, one_session_label = copy.deepcopy(data[session_id]), copy.deepcopy(label[session_id])
    
    if len(one_session_data) == 16:  # SEED-V
        train_idxs = list(range(16))
        del train_idxs[subject_id]
        test_idx = subject_id
    else:  # 原有逻辑
        train_idxs = list(range(15))
        del train_idxs[subject_id]
        test_idx = subject_id
    
    # ... 其余逻辑保持不变 ...
```

### 4. 创建适配脚本

#### 4.1 创建 seed5_adapter.py
```python
#!/usr/bin/env python3
"""
SEED-V数据集适配脚本
用于验证数据加载和格式转换是否正确
"""

import numpy as np
import pickle
import utils
import matplotlib.pyplot as plt

def verify_seed5_data():
    """验证SEED-V数据加载"""
    print("验证SEED-V数据加载...")
    
    # 测试单个文件加载
    data_npz = np.load('E:\\eeg_dataset\\SEED-V\\EEG_DE_features\\1_123.npz')
    data = pickle.loads(data_npz['data'])
    label = pickle.loads(data_npz['label'])
    
    print(f"数据形状: {len(data)} trials")
    print(f"标签形状: {len(label)} trials")
    
    # 检查第一个trial
    first_trial = data[0]
    first_label = label[0][0]
    print(f"第一个trial数据形状: {first_trial.shape}")
    print(f"第一个trial标签: {first_label}")
    
    # 统计标签分布
    label_counts = {}
    for i in range(45):
        lbl = label[i][0]
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
    
    print("标签分布:", label_counts)
    
    return True

def test_data_loading():
    """测试完整数据加载"""
    print("测试完整SEED-V数据加载...")
    
    try:
        data, label = utils.load_data('seed5')
        print(f"数据形状: {data.shape}")  # 应为 (3, 16, ...)
        print(f"标签形状: {label.shape}") # 应为 (3, 16, ...)
        
        # 检查第一个被试第一个会话
        sample_data = data[0][0]
        sample_label = label[0][0]
        print(f"样本数据形状: {sample_data.shape}")
        print(f"样本标签形状: {sample_label.shape}")
        
        return True
    except Exception as e:
        print(f"数据加载失败: {e}")
        return False

if __name__ == '__main__':
    verify_seed5_data()
    test_data_loading()
```

### 5. 运行指南

#### 5.1 数据准备
```bash
# 确保数据路径正确
E:\eeg_dataset\SEED-V\EEG_DE_features\
├── 1_123.npz
├── 2_123.npz
├── ...
└── 16_123.npz
```

#### 5.2 运行命令
```bash
# 基础运行
python msmdaer.py --dataset seed5 --norm_type ele --batch_size 128 --epoch 200 --lr 0.01

# 测试数据加载
python seed5_adapter.py

# 不同归一化方法
python msmdaer.py --dataset seed5 --norm_type sample --batch_size 64 --epoch 100
```

### 6. 注意事项

#### 6.1 数据格式验证
- 确认SEED-V的DE特征维度与现有模型兼容（期望为310维）
- 验证标签映射的正确性
- 检查数据预处理需求

#### 6.2 模型调整
- 分类器输出维度从3/4改为5
- 源域数量从14/15改为16
- 可能需要调整学习率和批次大小

#### 6.3 实验设计
- 跨被试：15个源域 + 1个目标域
- 跨会话：2个源域 + 1个目标域
- 需要重新计算迭代次数

#### 6.4 性能优化
- SEED-V数据量更大，可能需要更多训练时间
- 考虑使用更小的批次大小
- 可能需要调整学习率调度策略

### 7. 预期修改文件清单

1. **utils.py** - 添加SEED-V数据加载逻辑
2. **models.py** - 修改模型默认参数
3. **msmdaer.py** - 更新主训练脚本
4. **test.py** - 更新测试脚本
5. **seed5_adapter.py** - 新增验证脚本

### 8. 验证步骤

1. 运行 `seed5_adapter.py` 验证数据加载
2. 小规模测试训练（减少epoch和iteration）
3. 检查损失函数收敛情况
4. 验证跨被试和跨会话实验设置
5. 与基线方法对比性能

通过以上修改，MS-MDA框架应该能够成功适配SEED-V数据集，实现5类情感的跨域识别任务。