import numpy as np
import scipy.sparse as sp
import torch
import sys
import random
import math
import os
import scipy.io as scio
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split

class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__
    

def seed_everything(seed=2021):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    

def load_data(file_path,i):
    file_path = os.path.join(file_path, i)
    file = scio.loadmat(file_path)
    X = file['feature_matrix']
    # X.shape=(samples,5,62)
    X = np.transpose(X, axes=(0, 2, 1))
    y = file['label_matrix']
    # 获取样本数量
    num_samples = X.shape[0]

    # 生成随机索引
    np.random.seed(42)  # 设置随机种子，确保结果可复现
    shuffle_indices = np.random.permutation(num_samples)

    # 按照相同的随机索引打乱X和y
    X = X[shuffle_indices]
    y = y[shuffle_indices]
    # X=X[0:1000]
    # y=y[0:1000]
    h = file['H']
    # 将密集矩阵转换为 csr_matrix 格式的稀疏矩阵
    h = csr_matrix(h)

    labels=y

    # data_mat = scio.loadmat("data/{}.mat".format(dataset_str))
    # h = data_mat['h']
    # X = data_mat['X']
    # labels = data_mat['labels']
    # idx_train_list = data_mat['idx_train_list']
    # idx_val_list = data_mat['idx_val_list']
    
    # X = normalize_features(X)
    indices = list(range(len(X)))
    train_indices, test_indices = train_test_split(indices, test_size=0.2, random_state=42)
    
    return h, X, labels, train_indices, test_indices


def normalize_features(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    if np.where(rowsum == 0)[0].shape[0] != 0:
        indices = np.where(rowsum == 0)[0]
        for i in indices:
            rowsum[i] = float('inf')
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

def accuracy(output, labels):
    """计算logits输出与one-hot标签的分类准确率"""

    # 将logits转换为预测类别索引
    preds_idx = output.argmax(dim=1)  # [n]
    # 将one-hot标签转换为类别索引
    labels_idx = labels.argmax(dim=1)  # [n]
    # 计算预测正确的样本数
    correct = preds_idx.eq(labels_idx).sum().item()
    # 返回准确率
    return correct / len(labels)


def normalize_sparse_hypergraph_symmetric(H):
    rowsum = np.array(H.sum(1))
    r_inv_sqrt = np.power(rowsum, -0.5).flatten()
    r_inv_sqrt[np.isinf(r_inv_sqrt)] = 0.
    D = sp.diags(r_inv_sqrt)
    
    colsum = np.array(H.sum(0))
    r_inv_sqrt = np.power(colsum, -1).flatten()
    r_inv_sqrt[np.isinf(r_inv_sqrt)] = 0.
    B = sp.diags(r_inv_sqrt)
    
    # Omega = sp.eye(B.shape[0])

    # hx1 = D.dot(H).dot(Omega).dot(B).dot(H.transpose()).dot(D)
    # hx2 = D.dot(H).dot(Omega).dot(B)
    hx1=D.dot(H)
    hx2=B.dot(H.transpose()).dot(D)
    hx3=B
    return hx1, hx2, hx3

        
        