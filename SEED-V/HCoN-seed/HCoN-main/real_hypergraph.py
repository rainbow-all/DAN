#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于真实EEG数据构建超图
"""

import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

def create_eeg_hypergraph_from_data(X_data, num_hyperedges=62, method='knn'):
    """
    基于EEG数据构建超图
    
    Args:
        X_data: EEG数据 [samples, time_points, 310] 或 [samples, 310]
        num_hyperedges: 超边数量
        method: 构建方法 ('knn', 'correlation', 'distance', 'clustering')
    
    Returns:
        H: 超图邻接矩阵 [62, num_hyperedges]
    """
    print(f"基于EEG数据构建超图，方法: {method}")
    
    # 重塑数据为 [samples, 62, 5]
    if len(X_data.shape) == 3:
        X_reshaped = X_data.reshape(-1, 62, 5)  # [samples*time_points, 62, 5]
    else:
        X_reshaped = X_data.reshape(-1, 62, 5)  # [samples, 62, 5]
    
    # 计算每个通道的平均特征
    X_channels = np.mean(X_reshaped, axis=0)  # [62, 5]
    
    if method == 'knn':
        return create_hypergraph_by_knn(X_channels, num_hyperedges)
    elif method == 'correlation':
        return create_hypergraph_by_correlation(X_channels, num_hyperedges)
    elif method == 'distance':
        return create_hypergraph_by_distance(X_channels, num_hyperedges)
    elif method == 'clustering':
        return create_hypergraph_by_clustering(X_channels, num_hyperedges)
    else:
        raise ValueError(f"未知方法: {method}")

def create_hypergraph_by_knn(X_channels, num_hyperedges):
    """基于KNN构建超图"""
    print("使用KNN方法构建超图...")
    
    # X_channels形状: [62, 5]，每个通道有5个频带特征
    H = np.zeros((62, num_hyperedges))
    
    # 对每个频带分别构建KNN超图
    k = 3  # 每个节点的最近邻居数
    
    for band_idx in range(5):  # 5个频带
        band_features = X_channels[:, band_idx:band_idx+1]  # [62, 1]
        
        # 使用KNN找到每个通道的最近邻居
        knn = NearestNeighbors(n_neighbors=k+1, metric='euclidean')  # +1因为包含自己
        knn.fit(band_features)
        distances, indices = knn.kneighbors(band_features)
        
        # 为每个通道创建超边
        for node_idx in range(62):
            # 跳过自己，只取k个最近邻居
            neighbors = indices[node_idx, 1:]  # 排除自己
            
            # 计算超边索引
            hyperedge_idx = band_idx * 62 + node_idx
            if hyperedge_idx < num_hyperedges:
                # 将节点和其邻居加入超边
                H[node_idx, hyperedge_idx] = 1.0  # 中心节点
                H[neighbors, hyperedge_idx] = 1.0  # 邻居节点
    
    # 如果还有剩余的超边，使用跨频带的KNN
    remaining_edges = num_hyperedges - 5 * 62
    if remaining_edges > 0:
        # 使用所有5个频带特征
        knn_all = NearestNeighbors(n_neighbors=k+1, metric='euclidean')
        knn_all.fit(X_channels)
        distances_all, indices_all = knn_all.kneighbors(X_channels)
        
        for node_idx in range(min(62, remaining_edges)):
            neighbors = indices_all[node_idx, 1:k+1]  # 取k个最近邻居
            hyperedge_idx = 5 * 62 + node_idx
            if hyperedge_idx < num_hyperedges:
                H[node_idx, hyperedge_idx] = 1.0
                H[neighbors, hyperedge_idx] = 1.0
    
    print(f"KNN超图构建完成，形状: {H.shape}")
    print(f"非零元素: {H.sum():.0f}")
    print(f"平均每超边节点数: {H.sum(axis=0).mean():.1f}")
    print(f"平均每节点超边数: {H.sum(axis=1).mean():.1f}")
    
    return H

def create_hypergraph_by_correlation(X_channels, num_hyperedges):
    """基于相关性构建超图"""
    # 计算通道间的相关性矩阵
    correlation_matrix = np.corrcoef(X_channels)  # [62, 62]
    
    # 去除对角线（自相关）
    np.fill_diagonal(correlation_matrix, 0)
    
    H = np.zeros((62, num_hyperedges))
    
    # 方法1: 基于高相关性分组
    num_groups = min(num_hyperedges // 2, 10)  # 最多10组
    for i in range(num_groups):
        # 找到相关性最高的通道对
        max_corr_idx = np.unravel_index(
            np.argmax(np.abs(correlation_matrix)), correlation_matrix.shape
        )
        
        # 将这两个通道加入同一个超边
        H[max_corr_idx[0], i] = 1.0
        H[max_corr_idx[1], i] = 1.0
        
        # 标记已使用的通道
        correlation_matrix[max_corr_idx[0], :] = 0
        correlation_matrix[:, max_corr_idx[0]] = 0
        correlation_matrix[max_corr_idx[1], :] = 0
        correlation_matrix[:, max_corr_idx[1]] = 0
    
    # 方法2: 基于频带特征分组
    for band_idx in range(5):  # 5个频带
        edge_idx = num_groups + band_idx
        if edge_idx < num_hyperedges:
            # 每个频带选择最强的几个通道
            band_strength = np.abs(X_channels[:, band_idx])
            top_channels = np.argsort(band_strength)[-3:]  # 最强的3个通道
            H[top_channels, edge_idx] = 1.0
    
    # 填充剩余的超边（随机连接）
    for i in range(num_groups + 5, num_hyperedges):
        # 随机选择2-4个通道
        num_nodes = np.random.randint(2, 5)
        selected_nodes = np.random.choice(62, num_nodes, replace=False)
        H[selected_nodes, i] = 1.0
    
    return H

def create_hypergraph_by_distance(X_channels, num_hyperedges):
    """基于距离构建超图"""
    # 计算通道间的欧氏距离
    distances = pdist(X_channels, metric='euclidean')
    distance_matrix = squareform(distances)  # [62, 62]
    
    H = np.zeros((62, num_hyperedges))
    
    # 基于距离聚类
    num_clusters = min(num_hyperedges, 15)
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(X_channels)
    
    # 每个聚类形成一个超边
    for cluster_id in range(num_clusters):
        if cluster_id < num_hyperedges:
            cluster_nodes = np.where(cluster_labels == cluster_id)[0]
            H[cluster_nodes, cluster_id] = 1.0
    
    # 添加一些跨聚类的超边
    for i in range(num_clusters, num_hyperedges):
        # 随机选择不同聚类的通道
        num_nodes = np.random.randint(2, 4)
        selected_clusters = np.random.choice(num_clusters, num_nodes, replace=False)
        selected_nodes = []
        for cluster in selected_clusters:
            cluster_nodes = np.where(cluster_labels == cluster)[0]
            selected_node = np.random.choice(cluster_nodes)
            selected_nodes.append(selected_node)
        H[selected_nodes, i] = 1.0
    
    return H

def create_hypergraph_by_clustering(X_channels, num_hyperedges):
    """基于聚类构建超图"""
    # 使用K-means聚类
    num_clusters = min(num_hyperedges, 20)
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(X_channels)
    
    H = np.zeros((62, num_hyperedges))
    
    # 每个聚类形成一个超边
    for cluster_id in range(num_clusters):
        cluster_nodes = np.where(cluster_labels == cluster_id)[0]
        H[cluster_nodes, cluster_id] = 1.0
    
    # 基于频带的超边
    for band_idx in range(5):
        edge_idx = num_clusters + band_idx
        if edge_idx < num_hyperedges:
            # 每个频带选择激活最强的通道
            band_activation = X_channels[:, band_idx]
            threshold = np.percentile(band_activation, 70)  # 前30%
            active_channels = np.where(band_activation > threshold)[0]
            if len(active_channels) > 0:
                H[active_channels, edge_idx] = 1.0
    
    # 填充剩余超边
    for i in range(num_clusters + 5, num_hyperedges):
        # 随机连接相邻通道（考虑电极位置）
        num_nodes = np.random.randint(2, 4)
        # 简单的相邻通道模拟（实际应该基于电极坐标）
        start_node = np.random.randint(0, 62 - num_nodes)
        selected_nodes = list(range(start_node, start_node + num_nodes))
        H[selected_nodes, i] = 1.0
    
    return H

def compare_hypergraph_methods():
    """比较不同超图构建方法"""
    print("=" * 60)
    print("超图构建方法比较")
    print("=" * 60)
    
    # 生成模拟EEG数据
    np.random.seed(42)
    X_data = np.random.randn(100, 310)  # 100个样本，310特征
    
    methods = ['correlation', 'distance', 'clustering']
    
    for method in methods:
        print(f"\n方法: {method}")
        H = create_eeg_hypergraph_from_data(X_data, num_hyperedges=20, method=method)
        
        print(f"超图形状: {H.shape}")
        print(f"非零元素: {H.sum():.0f}")
        print(f"平均每超边节点数: {H.sum(axis=0).mean():.1f}")
        print(f"平均每节点超边数: {H.sum(axis=1).mean():.1f}")

if __name__ == "__main__":
    compare_hypergraph_methods()