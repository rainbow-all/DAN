import torch
from torch import nn, optim
import torch.nn.functional as F
from layer import GraphConvolutionX, GraphConvolutionY
import numpy as np
from utils import normalize_sparse_hypergraph_symmetric
from scipy.sparse import csr_matrix
import torch.autograd as autograd

class DomainDiscriminator(nn.Module):
    """域判别器用于迁移学习"""
    def __init__(self, feature_dim, num_domains):
        super(DomainDiscriminator, self).__init__()
        self.domain_classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_domains)
        )
    
    def forward(self, features):
        return self.domain_classifier(features)

class MMDLoss(nn.Module):
    """最大均值差异损失"""
    def __init__(self, kernel_type='rbf', kernel_mul=2.0, kernel_num=5):
        super(MMDLoss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.kernel_type = kernel_type
        self.fix_sigma = None
        
    def gaussian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        
        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0 - total1) ** 2).sum(2)
        
        if self.fix_sigma:
            bandwidth = self.fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)
    
    def forward(self, source, target):
        batch_size = int(source.size()[0])
        kernels = self.gaussian_kernel(source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num)
        
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        
        loss = torch.mean(XX + YY - XY - YX)
        return loss

class Attention(nn.Module):
    def __init__(self,in_channels):
        super().__init__()
        self.dense_weight=nn.Linear(in_channels,1)
    def forward(self,inputs):
        stacked = torch.stack(inputs,dim=1)
        weights = F.softmax(self.dense_weight(stacked),dim=1)
        outputs = torch.sum(stacked * weights, dim=1)
        return outputs

class HCoN_With_Adaptation(nn.Module):
    """
    保留原有图卷积结构，添加迁移学习和批处理功能的HCoN模型
    """
    def __init__(self, input_feat_x_dim, input_feat_y_dim, dim_l1, nclass, fc_out_dim, 
                 num_domains=3, use_domain_adaptation=True, adaptation_type='mmd', edge_dim=62, num_nodes=62, num_bands=5):
        super(HCoN_With_Adaptation, self).__init__()
        
        self.num_nodes = num_nodes
        self.num_bands = num_bands
        self.feat_dim = num_nodes * num_bands  # 62 × 5 = 310
        
        # 保留原有图卷积结构
        self.gcx1_part1 = GraphConvolutionX(input_feat_x_dim, input_feat_y_dim, dim_l1, edge_dim=edge_dim)
        self.attention_v_1 = Attention(dim_l1)
        self.gcx2_part1 = GraphConvolutionX(dim_l1, dim_l1, nclass, edge_dim=edge_dim)
        self.attention_v_2 = Attention(nclass)

        self.gcy1_part1 = GraphConvolutionY(input_feat_y_dim, input_feat_x_dim, dim_l1, edge_dim=edge_dim)
        self.attention_e_1 = Attention(dim_l1)
        self.gcy2_part1 = GraphConvolutionY(dim_l1, dim_l1, nclass, edge_dim=edge_dim)
        self.attention_e_2 = Attention(nclass)

        self.ln = nn.LayerNorm(nclass * num_nodes)  # 动态维度
        self.dropout = nn.Dropout(0.2)
        
        # 简化的时序特征提取模块
        self.feature_dim = nclass * num_nodes
        
        # 使用更轻量但有效的架构，增加特征提取能力
        self.temporal_encoder = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 最终分类层
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, fc_out_dim)
        )
        
        # 迁移学习组件
        self.use_domain_adaptation = use_domain_adaptation
        self.adaptation_type = adaptation_type
        self.num_domains = num_domains
        
        if use_domain_adaptation:
            # 域判别器（维度需与编码特征匹配）
            self.domain_discriminator = DomainDiscriminator(
                feature_dim=128,  # 时序编码后的维度
                num_domains=num_domains
            )
            
            if adaptation_type == 'mmd':
                self.mmd_loss = MMDLoss()
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化模型参数"""
        # 时序编码器初始化
        for module in self.temporal_encoder.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # 分类器初始化
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def extract_features(self, x0, hx1, hx2, hx3, hy1, hy2, hy3, y0, return_hypergraph=False):
        """
        提取图卷积特征，用于迁移学习
        支持批处理
        
        Args:
            return_hypergraph: 是否返回超图重构 h_hat
        """
        neg_slope = 0.2
        
        # 如果输入是批处理格式，逐个处理
        if len(x0.shape) == 3:  # [batch_size, num_nodes, feat_dim]
            batch_size = x0.shape[0]
            batch_features = []
            hypergraph_hats = [] if return_hypergraph else None
            
            for i in range(batch_size):
                x_sample = x0[i]  # [num_nodes, feat_dim]
                
                # layer 1
                x_part1, x_part2 = self.gcx1_part1(x_sample, y0, hx1, hx2, hx3)
                x1 = self.attention_v_1([x_part1, x_part2])
                x1 = F.leaky_relu(x1, negative_slope=neg_slope)

                y_part1, y_part2 = self.gcy1_part1(y0, x_sample, hy1, hy2, hy3)
                y1 = self.attention_e_1([y_part1, y_part2])
                y1 = F.leaky_relu(y1, negative_slope=neg_slope)

                # layer 2
                x_part1, x_part2 = self.gcx2_part1(x1, y1, hx1, hx2, hx3)
                x2 = self.attention_v_2([x_part1, x_part2])
                x2 = F.leaky_relu(x2, negative_slope=neg_slope)

                y_part1, y_part2 = self.gcy2_part1(y1, x1, hy1, hy2, hy3)
                y2 = self.attention_e_2([y_part1, y_part2])
                y2 = F.leaky_relu(y2, negative_slope=neg_slope)

                h_hat = torch.mm(x2, y2.t())
                h_hat = torch.sigmoid(h_hat)

                # 调整输入形状
                x2_reshaped = x2.reshape(1, -1)
                x2_reshaped = self.ln(x2_reshaped)
                x2_reshaped = self.dropout(x2_reshaped)  # 添加dropout
                
                batch_features.append(x2_reshaped)
                
                if return_hypergraph:
                    hypergraph_hats.append(h_hat)
            
            # 合并批次特征
            batch_features = torch.cat(batch_features, dim=0)  # [batch_size, nclass*62]
            
            if return_hypergraph:
                hypergraph_hats = torch.stack(hypergraph_hats, dim=0)  # [batch_size, num_nodes, num_hyperedges]
                return batch_features, hypergraph_hats
            
        else:  # 单个样本 [num_nodes, feat_dim]
            # layer 1
            x_part1, x_part2 = self.gcx1_part1(x0, y0, hx1, hx2, hx3)
            x1 = self.attention_v_1([x_part1, x_part2])
            x1 = F.leaky_relu(x1, negative_slope=neg_slope)

            y_part1, y_part2 = self.gcy1_part1(y0, x0, hy1, hy2, hy3)
            y1 = self.attention_e_1([y_part1, y_part2])
            y1 = F.leaky_relu(y1, negative_slope=neg_slope)

            # layer 2
            x_part1, x_part2 = self.gcx2_part1(x1, y1, hx1, hx2, hx3)
            x2 = self.attention_v_2([x_part1, x_part2])
            x2 = F.leaky_relu(x2, negative_slope=neg_slope)

            y_part1, y_part2 = self.gcy2_part1(y1, x1, hy1, hy2, hy3)
            y2 = self.attention_e_2([y_part1, y_part2])
            y2 = F.leaky_relu(y2, negative_slope=neg_slope)

            h_hat = torch.mm(x2, y2.t())
            h_hat = torch.sigmoid(h_hat)

            # 调整输入形状
            batch_features = x2.reshape(1, -1)
            batch_features = self.ln(batch_features)
            
            if return_hypergraph:
                return batch_features, h_hat
        
        return batch_features
    
    def forward(self, hx1, hx2, hx3, x0, hy1, hy2, hy3, y0, domain_id=None, return_features=False):
        """
        前向传播，支持批处理和迁移学习
        
        Args:
            hx1, hx2, hx3: 超图卷积参数
            x0: 输入特征 [batch_size, num_nodes, feat_dim] 或 [num_nodes, feat_dim]
            hy1, hy2, hy3: 超图卷积参数  
            y0: 边特征
            domain_id: 域ID（用于迁移学习）
            return_features: 是否返回中间特征
        """
        # 提取图卷积特征和超图重构
        if return_features:
            batch_features, hypergraph_hat = self.extract_features(x0, hx1, hx2, hx3, hy1, hy2, hy3, y0, return_hypergraph=True)
        else:
            batch_features = self.extract_features(x0, hx1, hx2, hx3, hy1, hy2, hy3, y0, return_hypergraph=False)
        
        # 通过简化的时序编码器
        encoded_features = self.temporal_encoder(batch_features)  # [batch_size, 128]
        
        # 最终分类输出
        x_output = self.classifier(encoded_features)  # [batch_size, fc_out_dim]
        
        # 用于域适应的特征
        adaptation_features = encoded_features  # 使用编码后的特征进行域适应
        
        # 域适应损失
        domain_loss = 0
        if self.use_domain_adaptation and domain_id is not None:
            if self.adaptation_type == 'dann':
                # 对抗训练
                domain_logits = self.domain_discriminator(adaptation_features)
                domain_labels = torch.full((adaptation_features.size(0),), domain_id, 
                                         dtype=torch.long, device=adaptation_features.device)
                domain_loss = F.cross_entropy(domain_logits, domain_labels)
            elif self.adaptation_type == 'mmd' and hasattr(self, 'source_features'):
                # MMD损失
                if self.source_features is not None:
                    domain_loss = self.mmd_loss(self.source_features, adaptation_features)
        
        if return_features:
            return x_output, domain_loss, adaptation_features, hypergraph_hat
        else:
            return x_output, domain_loss, adaptation_features

class MultiSourceHCoN_Adaptation(nn.Module):
    """
    多源域适应的HCoN模型
    """
    def __init__(self, input_feat_x_dim, input_feat_y_dim, dim_l1, nclass, fc_out_dim, 
                 num_source_domains=3, adaptation_type='mmd'):
        super(MultiSourceHCoN_Adaptation, self).__init__()
        
        self.num_source_domains = num_source_domains
        self.adaptation_type = adaptation_type
        
        # 为每个源域创建一个HCoN模型
        self.source_models = nn.ModuleList([
            HCoN_With_Adaptation(
                input_feat_x_dim=input_feat_x_dim,
                input_feat_y_dim=input_feat_y_dim,
                dim_l1=dim_l1,
                nclass=nclass,
                fc_out_dim=fc_out_dim,
                num_domains=num_source_domains + 1,  # +1 for target domain
                use_domain_adaptation=True,
                adaptation_type=adaptation_type
            ) for _ in range(num_source_domains)
        ])
        
        # 目标域模型（不使用域适应）
        self.target_model = HCoN_With_Adaptation(
            input_feat_x_dim=input_feat_x_dim,
            input_feat_y_dim=input_feat_y_dim,
            dim_l1=dim_l1,
            nclass=nclass,
            fc_out_dim=fc_out_dim,
            use_domain_adaptation=False
        )
        
        # 域权重
        self.domain_weights = nn.Parameter(torch.ones(num_source_domains) / num_source_domains)
        
    def forward(self, hx1, hx2, hx3, x0, hy1, hy2, hy3, y0, mode='train', source_domain_id=None):
        """
        多源域前向传播
        
        Args:
            mode: 'train' 或 'inference'
            source_domain_id: 训练时使用的源域ID
        """
        if mode == 'train' and source_domain_id is not None:
            # 训练模式：使用指定源域
            model = self.source_models[source_domain_id]
            outputs, domain_loss, features = model(
                hx1, hx2, hx3, x0, hy1, hy2, hy3, y0, 
                domain_id=source_domain_id, return_features=True
            )
            return outputs, domain_loss, features
            
        elif mode == 'inference':
            # 推理模式：集成所有源域
            outputs_list = []
            features_list = []
            
            with torch.no_grad():
                for i, model in enumerate(self.source_models):
                    outputs, _, features = model(
                        hx1, hx2, hx3, x0, hy1, hy2, hy3, y0,
                        domain_id=i, return_features=True
                    )
                    outputs_list.append(outputs)
                    features_list.append(features)
                
                # 加权平均
                domain_probs = F.softmax(self.domain_weights, dim=0)
                weighted_outputs = sum(w * out for w, out in zip(domain_probs, outputs_list))
                
                return weighted_outputs, torch.tensor(0.0), torch.cat(features_list, dim=0)
        
        else:
            # 默认使用目标域模型
            return self.target_model(
                hx1, hx2, hx3, x0, hy1, hy2, hy3, y0, return_features=True
            )