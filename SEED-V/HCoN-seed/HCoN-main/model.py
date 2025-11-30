import torch
from torch import nn, optim
import torch.nn as nn
import torch.nn.functional as F
from layer import GraphConvolutionX,GraphConvolutionY
        

class Attention(nn.Module):
    def __init__(self,in_channels):
        super().__init__()
        self.dense_weight=nn.Linear(in_channels,1)
    def forward(self,inputs):
        stacked = torch.stack(inputs,dim=1)
        weights = F.softmax(self.dense_weight(stacked),dim=1)
        outputs = torch.sum(stacked * weights, dim=1)
        return outputs
    

class HCoN(nn.Module):
    def __init__(self, input_feat_x_dim, input_feat_y_dim, dim_l1, nclass, fc_out_dim):
        super(HCoN, self).__init__()

        self.gcx1_part1 = GraphConvolutionX(input_feat_x_dim,input_feat_y_dim,dim_l1)
        self.attention_v_1 =Attention(dim_l1)
        self.gcx2_part1 = GraphConvolutionX(dim_l1, dim_l1, nclass)
        self.attention_v_2 =Attention(nclass)

        self.gcy1_part1 = GraphConvolutionY(input_feat_y_dim,input_feat_x_dim, dim_l1)
        self.attention_e_1 =Attention(dim_l1)
        self.gcy2_part1 = GraphConvolutionY(dim_l1,dim_l1,nclass)
        self.attention_e_2 =Attention(nclass)

        self.ln = nn.LayerNorm(nclass*62)
        # LSTM层替换卷积层
        self.lstm = nn.LSTM(
            input_size=nclass*62,       # 输入特征维度
            hidden_size=512,         # 隐藏层维度
            num_layers=1,            # LSTM层数
            batch_first=True,        # 输入格式为 [batch, seq_len, features]
            bidirectional=False,      # 使用双向LSTM
            dropout=0.7              # 层间dropout
        )
        
        # 全连接层处理LSTM输出
        self.fc = nn.Linear(512, fc_out_dim)  # 双向LSTM输出维度为 hidden_size*2
        # 初始化参数
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.kaiming_normal_(param, mode='fan_out', nonlinearity='leaky_relu')
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    
    def forward(self, hx1, hx2, hx3, x0, hy1, hy2, hy3, y0):    
        neg_slope = 0.2

        #layer 1
        x_part1,x_part2 = self.gcx1_part1(x0, y0, hx1, hx2, hx3)
        x1 = self.attention_v_1([x_part1,x_part2])
        x1 = F.leaky_relu(x1, negative_slope=neg_slope)

        y_part1,y_part2 = self.gcy1_part1(y0, x0, hy1, hy2, hy3)
        y1 = self.attention_e_1([y_part1,y_part2])
        y1 = F.leaky_relu(y1, negative_slope=neg_slope)

        # layer 2
        x_part1,x_part2 = self.gcx2_part1(x1, y1, hx1, hx2, hx3)
        x2 = self.attention_v_2([x_part1,x_part2])
        x2 = F.leaky_relu(x2, negative_slope=neg_slope)

        y_part1,y_part2 = self.gcy2_part1(y1, x1, hy1, hy2, hy3)
        y2 = self.attention_e_2([y_part1,y_part2])
        y2 = F.leaky_relu(y2, negative_slope=neg_slope)

        h_hat = torch.mm(x2, y2.t())
        h_hat = torch.sigmoid(h_hat)

        # 调整输入形状为 [batch_size, seq_len, features]
        x2_reshaped = x2.reshape(1,-1)
        x2_reshaped = self.ln(x2_reshaped)
        # 通过LSTM层
        lstm_out, _ = self.lstm(x2_reshaped.unsqueeze(0))  # 输出形状: [batch_size, seq_len, hidden_size*2]
        
        # 提取最后一个时间步的输出（也可以使用全局池化）
        lstm_out = lstm_out[:, -1, :]  # 形状: [batch_size, hidden_size*2]
        
        # 通过全连接层得到最终分类输出
        x_output = self.fc(lstm_out)  # 形状: [batch_size, fc_out_dim]
        
        # return h_hat, x_output
        return x0,x_output

