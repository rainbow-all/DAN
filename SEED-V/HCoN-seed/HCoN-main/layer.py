import math
import torch
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module


class GraphConvolutionX(Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features_x,in_features_y, out_features, bias=False, edge_dim=62):
        super(GraphConvolutionX, self).__init__()
        self.in_features_x = in_features_x
        self.in_features_y = in_features_y
        self.out_features = out_features
        self.edge_dim = edge_dim
        # 动态edge_weight维度
        self.edge_weight = Parameter(torch.diag(torch.ones(edge_dim)))
        self.weight_v = Parameter(torch.FloatTensor(in_features_x, out_features))
        self.weight_e = Parameter(torch.FloatTensor(in_features_y, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight_v.size(1))
        self.weight_v.data.uniform_(-stdv, stdv)
        # initialize weight_e as well (was previously uninitialized)
        if hasattr(self, 'weight_e'):
            try:
                self.weight_e.data.uniform_(-stdv, stdv)
            except Exception:
                # fallback: set to small random values
                self.weight_e.data.normal_(0, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)
        
    def forward(self, input_features_1, input_features_2, x1, x2, x3):  
        # 确保输入是2D矩阵
        if input_features_1.dim() == 1:
            input_features_1 = input_features_1.unsqueeze(1)
        if input_features_2.dim() == 1:
            input_features_2 = input_features_2.unsqueeze(1)
            
        support1 = SparseMM.apply(input_features_1, self.weight_v)
        support2 = SparseMM.apply(x1, self.edge_weight)
        support3 = SparseMM.apply(support2, x2)
        output1 = SparseMM.apply(support3, support1)

        support4 = SparseMM.apply(input_features_2, self.weight_e)
        support5 = SparseMM.apply(support2, x3)
        output2 = SparseMM.apply(support5, support4)
        
        if self.bias is not None:
            return output1 + self.bias, output2 + self.bias
        else:
            return output1,output2

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'

class GraphConvolutionY(Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features_x, in_features_y, out_features, bias=False, edge_dim=62):
        super(GraphConvolutionY, self).__init__()
        self.in_features_x = in_features_x
        self.in_features_y = in_features_y
        self.out_features = out_features
        self.edge_dim = edge_dim
        # 动态edge_weight维度
        self.edge_weight = Parameter(torch.diag(torch.ones(edge_dim)))
        self.weight_v = Parameter(torch.FloatTensor(in_features_x, out_features))
        self.weight_e = Parameter(torch.FloatTensor(in_features_y, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight_v.size(1))
        self.weight_v.data.uniform_(-stdv, stdv)
        # initialize weight_e as well
        if hasattr(self, 'weight_e'):
            try:
                self.weight_e.data.uniform_(-stdv, stdv)
            except Exception:
                self.weight_e.data.normal_(0, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)
        
    def forward(self, input_features_1, input_features_2, x1, x2, x3):  
        # 确保输入是2D矩阵
        if input_features_1.dim() == 1:
            input_features_1 = input_features_1.unsqueeze(1)
        if input_features_2.dim() == 1:
            input_features_2 = input_features_2.unsqueeze(1)
            
        support1 = SparseMM.apply(input_features_1, self.weight_v)
        support2 = SparseMM.apply(x1, self.edge_weight)
        support3 = SparseMM.apply(support2, x2)
        output1 = SparseMM.apply(support3, support1)

        support4 = SparseMM.apply(input_features_2, self.weight_e)
        support5 = SparseMM.apply(support2, x3)
        output2 = SparseMM.apply(support5, support4)
        
        if self.bias is not None:
            return output1 + self.bias, output2 + self.bias
        else:
            return output1,output2

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'
    
class SparseMM(torch.autograd.Function):
    """
    Sparse x dense matrix multiplication with autograd support.
    Implementation by Soumith Chintala:
    https://discuss.pytorch.org/t/
    does-pytorch-support-autograd-on-sparse-matrix/6156/7
    """
    @staticmethod
    def forward(ctx, M1, M2):
        ctx.save_for_backward(M1, M2)
        return torch.mm(M1, M2)

    @staticmethod
    def backward(ctx, g):
        M1, M2 = ctx.saved_tensors
        g1 = g2 = None

        if ctx.needs_input_grad[0]:
            g1 = torch.mm(g, M2.t())

        if ctx.needs_input_grad[1]:
            g2 = torch.mm(M1.t(), g)

        return g1, g2