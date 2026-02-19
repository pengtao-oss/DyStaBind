from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride_size, padding_size, dropout, attn=False):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride_size, padding=padding_size)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = dropout

    def forward(self, x):
        h = self.conv(x)
        # print(h.shape)
        # batch_size > 1才使用BatchNorm1d
        if x.size()[0] > 1:
            h = self.bn(h)
        h = self.relu(h)
        h = F.dropout(h, self.dropout, training=self.training)
        # h = self.attn(h)
        return h