from torch import nn

from Model.ConvBlock import ConvBlock


class PCAC(nn.Module):
    def __init__(self, filter_num):
        super(PCAC, self).__init__()
        self.DPCNNblock1 = DPCNNblock(filter_num, kernel_size=3, dilation=1, max_pooling_kernelsize=3,
                                      max_pooling_stridesize=3)
        self.DPCNNblock2 = DPCNNblock(filter_num, kernel_size=5, dilation=1, max_pooling_kernelsize=3,
                                      max_pooling_stridesize=5)
        self.DPCNNblock3 = DPCNNblock(filter_num, kernel_size=7, dilation=1, max_pooling_kernelsize=3,
                                      max_pooling_stridesize=7)
        self.classifier = nn.Linear(filter_num, 1)

    def forward(self, x):
        x = self.DPCNNblock1(x)
        x = self.DPCNNblock2(x)
        x = self.DPCNNblock3(x)
        x = x.squeeze(-1)
        logits = self.classifier(x)
        return logits



class DPCNNblock(nn.Module):
    def __init__(self, filter_num, kernel_size, dilation, max_pooling_kernelsize=3, max_pooling_stridesize=5):
        super(DPCNNblock, self).__init__()
        # self.conv = Conv1d(filter_num, filter_num, kernel_size=kernel_size, stride=1, dilation=dilation)
        self.conv = ConvBlock(filter_num, filter_num, kernel_size=kernel_size, stride_size=1,
                              padding_size=0, dropout=0.3)
        # self.conv1 = Conv1d(filter_num, filter_num, kernel_size=kernel_size, stride=1, dilation=dilation)
        self.conv1 = ConvBlock(filter_num, filter_num, kernel_size=kernel_size, stride_size=1,
                               padding_size=0, dropout=0.3)
        self.max_pooling = nn.MaxPool1d(kernel_size=max_pooling_kernelsize, stride=max_pooling_stridesize)
        self.padding_conv = nn.ConstantPad1d(((kernel_size - 1) // 2) * dilation, 0)
        self.padding_pool = nn.ConstantPad1d((0, 1), 0)

    def forward(self, x):
        x = self.padding_pool(x)
        px = self.max_pooling(x)
        # px: [batch_size, filter_num, ((len+1)-3)//2 + 1, 1-1+1=1]
        x = self.padding_conv(px)
        # x: [batch_size, filter_num, ((len+1)-3)//2+1+2 = ((len+1)-3)//2+3, 1]
        x = self.conv(x)
        # x: [batch_size, filter_num, ((len+1)-3)//2+3-3+1=((len+1)-3)//2+1, 1-1+1=1]
        x = self.padding_conv(x)
        x = self.conv1(x)
        # x: [batch_size, filter_num, ((len+1)-3)//2+3-3+1=((len+1)-3)//2+1, 1]
        x = x + px
        # x: [batch_size, filter_num, ((len+1)-3)//2+1, 1]
        return x