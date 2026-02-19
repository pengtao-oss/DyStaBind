import torch
from torch import nn



class FeatureFusionBlock(nn.Module):
    def __init__(self, out_channels):
        super().__init__()
        self.down_sample = nn.Linear(99, 99)
        self.merge_atten = Merge_attention(out_channels=out_channels, padding=3)
        self.activation = nn.ReLU()
        self.WF = nn.Linear(99, 99)
        self.WS = nn.Linear(99, 99)

    def forward(self, xs, x, device):
        x_c = self.down_sample(torch.cat((xs, x), dim=1))
        x_c = self.merge_atten(x_c)
        xs_ = self.activation(self.WF(xs))
        x_ = self.activation(self.WS(x))
        xs_m = x_c * xs_ + xs
        ones = torch.ones(x_c.shape).to(device)
        x_m = (ones - x_c) * x_ + x
        ys = xs_m + x_m
        return ys



class Merge_attention(nn.Module):
    def __init__(self, out_channels, padding=3):
        super(Merge_attention, self).__init__()
        self.conv2 = nn.Conv1d(in_channels=out_channels*2, out_channels=out_channels, kernel_size=1)
        self.conv = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=(2 * padding + 1), padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x_ = self.conv2(x)
        xc = x_.unsqueeze(1)
        xt = torch.cat((xc, self.dropout(xc)), dim=1)
        xt = self.conv(xt)
        att = self.sigmoid(xt)
        return att.squeeze(1)