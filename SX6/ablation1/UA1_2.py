import torch
import torch.nn as nn
# import torch.nn.functional as F
# import math
# import numpy as np
# import pywt
# import cv2
from ultralytics.nn.SX6.wtconv.wtconv2d import WTConv2d



class WC(nn.Module):  # 小波卷积: Wavelet Convolution
    def __init__(self, channel):
        super(WC, self).__init__()
        self.in_channels = channel
        self.out_channels = channel
        self.kernel_size = 3
        self.stride = 1
        self.bias = True
        self.wt_levels = 1
        self.wt_type = 'db1'
        self.wc = WTConv2d(self.in_channels, self.out_channels, self.kernel_size, self.stride, self.bias, self.wt_levels, self.wt_type)

    def forward(self, x):  # (b,1,640,640)
        y = self.wc(x)
        return y+x



class SA(nn.Module):  # 空间注意力: Spatial Attention
    def __init__(self, channel):
        super(SA, self).__init__()
        self.channel = channel
        self.query = nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=1)
        self.key = nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=1)
        self.value = nn.Conv2d(in_channels=self.channel, out_channels=self.channel, kernel_size=1)
        self.sig = nn.Sigmoid()

    def forward(self, x):  # (b,3,640,640)
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)
        y = self.sig(query*key)*value
        return y+x



class CA(nn.Module):  # 通道注意力: Channel Attention
    def __init__(self, channel):
        super(CA, self).__init__()
        self.channel = channel
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(self.channel, self.channel, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):  # (b,c,640,640)
        b, c, _, _ = x.size()
        # (b,c,640,640)->(b,c,1,1)->(b,c)->(b,c)->(b,c,1,1)->(b,c,1,1)
        y = self.sig(self.fc(self.gap(x).view(b, c)).view(b, c, 1, 1)) * x
        return y+x



class CElM(nn.Module):  # 颜色消除模块: Color elimination module
    def __init__(self, channel):
        super(CElM, self).__init__()

        self.channel = channel

        self.pconvup = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=self.channel, kernel_size=1),
            nn.BatchNorm2d(self.channel),
            nn.ReLU())

        self.wc = WC(self.channel)  # 小波卷积: Wavelet Convolution

        self.sa = SA(self.channel)  # 空间注意力: Spatial Attention

        self.ca = CA(self.channel)  # 通道注意力: Channel Attention

        self.pconvdown = nn.Sequential(
            nn.Conv2d(in_channels=self.channel, out_channels=1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU())

    def forward(self, x):  # (b,3,640,640)

        # 彩色图->灰度图
        gray = torch.mean(x, dim=1, keepdim=True)  # (b,3,640,640)->(b,1,640,640)
        # (b,1,640,640)->(b,x,640,640)->(b,x,640,640)->(b,x,640,640)->(b,1,640,640)
        y = self.pconvdown(self.ca(self.sa(self.wc(self.pconvup(gray)))))
        # 残差边: 卷积灰度图+灰度图
        z = y+gray

        return z  # (b,1,640,640)




class UA1_2(nn.Module):  # 水下适配器: Underwater adapter 具有颜色消除和对比度增强的水下适配器在YOLO中用于水下目标检测
    def __init__(self, channel):
        super(UA1_2, self).__init__()
        self.celm = CElM(channel)  # 颜色消除模块: Color elimination module

    def forward(self, x):  # (b,3,640,640)
        xx = self.celm(x)  # (b,1,640,640)
        xxx = torch.cat((x, xx), dim=1)  # (b,c,h,w)

        return xxx  # (b,4,640,640)




