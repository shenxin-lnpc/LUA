import torch
import torch.nn as nn
# import torch.nn.functional as F
# import math
import numpy as np
# import pywt
import cv2
# from ultralytics.nn.SX6.wtconv.wtconv2d import WTConv2d


class CElM(nn.Module):  # 颜色消除模块: Color elimination module
    def __init__(self, channel):
        super(CElM, self).__init__()
        self.channel = channel

    def forward(self, x):  # (b,3,640,640)
        # 彩色图->灰度图
        gray = torch.mean(x, dim=1, keepdim=True)  # (b,3,640,640)->(b,1,640,640)
        return gray  # (b,1,640,640)


class CEnM(nn.Module):  # 对比度增强模块: Contrast enhancement module
    def __init__(self, channel):
        super(CEnM, self).__init__()
        self.channel = channel

    def forward(self, x):  # (b,3,640,640)
        # 彩色图->灰度图
        gray = torch.mean(x, dim=1, keepdim=True)  # (b,3,640,640)->(b,1,640,640)
        b, c, h, w = gray.size()

        # 用来临时存储对比度增强的盒子, c=1
        box = torch.zeros(b,c,h,w).cuda()  # (b,1,640,640)
        for bb in range(b):
            # GPU->CPU; 求导->不求导; 张量->数组; (0,1)->(0,255); float32->uint8; 计算->展示
            # 负责计算的(0,1)->负责展示的(0,255)
            gray6 = gray[bb, 0, :, :].cpu().detach().numpy()  # (b,1,640,640)->(640,640)
            gray66 = (gray6 - np.min(gray6)) / (np.max(gray6) - np.min(gray6))+0.000001
            gray666 = np.uint8(gray66 * 255)
            # 展示->展示
            # 对比度增强
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))  # 局部直方图均衡化
            zengqiang = clahe.apply(gray666)  # ndarray-uint8-0-255
            # uint8->float32; (0,255)->(0,1); 数组->张量; CPU->GPU; 展示->计算
            # 负责展示的(0,255)->负责计算的(0,1)
            zengqiang = np.expand_dims(np.expand_dims(np.array(zengqiang, dtype='float32') / 255, 0),0)  # (640,640)->(1,1,640,640)
            zengqiang = torch.from_numpy(zengqiang).cuda()
            box[bb, 0, :, :] = zengqiang  # (1,1,640,640)->(b,1,640,640)

        return box  # (b,1,640,640)



class UA2_1(nn.Module):  # 水下适配器: Underwater adapter 具有颜色消除和对比度增强的水下适配器在YOLO中用于水下目标检测
    def __init__(self, channel):
        super(UA2_1, self).__init__()
        self.celm = CElM(channel)  # 颜色消除模块: Color elimination module
        self.cenm = CEnM(channel)  # 对比度增强模块: Contrast enhancement module

    def forward(self, x):  # (b,3,640,640)
        xx = self.celm(x)  # (b,1,640,640)
        xxx = self.cenm(x)  # (b,1,640,640)

        if x.device.type == "cpu":
            xxxx = torch.cat((x, xx, xxx.cpu()), dim=1)  # (b,c,h,w)
            return xxxx  # (b,5,640,640)

        if x.device.type == "cuda":
            xxxx = torch.cat((x, xx, xxx), dim=1)  # (b,c,h,w)
            return xxxx  # (b,5,640,640)


