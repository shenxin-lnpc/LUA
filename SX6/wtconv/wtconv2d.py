import torch
import torch.nn as nn
import torch.nn.functional as F

from functools import partial

from .util import wavelet


class WTConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, bias=True, wt_levels=1, wt_type='db1'):
        super(WTConv2d, self).__init__()

        assert in_channels == out_channels

        self.in_channels = in_channels
        self.wt_levels = wt_levels
        self.stride = stride
        self.dilation = 1

        self.wt_filter, self.iwt_filter = wavelet.create_wavelet_filter(wt_type, in_channels, in_channels, torch.float)
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)

        self.wt_function = partial(wavelet.wavelet_transform, filters = self.wt_filter)
        self.iwt_function = partial(wavelet.inverse_wavelet_transform, filters = self.iwt_filter)

        self.base_conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding=1, stride=1, dilation=1, groups=in_channels, bias=bias)
        self.base_scale = _ScaleModule([1,in_channels,1,1])

        self.wavelet_convs = nn.ModuleList(
            [nn.Conv2d(in_channels*4, in_channels*4, kernel_size, padding=1, stride=1, dilation=1, groups=in_channels*4, bias=False) for _ in range(self.wt_levels)]
        )
        self.wavelet_scale = nn.ModuleList(
            [_ScaleModule([1,in_channels*4,1,1], init_scale=0.1) for _ in range(self.wt_levels)]
        )

        if self.stride > 1:
            self.stride_filter = nn.Parameter(torch.ones(in_channels, 1, 1, 1), requires_grad=False)
            self.do_stride = lambda x_in: F.conv2d(x_in, self.stride_filter, bias=None, stride=self.stride, groups=in_channels)
        else:
            self.do_stride = None

    def forward(self, x):

        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []

        curr_x_ll = x

        ######################################################################################################
        # import numpy as np
        # import cv2
        # # max, _ = torch.max(curr_x_ll, dim=1, keepdim=True)
        # max = torch.mean(curr_x_ll, dim=1, keepdim=True)
        # max6 = max[0, 0, :, :].cpu().detach().numpy()  # (1,1,640,640)->(640,640)
        # max66 = (max6 - np.min(max6)) / (np.max(max6) - np.min(max6))
        # max666 = np.uint8(max66 * 255)
        # cv2.imwrite("max666.png", max666)  # ！！！！！！
        ######################################################################################################

        for i in range(self.wt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)
            if (curr_shape[2] % 2 > 0) or (curr_shape[3] % 2 > 0):
                curr_pads = (0, curr_shape[3] % 2, 0, curr_shape[2] % 2)
                curr_x_ll = F.pad(curr_x_ll, curr_pads)

            curr_x = self.wt_function(curr_x_ll)

            ######################################################################################################
            # import numpy as np
            # import cv2
            # # max, _ = torch.max(curr_x, dim=1, keepdim=True)  # (1,16,4,320,320)->(1,1,4,320,320)
            # max = torch.mean(curr_x, dim=1, keepdim=True)  # (1,16,4,320,320)->(1,1,4,320,320)
            # A = max[0, 0, 0, :, :].cpu().detach().numpy()  # (1,1,4,320,320)->(320,320)
            # A6 = (A - np.min(A)) / (np.max(A) - np.min(A))
            # A66 = np.uint8(A6 * 255)
            # cv2.imwrite("A66.png", A66)  # ！！！！！！
            #
            # B = max[0, 0, 1, :, :].cpu().detach().numpy()
            # B6 = (B - np.min(B)) / (np.max(B) - np.min(B))
            # B66 = np.uint8(B6 * 255)
            # cv2.imwrite("B66.png", B66*1.77)  # ！！！！！！
            #
            # C = max[0, 0, 2, :, :].cpu().detach().numpy()
            # C6 = (C - np.min(C)) / (np.max(C) - np.min(C))
            # C66 = np.uint8(C6 * 255)
            # cv2.imwrite("C66.png", C66*1.77)  # ！！！！！！
            #
            # D = max[0, 0, 3, :, :].cpu().detach().numpy()
            # D6 = (D - np.min(D)) / (np.max(D) - np.min(D))
            # D66 = np.uint8(D6 * 255)
            # cv2.imwrite("D66.png", D66*1.77)  # ！！！！！！
            ######################################################################################################

            curr_x_ll = curr_x[:,:,0,:,:]
            
            shape_x = curr_x.shape
            curr_x_tag = curr_x.reshape(shape_x[0], shape_x[1] * 4, shape_x[3], shape_x[4])
            curr_x_tag = self.wavelet_scale[i](self.wavelet_convs[i](curr_x_tag))
            curr_x_tag = curr_x_tag.reshape(shape_x)

            ######################################################################################################
            # import numpy as np
            # import cv2
            # # max, _ = torch.max(curr_x_tag, dim=1, keepdim=True)  # (1,16,4,320,320)->(1,1,4,320,320)
            # max = torch.mean(curr_x_tag, dim=1, keepdim=True)  # (1,16,4,320,320)->(1,1,4,320,320)
            # CA = max[0, 0, 0, :, :].cpu().detach().numpy()  # (1,1,4,320,320)->(320,320)
            # CA6 = (CA - np.min(CA)) / (np.max(CA) - np.min(CA))
            # CA66 = np.uint8(CA6 * 255)
            # cv2.imwrite("CA66.png", CA66)  # ！！！！！！
            #
            # CB = max[0, 0, 1, :, :].cpu().detach().numpy()
            # CB6 = (CB - np.min(CB)) / (np.max(CB) - np.min(CB))
            # CB66 = np.uint8(CB6 * 255)
            # cv2.imwrite("CB66.png", CB66*1.77)  # ！！！！！！
            #
            # CC = max[0, 0, 2, :, :].cpu().detach().numpy()
            # CC6 = (CC - np.min(CC)) / (np.max(CC) - np.min(CC))
            # CC66 = np.uint8(CC6 * 255)
            # cv2.imwrite("CC66.png", CC66*1.77)  # ！！！！！！
            #
            # CD = max[0, 0, 3, :, :].cpu().detach().numpy()
            # CD6 = (CD - np.min(CD)) / (np.max(CD) - np.min(CD))
            # CD66 = np.uint8(CD6 * 255)
            # cv2.imwrite("CD66.png", CD66*1.77)  # ！！！！！！
            ######################################################################################################

            x_ll_in_levels.append(curr_x_tag[:,:,0,:,:])
            x_h_in_levels.append(curr_x_tag[:,:,1:4,:,:])

        next_x_ll = 0

        for i in range(self.wt_levels-1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop()
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop()

            curr_x_ll = curr_x_ll + next_x_ll

            curr_x = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            next_x_ll = self.iwt_function(curr_x)

            ######################################################################################################
            # import numpy as np
            # import cv2
            # # max, _ = torch.max(next_x_ll, dim=1, keepdim=True)
            # max = torch.mean(next_x_ll, dim=1, keepdim=True)
            # imax6 = max[0, 0, :, :].cpu().detach().numpy()  # (1,1,640,640)->(640,640)
            # imax66 = (imax6 - np.min(imax6)) / (np.max(imax6) - np.min(imax6))
            # imax666 = np.uint8(imax66 * 255)
            # cv2.imwrite("imax666.png", imax666)  # ！！！！！！
            ######################################################################################################

            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]

        x_tag = next_x_ll
        assert len(x_ll_in_levels) == 0
        
        x = self.base_scale(self.base_conv(x))

        ######################################################################################################
        # import numpy as np
        # import cv2
        # # max, _ = torch.max(x, dim=1, keepdim=True)
        # max = torch.mean(x, dim=1, keepdim=True)
        # sx = max[0, 0, :, :].cpu().detach().numpy()  # (1,1,640,640)->(640,640)
        # sx6 = (sx - np.min(sx)) / (np.max(sx) - np.min(sx))
        # sx66 = np.uint8(sx6 * 255)
        # cv2.imwrite("sx66.png", sx66)  # ！！！！！！
        ######################################################################################################

        x = x + x_tag

        ######################################################################################################
        # import numpy as np
        # import cv2
        # # max, _ = torch.max(x, dim=1, keepdim=True)
        # max = torch.mean(x, dim=1, keepdim=True)
        # f = max[0, 0, :, :].cpu().detach().numpy()  # (1,1,640,640)->(640,640)
        # f6 = (f - np.min(f)) / (np.max(f) - np.min(f))
        # f66 = np.uint8(f6 * 255)
        # cv2.imwrite("f66.png", f66)  # ！！！！！！
        ######################################################################################################
        
        if self.do_stride is not None:
            x = self.do_stride(x)

        return x

class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0, init_bias=0):
        super(_ScaleModule, self).__init__()
        self.dims = dims
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)
        self.bias = None
    
    def forward(self, x):
        return torch.mul(self.weight, x)
