import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from yolov6.layers.common import *
from yolov6.assigners.anchor_generator import generate_anchors
from yolov6.utils.general import dist2bbox


class LicensePlateHead(nn.Module):
    def __init__(self, in_channels_list, num_chars=10, num_classes=74):
        super().__init__()
        self.num_chars = num_chars
        self.num_classes = num_classes
        # 320 image case 
        # [32,40,40], [64.20,20], [128,10,10]
        # in_channels_list: [32, 64, 128]
        # 800 576 512
        # self.in_feature_size = [3200, 2304, 2048] #for 20, 40, 80
        # self.in_feature_size = [204800, 102400, 51200] #for 20, 40, 80
        # self.in_feature_size = [32*4, 64*4, 128*4] #for 20, 40, 80
        self.in_feature_size = [exp_channles*4 for exp_channles in in_channels_list]
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels*2, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(in_channels * 2),
                nn.ReLU6(),
                nn.Conv2d(in_channels*2, in_channels*4, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(in_channels * 4),
                nn.ReLU6(),
                nn.Conv2d(in_channels*4, in_channels*4, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(in_channels * 4),
                nn.ReLU6(),
                
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                

            )  for in_channels in in_channels_list
        ])
        self.fc = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(self.in_feature_size[it_ch], 256),
                # nn.BatchNorm1d(256),
                nn.ReLU6(),
                nn.Linear(256, num_chars * num_classes)
            ) for it_ch in range(len(in_channels_list))
        ])
        
        self.num_scales = len(in_channels_list)
        # print(f'in_channels_list: {in_channels_list}')

    def forward(self, x):
        outputs = []
        # for _x in x:
        #     print(f'_x.shape: {_x.shape}')
        for i, head in enumerate(self.heads):
            feat = x[i]
            # print(f'feat_origin.shape: {feat.shape}')
            feat = head(feat)  # (B, 10*74)
            # print(f'feat.shape: {feat.shape}')
            feat = self.fc[i](feat)

            feat = feat.view(-1, self.num_chars * self.num_classes)  # (B, 740)
            outputs.append(feat)
        
        output = torch.zeros_like(outputs[0])
        for i in range(0, len(outputs)):
            output += outputs[i]
        
        
        output /= len(outputs)  # Shape: (B, 10, 74)
        # output = [o for o in outputs]
        return output


