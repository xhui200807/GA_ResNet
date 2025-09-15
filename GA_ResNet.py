from __future__ import print_function, division

import torch
import torch.nn as nn
import torch.nn.functional as F


# 3x3 convolution
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes,
                     kernel_size=3, stride=stride,
                     padding=1, bias=False)


class GatedAttention(nn.Module):
    """"""

    def __init__(self, in_channels, reduction_ratio=16):
        super(GatedAttention, self).__init__()
        # channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Conv2d(in_channels, in_channels // reduction_ratio, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        # spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        # gated mechanism
        self.gate = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        #
        channel_weights = self.channel_attention(x)
        channel_out = x * channel_weights

        #
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        spatial_input = torch.cat([max_pool, avg_pool], dim=1)
        spatial_weights = self.spatial_attention(spatial_input)
        spatial_out = x * spatial_weights  #

        #
        gate_value = torch.sigmoid(self.gate(x))  #
        out = gate_value * channel_out + (1 - gate_value) * spatial_out

        return out + x  #


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, dropout_rate=0.0):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        #
        self.mid_dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = downsample
        self.stride = stride

        #
        self.attention = GatedAttention(planes)

        #
        self.out_dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.mid_dropout(out)  # dropout

        out = self.conv2(out)
        out = self.bn2(out)

        #
        out = self.attention(out)

        #
        out = self.out_dropout(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)
        return out


# 主模型：注意力残差网络
class AttentionResNet(nn.Module):
    def __init__(self, block, layers, num_classes=3,
                 dropout_schedule=None, use_weight_decay=True):
        """

        """
        self.inplanes = 64
        super().__init__()

        #
        self.dropout_schedule = dropout_schedule or {
            'input': 0.1,
            'block': 0.1,
            'fc': 0.1
        }

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=0, ceil_mode=True)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # 分类器前的dropout
        self.global_dropout = nn.Dropout(self.dropout_schedule['fc']) if self.dropout_schedule[
                                                                             'fc'] > 0 else nn.Identity()

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

        #
        self.use_weight_decay = use_weight_decay

        #
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion)
            )

        layers = []
        layers.append(block(
            self.inplanes, planes, stride, downsample,
            dropout_rate=self.dropout_schedule['block']
        ))
        self.inplanes = planes * block.expansion

        for i in range(1, blocks):
            layers.append(block(
                self.inplanes, planes,
                dropout_rate=self.dropout_schedule['block']
            ))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.global_dropout(x)
        logits = self.fc(x)
        return logits
