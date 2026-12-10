from torch.nn import init
import torch.nn as nn
import torch
import numpy as np
np.random.seed(2027)
torch.manual_seed(2027)



class DNNet(nn.Module):
    def __init__(self):
        super(DNNet, self).__init__()
        self.firstconv = nn.Sequential(
            nn.Conv2d(in_channels=6, out_channels=1, kernel_size=(1, 1), padding='same', bias=False),
            nn.Conv2d(in_channels=1, out_channels=120, kernel_size=(9, 1),  bias=False),
            nn.Dropout(p=0.1)
        )
        self.separableconv2 = nn.Sequential(
            nn.Conv2d(in_channels=120, out_channels=120, kernel_size=(1, 2), stride=(1, 2),  bias=False),
            nn.Dropout(p=0.1),
            nn.ReLU(),
            nn.Conv2d(in_channels=120, out_channels=120, kernel_size=(1, 10), padding='same', bias=False),
            nn.ReLU(),
            nn.Dropout(p=0.95),
        )

        self.classify = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=120 * 1 * 125, out_features=40, bias=True),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        x = self.firstconv(x)
        x = self.separableconv2(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.classify(x)
        return x


class SSVEPFormer(nn.Module):
    def __init__(self, C, H, W, N):
        super(SSVEPFormer, self).__init__()

        # Channel combination block (Conv2d)
        self.channel_combination = nn.Sequential(
            nn.Conv2d(C, 2 * C, kernel_size=(1, 1), padding=(0, 0)),  # Kernel size (1, 1), no padding needed
            nn.LayerNorm([H, W]),  # Normalize across (H, W)
            nn.GELU(),
            nn.Dropout(0.5)
        )

        # SSVEPformer encoder: Sub-encoders (×2)
        self.sub_encoder = nn.ModuleList([
            nn.Sequential(
                # CNN module (Conv2d with dynamic same padding)
                nn.LayerNorm([H, W]),
                nn.Conv2d(2 * C, 2 * C, kernel_size=(1, 31), padding=(0, 15)),  # Padding for kernel_size=(1, 31)
                nn.LayerNorm([H, W]),
                nn.GELU(),
                nn.Dropout(0.5)
            ),
            nn.Sequential(
                # Channel MLP module
                nn.LayerNorm([H, W]),
                nn.Conv2d(2 * C, 2 * C, kernel_size=(1, 1), padding=(0, 0)),  # Kernel size (1, 1), no padding needed
                nn.GELU(),
                nn.Dropout(0.5)
            )
        ])

        # Residual connections for Sub-encoders
        self.residual1 = nn.Identity()
        self.residual2 = nn.Identity()

        # MLP head
        self.mlp_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(2 * C * H * W, 6 * N),  # Adjusted input size
            nn.LayerNorm([6 * N]),
            nn.GELU(),
            nn.Dropout(0.8),
            nn.Linear(6 * N, N)
        )

    def forward(self, x):
        # Print input shape for debugging
        # Input: (Batch, C, H, W)
        x = self.channel_combination(x)  # (Batch, 2 * C, H, W

        # Sub-encoders with residual connections
        residual = x
        for layer in self.sub_encoder[0]:
            x = layer(x)
        x += self.residual1(residual)  # Residual1

        residual = x
        for layer in self.sub_encoder[1]:
            x = layer(x)
        x += self.residual2(residual)  # Residual2

        # MLP head
        x = self.mlp_head(x)

        return x

    def forward(self, x):
        # Print input shape

        # Input: (Batch, C, H, W)
        x = self.channel_combination(x)  # (Batch, 2 * C, H, W)

        # Sub-encoders with residual connections
        residual = x
        for layer in self.sub_encoder[0]:
            x = layer(x)
        x += self.residual1(residual)  # Residual1

        residual = x
        for layer in self.sub_encoder[1]:
            x = layer(x)
        x += self.residual2(residual)  # Residual2

        # MLP head
        x = self.mlp_head(x)

        return x



class EfficientSE(nn.Module):
    """计算高效的SE变体"""

    def __init__(self, channel, reduction=8):###8
        super().__init__()
        # 使用一维卷积替代全连接
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # 1D卷积实现通道交互
        self.conv1d = nn.Sequential(
            nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

        # 深度可分离卷积版本
        self.depthwise_se = nn.Sequential(
            nn.Conv2d(channel, channel, 3, padding=1, groups=channel, bias=False),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channel, max(channel // reduction, 8), 1),
            nn.ReLU(),
            nn.Conv2d(max(channel // reduction, 8), channel, 1),
            nn.Sigmoid()
        )

        self.combine_weight = nn.Parameter(torch.tensor(0.5))###0.5

    def forward(self, x):
        b, c, h, w = x.size()

        # 方法1：1D卷积
        y_1d = self.avg_pool(x).squeeze(-1)  # [B, C, 1]
        y_1d = self.conv1d(y_1d.transpose(1, 2)).transpose(1, 2)  # [B, C, 1]
        y_1d = y_1d.unsqueeze(-1)  # [B, C, 1, 1]

        # 方法2：深度可分离
        y_dw = self.depthwise_se(x)

        # 自适应融合
        weight = torch.sigmoid(self.combine_weight)
        y = weight * y_1d + (1 - weight) * y_dw

        return x * y

class ChannelAttention2D(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        # 2D自适应平均池化，输出大小为1x1
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.se = nn.Sequential(
            # 使用1x1卷积进行通道压缩和扩展
            nn.Conv2d(channel, channel // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, kernel_size=1, bias=False)
        )
        # 使用sigmoid激活函数生成[0,1]的注意力权重
        self.sigmoid = nn.Sigmoid()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x, return_att=False):
        """
        前向传播

        Args:
            x: 输入张量 [B, C, H, W]
            return_att: 是否返回注意力权重

        Returns:
            如果 return_att=True: (输出, 注意力权重)
            如果 return_att=False: 输出
        """
        # x的形状: [batch_size, channels, height, width]
        residual = x

        # 全局平均池化: [B, C, H, W] -> [B, C, 1, 1]
        avg_result = self.avgpool(x)

        # SE模块处理: [B, C, 1, 1] -> [B, C, 1, 1]
        avg_out = self.se(avg_result)

        # 生成通道注意力权重，使用sigmoid确保值在[0,1]之间
        channel_att = self.sigmoid(avg_out)

        # 应用注意力权重: 广播机制自动处理
        out = x * channel_att

        # 残差连接
        out = out + residual

        if return_att:
            return out, channel_att
        return out



