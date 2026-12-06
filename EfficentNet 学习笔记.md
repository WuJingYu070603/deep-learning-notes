# EfficentNet 学习笔记

## 一、EfficentNet v1

## 1.扩大卷积网络的探索

<img src="C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20261118133213023.png" alt="image-20261118133213023" style="zoom: 80%;" />

<img src="C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20261118133330737.png" alt="image-20261118133330737" style="zoom:50%;" />

+ 增加网络的深度depth，可以获得丰富复杂的特征。同时也会面临梯度消失，训练困难的问题。
+ 增加网络的宽度width，可以获得更高细粒度的特征，也容易训练。但width很大深度很浅的网络，会面临难以学习到更深层特征的问题。
+ 增加分辨率resolution，可以获得更多潜在细粒度的特征模板，但分辨率较高时，准确度的收益会减小。

## 2.网络的搭建

### 2.1 MBConv

![image-20261118134645827](C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20261118134645827.png)

+ 第一层卷积的作用是把输入的通道数扩大为n倍，有n个卷积核。
+ n=1时不要第一个卷积核，与MobileNet相同。
+ 只有使用ShortCut的时候才会使用Droupout

### 2.2 SE

<img src="C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20261118135354511.png" alt="image-20261118135354511" style="zoom:50%;" />

+ 这个SE模块和MobileNetv3里的很相似，只要少数不同。
+ 第一个全连接层的节点数是输入该MBConv的特征矩阵的channels的1/4。
+ 第二个全连接层节点数是DW层输出的channels

### 2.3 EfficentNet-B0网络配置

<img src="C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20261118134353526.png" alt="image-20261118134353526" style="zoom:50%;" />

#### 2.4其他的配置w

<img src="./PyTorch Imgs/image-20261118162604842.png" alt="image-20261118162604842" style="zoom:50%;" />

+ dropout_rate是指的是模型最后一个全连接层（分类层）前的 Dropout 层的参数。
+ drop_connect_rate是MBConv里Dropout的参数

### 3.代码示例

~~~python

import math
from functools import partial
from collections import OrderedDict 

import torch
import torch.nn as nn
from torch.nn import functional as F  

def _make_divisible(ch, divisor=8, min_ch=None):  # 把通道数调整到 divisor(默认8) 的整数倍，让硬件计算更高效
    if min_ch is None:               # 如果没有指定最小通道数
        min_ch = divisor             # 就把最小值设为 divisor（即至少 8）
    # 四舍五入到最近的 8 的倍数：ch + divisor/2 后整除再乘 divisor，同时不小于 min_ch
    new_ch = max(min_ch, int(ch + divisor / 2) // divisor * divisor)
    if new_ch < 0.9 * ch:            # 如果调整后比原通道数少了 10% 以上（缩水太多）
        new_ch += divisor            # 就再加一个 divisor，避免过度削减通道
    return

class ConvBNActivation(nn.Sequential):   # 把"卷积→归一化→激活"三步串成一个模块

    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1,
                 groups=1, norm_layer=None, activation_layer=None):
        padding = (kernel_size - 1) // 2  # 自动算 padding，让 stride=1 时输入输出尺寸不变（same padding）
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d  # 默认用批归一化 BN
        if activation_layer is None:
            activation_layer = nn.SiLU   # 默认用 SiLU
        super().__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride,
                      padding=padding, groups=groups, bias=False),
            norm_layer(out_planes),
            activation_layer(),
        )

class SqueezeExcitation(nn.Module):

    def __init__(self, input_c, expand_c, squeeze_factor=4):
        super().__init__()
        squeeze_c = input_c // squeeze_factor  # 压缩后的通道数 = 输入通道 / 4（先降维，减少计算量）
        self.fc1 = nn.Conv2d(expand_c, squeeze_c, 1)  #  用 1x1 卷积降维（相当于全连接，把通道压到 squeeze_c）
        self.ac1 = nn.SiLU()
        self.fc2 = nn.Conv2d(squeeze_c, expand_c, 1)  # 1x1 卷积升维，把通道还原回 expand_c
        self.ac2 = nn.Sigmoid()          # Sigmoid 把每个通道的权重压到 0~1 之间

    def forward(self, x):
        scale = F.adaptive_avg_pool2d(x, output_size=(1, 1))
        scale = self.fc1(scale)
        scale = self.ac1(scale)
        scale = self.fc2(scale)
        scale = self.ac2(scale)
        return scale * x

class InvertedResidualConfig:        # 存放倒残差块的各项超参数
  "
    def __init__(self, kernel, input_c, out_c, expanded_ratio, stride,  # 卷积核、输入/输出通道、扩张比、步长
                 use_se, index, width_coefficient):                       # 是否用SE、块的名字(如1a)、通道宽度缩放系数
        self.input_c = _make_divisible(input_c * width_coefficient, 8)  # 输入通道 × 宽度系数，再对齐到 8 的倍数
        self.kernel = kernel         # 深度卷积核大小（3 或 5）
        self.expanded_c = self.input_c * expanded_ratio  # 升维后的通道数 = 输入通道 × 扩张比（如 6 倍）
        self.out_c = _make_divisible(out_c * width_coefficient, 8)      # 输出通道 × 宽度系数，再对齐到 8 的倍数
        self.use_se = use_se
        self.stride = stride
        self.index = index

class InvertedResidual(nn.Module):

    def __init__(self, cnf, norm_layer):  # cnf: 上面的配置对象；norm_layer: 归一化层构造器
        super().__init__()

        self.use_res_connect = (cnf.stride == 1 and cnf.input_c == cnf.out_c)

        layers = OrderedDict()       # 有序字典：按顺序存每一步
        # 升维
        if cnf.expanded_c != cnf.input_c:        # 扩张比为 1 时不需要升维，跳过这一步
            layers["expand_conv"] = ConvBNActivation(  # 1x1 卷积把通道从 input_c 升到 expanded_c
                cnf.input_c, cnf.expanded_c, 1, norm_layer=norm_layer)
        # dw卷积
        layers["dwconv"] = ConvBNActivation(
            cnf.expanded_c, cnf.expanded_c, cnf.kernel, stride=cnf.stride,
            groups=cnf.expanded_c, norm_layer=norm_layer)
        # SE
        if cnf.use_se:
            layers["se"] = SqueezeExcitation(cnf.input_c, cnf.expanded_c)

        layers["project_conv"] = ConvBNActivation(  # 1x1 卷积把通道从 expanded_c 降回 out_c
            cnf.expanded_c, cnf.out_c, 1, norm_layer=norm_layer,
            activation_layer=nn.Identity)        # Identity 恒等映射 不加激活

        self.block = nn.Sequential(layers)

    def forward(self, x):
        result = self.block(x)
        if self.use_res_connect:
            result += x
        return result


class EfficientNet(nn.Module):
    def __init__(self, width_coefficient, depth_coefficient, num_classes=1000,
                 dropout_rate=0.2, norm_layer=None):  # 分类头的 dropout 概率、归一化层（None 则用默认配置）
        super().__init__()

        if norm_layer is None:       # 若没传归一化层
            norm_layer = partial(nn.BatchNorm2d, eps=1e-3, momentum=0.1)  # 用偏函数固定 BN 的 eps/momentum

        # 卷积核, 输入通道, 输出通道, 扩张比, 步长, 用SE, 重复次数
        default_cnf = [
            [3, 32, 16, 1, 1, True, 1],
            [3, 16, 24, 6, 2, True, 2],
            [5, 24, 40, 6, 2, True, 2],
            [3, 40, 80, 6, 2, True, 3],
            [5, 80, 112, 6, 1, True, 3],
            [5, 112, 192, 6, 2, True, 4],
            [3, 192, 320, 6, 1, True, 1],
        ]

        def round_repeats(repeats):  # 根据深度缩放系数，算这个 stage 实际要重复几个块
            return int(math.ceil(depth_coefficient * repeats))  # 乘系数后向上取整（B0 系数为1.0，所以不变）


        inverted_residual_setting = []  # 最终得到的是逐个的配置列表
        for stage, args in enumerate(default_cnf):  # 遍历 7 个 stage
            cnf = args[:-1]             # 取前 6 项（去掉最后的重复次数）
            for i in range(round_repeats(args[-1])):  # 该 stage 要重复几个块，就循环几次
                if i > 0:               # 从第 2 个块开始，stride都等于1，in_channels=out_channels

                    cnf[-2] = 1
                    cnf[1] = cnf[2]
                index = str(stage + 1) + chr(i + 97)  # 给块的命名：1a, 2a, 2b, ：stage号从1开始，chr(97)='a' 表示重复的第几次
                inverted_residual_setting.append(     # 把这个块的配置对象加入列表
                    InvertedResidualConfig(*cnf, index, width_coefficient))

        adjust = lambda ch: _make_divisible(ch * width_coefficient, 8)  # 按宽度系数缩放通道数并对齐到 8 的倍数
        layers = OrderedDict()       # 有序字典：按插入顺序构建所有特征提取层

        # 初始卷积
        layers["stem_conv"] = ConvBNActivation(  # stem：网络第一层，3通道输入 → 32通道
            3, adjust(32), 3, stride=2, norm_layer=norm_layer)  # 3x3卷积, stride=2 先把 224 下采样到 112

        # 倒残差块
        for cnf in inverted_residual_setting:
            layers[cnf.index] = InvertedResidual(cnf, norm_layer)  # 用 cnf.index（如"1a"）作为层名

        # 顶部卷积
        last_out = adjust(1280)      # 分类前的通道数 1280（按宽度系数缩放后）
        layers["top"] = ConvBNActivation(  # top：1x1 卷积把最后一个块的通道升到 1280
            inverted_residual_setting[-1].out_c, last_out, 1, norm_layer=norm_layer)

        self.features = nn.Sequential(layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        classifier = []
        if dropout_rate > 0:
            classifier.append(nn.Dropout(p=dropout_rate, inplace=True))  # 训练时随机丢弃部分神经元，防过拟合
        classifier.append(nn.Linear(last_out, num_classes))  # 全连接层：1280 → 类别数
        self.classifier = nn.Sequential(*classifier)  # 打包成顺序模块

        # 初始化权重
        for m in self.modules():    
            if isinstance(m, nn.Conv2d): 
                nn.init.kaiming_normal_(m.weight, mode="fan_out") 
                if m.bias is not None:   
                    nn.init.zeros_(m.bias) 
            elif isinstance(m, nn.BatchNorm2d):  
                nn.init.ones_(m.weight) 
                nn.init.zeros_(m.bias)  
            elif isinstance(m, nn.Linear):  
                nn.init.normal_(m.weight, 0, 0.01)  
                nn.init.zeros_(m.bias) 

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def efficientnet_b0(num_classes=100):
    """EfficientNet-B0, 输入 224x224。"""
    return EfficientNet(width_coefficient=1.0, depth_coefficient=1.0,
                        dropout_rate=0.2, num_classes=num_classes)     

~~~

### 4.在ImageNette上的表现

|      | 指标           | 数值                   |
| :--- | :------------- | :--------------------- |
|      | 参数量         | 4.02 M                 |
|      | MACs           | 0.4116 G               |
|      | FLOPs          | 0.8231 G（≈ 2 × MACs） |
|      | 最佳验证 Top-1 | 86.73%                 |
|      | 总训练时间     | 34.69 分钟             |
