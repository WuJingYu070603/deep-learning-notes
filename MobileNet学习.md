# MobileNet学习

## 一.MobileNet v1

### 1.研究背景

谷歌团队提出的，用于移动设备的轻量级网络，在小幅度减小 准确率的情况下，大大地减小参数和运算量。

### 2.Depthwise Convolution (DW卷积)

+ 卷积核channel=1

+ 一个卷积核对应一个输入矩阵的channel，和一个输出矩阵的channel

  <img src="C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20261102203243153.png" alt="image-20261102203243153" style="zoom: 80%;" />



### 3.PW卷积

+ 普通卷积只不过卷积核的大小为1

+ DW卷积和PW卷积共同组成Depthwise Separabale Conv

  

~~~python

import torch
from torch import nn


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积：DW 卷积 + PW（1×1）卷积"""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.block = nn.Sequential(
            # Depthwise convolution：每个输入通道独立卷积
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),

            # Pointwise convolution：混合通道并调整通道数
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MobileNetV1(nn.Module):
    def __init__(self, num_classes=100, width_mult=1.0):
        super().__init__()

        def channels(c):
            return max(1, int(c * width_mult))

        # (输出通道数, stride)
        settings = [
            (64, 1),
            (128, 2),
            (128, 1),
            (256, 2),
            (256, 1),
            (512, 2),
            (512, 1),
            (512, 1),
            (512, 1),
            (512, 1),
            (512, 1),
            (1024, 2),
            (1024, 1),
        ]

        layers = [
            # 标准卷积
            nn.Conv2d(
                3,
                channels(32),
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels(32)),
            nn.ReLU(inplace=True),
        ]

        in_channels = channels(32)

        for out_channels, stride in settings:
            out_channels = channels(out_channels)
            layers.append(
                DepthwiseSeparableConv(
                    in_channels,
                    out_channels,
                    stride=stride,
                )
            )
            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)



~~~



## 二.MobileNet V2

### 1.倒残差网络结构

传统ResNet的结构通常是先降维，再特征提取，最后升维。

倒残差结构却是先升维，再特征提取，最后降维。和传统的残差正好相反，所以叫倒残差。

<img src="C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20261102205947258.png" alt="image-20261102205947258" style="zoom:50%;" />



### 2.Linear Bottleneck

在最后经过1x1卷积之后，直接线性输出，不使用ReLU。因为ReLU会破坏低维的数据特征。

<img src="https://images.openai.com/static-rsc-4/Iu9HO0ZDa7cVzHiKLyCk5NgbmmOz7m16l7w5XBN5DMU7Ar6bAqGNHi-m2fZaztF6p_heNjiK4O7VHcPuTCE2GLbcY93GaHAdl9TrgYRmygC6TE214o-tJclsLWuz27VnztqSTQTTjGzWuuSvNN4Yfh1u-JKAVXl3fjre70VWqqM?purpose=inline" alt="MovileNet v2" style="zoom: 67%;" />

规则注意：只有输入输出尺寸通道数相同时才进行残差链接（为什么不用1*1卷积改变尺寸在残差？：该网络追求轻量化，这是一个节约计算资源的规则）

### 3.代码实现

![image-20261104165303603](./PyTorch Imgs/image-20261104165303603.png)

观察这个表格，可以看到整个网络结构主要是bottleneck的重复，因此写好bottleneck及其重要。

~~~python
from torch import nn
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(Bottleneck, self).__init__()

        hidden_channels = int(in_channels * expand_ratio)#expand_ratio是扩展因子，用于放大通道数

        self.use_shortcut = (
            stride == 1 and in_channels == out_channels
        )
        layers = [] #建立一个空列表用于储存网络层。

        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_channels,
                          kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU6(inplace=True)
            ]) #这一层是PW卷积，用于扩展通道数，如果扩展因子=1，就没有必要。

        layers.extend([
            #DW卷积
            nn.Conv2d(hidden_channels, hidden_channels,
                      kernel_size=3, stride=stride, padding=1,
                      groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
			#pw卷积，压缩通道数
            nn.Conv2d(hidden_channels, out_channels,
                      kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ])

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_shortcut:
            return x + self.block(x)
        return self.block(x)



def make_layers(in_channels, out_channels, stride, expand_ratio, n):

    layers = []

    # 第一个 Bottleneck
    layers.append(
        Bottleneck(in_channels, out_channels, stride, expand_ratio)
    )

    # 后面的 Bottleneck
    for i in range(1, n):
        layers.append(
            Bottleneck(out_channels, out_channels, 1, expand_ratio)
        )

    return nn.Sequential(*layers)



class mobilenet_v2(nn.Module):
    def __init__(self,num_classes):
        super(mobilenet_v2, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1,padding=1,bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(),
            make_layers(32, 16, stride=1, expand_ratio=1,n=1),
            make_layers(16, 24, stride=2, expand_ratio=6,n=2),
            make_layers(24, 32, stride=2, expand_ratio=6,n=3),
            make_layers(32, 64, stride=2, expand_ratio=6,n=4),
            make_layers(64, 96, stride=1, expand_ratio=6,n=3),
            make_layers(96, 160, stride=2, expand_ratio=6,n=3),
            make_layers(160, 320, stride=1, expand_ratio=6,n=1),
            nn.Conv2d(320, 1280, kernel_size=1, bias=False,stride=1),
            nn.BatchNorm2d(1280),
            nn.ReLU6(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(1280, num_classes, kernel_size=1, bias=False),#相当于一个全连接层。
            nn.Flatten(),

        )

    def forward(self, x):
        return self.model(x)

~~~

## 三、MobileNet V3

### 1.BLOCK的更新（bneck）

![image-20261108151344683](./PyTorch Imgs/image-20261108151344683.png)

#### 加入了SE模块（注意力机制）

![image-20261108152134072](./PyTorch Imgs/image-20261108152134072.png)



+   **Squeeze**：先是进行全局平均池化池化操作，把每个通道压缩为一个数，获得一个一维向量。相当于把每个通道的信息，压缩成一个数。

+  **Excitation**：一个全连接层（1x1卷积），把通道数降到1/4。再ReLU激活 再一个全连接层（1x1卷积），回复通道数，用**Hard Sigmoid** 激活，输出 0~1 之间的权重。把整个向量当成一个整体来处理，让网络自己寻找通道之间的关系。

+  **Scale**:把得到的 `C` 个权重分别乘回对应通道，重要通道被放大，不重要通道被抑制。

  注意的点：

  + 为什么先降维再升维？降低参数数量，减少运算。
  + 为什么最后要用Hard Sigmoid激活？SE要生成的是权重，需要把每个值压缩到0-1之间。
  
  ### 2.激活函数的重新设计
  
  #### 用Hard Sigmoid替换Sigmoid
  
  Sigmoid ：σ(x)=1/(1+e⁻ˣ)有着指数计算量过大，量化不友好的问题，所以提出了
  
  Hard Sigmoid：h-sigmoid(*x*)= ReLU6(*x*+3)/6 
  
  ![image-20261109153310430](./PyTorch Imgs/image-20261109153310430.png)
  
  仍然可以完成Sigmoid函数的任务，同时降低了运算量。
  
  #### 用h-swish替代swish
  
  swish(*x*)=*x*⋅*σ*(*x*)同样有着指数运算计算量大，而且量化不够稳定的问题。
  
  所以提出了h-swish=*x*⋅hard-sigmoid(x)来替代swish(x)
  
  ![image-20261109154738967](./PyTorch Imgs/image-20261109154738967.png)
  
  
  
  #### 为什么Sigmoid计算量大，量化不友好？
  
  + Sigmoid多为指数，除法运算，在硬件上比加法，乘法计算量高。
  
  + 量化：数据类型从FP32 → INT8，给每一层算一个缩放因子和零点，把原来的小数映射到 -128~127 之间。推理时用整数做乘加运算，速度更快、更省电。
  
    比如原来权重是 0.123，量化后可能变成整数 31；反量化时再乘回缩放因子，近似还原成 0.122 左右。
  
  + sigmoid 的输出永远在 **0 到 1** 之间。
    量化相当于把连续数值放进有限个格子里，比如 INT8 只有 256 个格子。sigmoid 又喜欢把很多值压得特别接近 0 或 1，中间变化还很快。结果就是：很多小数值被四舍五入成 0；重要细节被压没；不同硬件计算方式不一样，结果还可能误差大。

### 3.代码的实现

<img src="./PyTorch Imgs/image-20261109212744044.png" alt="image-20261109212744044" style="zoom: 200%;" />

~~~python

import torch
from torch import nn
def NL(use_hs):
    if use_hs:
        return nn.Hardswish()
    else:
        return nn.ReLU6(inplace=True)
# SE 注意力机制
class SELayer(nn.Module):
    def __init__(self, in_channel, squeeze_factor=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        squeeze_channel = max(1, in_channel // squeeze_factor)
        self.fc1 = nn.Conv2d(in_channel, squeeze_channel, kernel_size=1)
        self.fc2 = nn.Conv2d(squeeze_channel, in_channel, kernel_size=1)
        self.sigmoid = nn.Hardsigmoid()
        self.ReLU = nn.ReLU(inplace=True)
    def forward(self, x):
        scale = self.avg_pool(x)
        scale = self.fc1(scale)
        scale = self.ReLU(scale)
        scale = self.fc2(scale)
        scale = self.sigmoid(scale)
        return x * scale
# 倒残差模块
class bneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride,
                 use_se, use_hs, exp_size, squeeze_factor=4):

        super(bneck, self).__init__()

        self.use_shortcut = (
            stride == 1 and in_channels == out_channels
        )
        layers = []
        layers.extend([
            nn.Conv2d(
                in_channels, exp_size,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(exp_size),
            NL(use_hs)
        ])
        layers.extend([
            nn.Conv2d(
                exp_size, exp_size,
                kernel_size=3,
                stride=stride,
                groups=exp_size,
                bias=False,
                padding=1
            ),
            nn.BatchNorm2d(exp_size),
            NL(use_hs)
        ])
        # 3. SE 注意力机制
        if use_se:
            layers.append(
                SELayer(exp_size, squeeze_factor)
            )
        # 4. 1×1 卷积：通道压缩
        layers.extend([
            nn.Conv2d(
                exp_size, out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels)
        ])
        self.layers = nn.Sequential(*layers)
    def forward(self, x):
        if self.use_shortcut:
            return x + self.layers(x)
        return self.layers(x)
# MobileNetV3
class MobileNetV3(nn.Module):
    def __init__(self, num_classes=100):
        super(MobileNetV3, self).__init__()
        # [输入通道, 输出通道, 扩展通道, SE, Hardswish, stride]
        cfg = [
            [16,   16,  16,  False, False, 1],
            [16,   24,  64,  False, False, 2],
            [24,   24,  72,  False, False, 1],
            [24,   40,  72,  True,  True,  2],
            [40,   40,  120, True,  True,  1],
            [40,   40,  120, True,  True,  1],
            [40,   80,  240, False, True,  2],
            [80,   80,  200, False, True,  1],
            [80,   80,  184, False, True,  1],
            [80,   80,  184, False, True,  1],
            [80,   112, 480, True,  True,  1],
            [112,  112, 672, True,  True,  1],
            [112,  160, 672, True,  True,  2],
            [160,  160, 960, True,  True,  1],
            [160,  160, 960, True,  True,  1],
        ]
        input_channel = 16
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                3, input_channel,
                kernel_size=3,
                stride=1,  # CIFAR-100 使用 32×32 输入，设置为1不让它过早丢失很多特征
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(input_channel),
            NL(use_hs=True)
        )
        blocks = []
        for in_c, out_c, exp, se, hs, s in cfg:
            blocks.append(
                bneck(in_c, out_c, s, se, hs, exp)
            )
            input_channel = out_c
        self.blocks = nn.Sequential(*blocks)
        # 最后的 1×1 卷积
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                input_channel, 960,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(960),
            NL(use_hs=True)
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(
                960, 1280,
                kernel_size=1,
                bias=False
            ),
            NL(use_hs=True),
            nn.Conv2d(
                1280, num_classes,
                kernel_size=1,
                bias=False
            )
        )
    def forward(self, x):
        x = self.conv1(x)
        x = self.blocks(x)
        x = self.conv2(x)
        x = self.avgpool(x)
        x = self.fc(x)
        x = torch.flatten(x, 1)
        return x

~~~

## 四、MobileNet V4

### 1.UIB（Universal Inverted Bottleneck，通用倒置瓶颈）

![image-20261112123759612](./PyTorch Imgs/image-20261112123759612.png)

它是 MobileNetV4 的核心母模板，在传统倒残差瓶颈上增加**两处可选深度卷积 DW**，用同一套流水线，通过 “开 / 关这两个 DW”，直接变出 4 种流行模块.交给 NAS 自动挑选.

| 变式         | 包含激活函数的流程                                           |
| ------------ | ------------------------------------------------------------ |
| **IB**       | `1×1扩展卷积 → BN → SiLU → DW 卷积 → BN → SiLU → 1×1 投影 → BN` |
| **ConvNext** | `DW 卷积 → BN → 1×1 PW → GELU → 1×1 PW → 残差相加`           |
| **FFN**      | `1×1 扩展卷积 → GELU → 1×1 投影 → BN → 残差相加`             |
| **ExtraDW**  | `输入 DW 卷积 → BN → SiLU → 1×1 扩展卷积 → BN → SiLU → 中间 DW 卷积 → BN → SiLU → 1×1 投影 → BN` |
| Fused IB     | 输入 → k×k 普通卷积（扩展通道） → BN → SiLU → 1×1 投影卷积 → BN → 输出 |
|              |                                                              |

### 2.GELU和SiLU激活函数

| 项目         | GELU                                                   | SiLU（也称 Swish）                       |
| ------------ | ------------------------------------------------------ | ---------------------------------------- |
| 全称         | Gaussian Error Linear Unit                             | Sigmoid Linear Unit                      |
| 公式         | \(x\Phi(x)\)，\(\Phi(x)\) 是标准正态分布的累积分布函数 | \(x\sigma(x)=\frac{x}{1+e^{-x}}\)        |
| 曲线特点     | GELU 更准但更计算量大，常用于 Transformer、FFN 等结构  | SiLU 更便宜且精度接近，常用于 CNN 等结构 |
| PyTorch 写法 | `nn.GELU()`                                            | `nn.SiLU()`                              |
|              |                                                        |                                          |
|              |                                                        |                                          |
|              |                                                        |                                          |

<img src="./PyTorch Imgs/image-20261116172037455.png" alt="image-20261116172037455" style="zoom:50%;" />

### 3.网络搭建

![image-20261112220027367](./PyTorch Imgs/image-20261112220027367.png)

| Input     | Block    | DW K₁ | DW K₂ | Expanded Dim | Output Dim | Stride |
| --------- | -------- | ----- | ----- | ------------ | ---------- | ------ |
| 256² × 3  | Conv2D   | -     | 3×3   | -            | 32         | 2      |
| 128² × 32 | FusedIB  | -     | 3×3   | 128          | 48         | 2      |
| 64² × 48  | ExtraDW  | 3×3   | 5×5   | 192          | 80         | 2      |
| 32² × 80  | ExtraDW  | 3×3   | 3×3   | 160          | 80         | 1      |
| 32² × 80  | ExtraDW  | 3×3   | 5×5   | 480          | 160        | 2      |
| 16² × 160 | ExtraDW  | 3×3   | 3×3   | 640          | 160        | 1      |
| 16² × 160 | ExtraDW  | 3×3   | 3×3   | 640          | 160        | 1      |
| 16² × 160 | ExtraDW  | 3×3   | 5×5   | 640          | 160        | 1      |
| 16² × 160 | ExtraDW  | 3×3   | 3×3   | 640          | 160        | 1      |
| 16² × 160 | ConvNext | 3×3   | -     | 640          | 160        | 1      |
| 16² × 160 | FFN      | -     | -     | 320          | 160        | 1      |
| 16² × 160 | ConvNext | 3×3   | -     | 640          | 160        | 1      |
| 16² × 160 | ExtraDW  | 5×5   | 5×5   | 960          | 256        | 2      |
| 8² × 256  | ExtraDW  | 5×5   | 5×5   | 1024         | 256        | 1      |
| 8² × 256  | ExtraDW  | 3×3   | 5×5   | 1024         | 256        | 1      |
| 8² × 256  | ExtraDW  | 3×3   | 5×5   | 1024         | 256        | 1      |
| 8² × 256  | FFN      | -     | -     | 1024         | 256        | 1      |
| 8² × 256  | ConvNext | 3×3   | -     | 1024         | 256        | 1      |
| 8² × 256  | ExtraDW  | 3×3   | 5×5   | 512          | 256        | 1      |
| 8² × 256  | ExtraDW  | 5×5   | 5×5   | 1024         | 256        | 1      |
| 8² × 256  | FFN      | -     | -     | 1024         | 256        | 1      |
| 8² × 256  | FFN      | -     | -     | 1024         | 256        | 1      |
| 8² × 256  | ConvNext | 5×5   | -     | 512          | 256        | 1      |
| 8² × 256  | Conv2D   | -     | 1×1   | -            | 960        | 1      |
| 8² × 960  | AvgPool  | -     | 8×8   | -            | 960        | 1      |
| 1² × 960  | Conv2D   | -     | 1×1   | -            | 1280       | 1      |
| 1² × 1280 | Conv2D   | -     | 1×1   | -            | 1000       | 1      |

~~~python
import torch
from torch import nn
class UIB(nn.Module):
    def __init__(
        self,
        in_channels,
        expanded_channels,
        out_channels,
        dw1_ks=3,
        dw2_ks=3,
        stride=1,
        use_dw1=False,
        use_dw2=True,
    ):
        super().__init__()
        layers = []
        if use_dw1:
            layers.extend([
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel_size=dw1_ks,
                    stride=stride,
                    padding=dw1_ks // 2,#stride=1时，让特征图的高和宽大小不变，如卷积核为3，padding=1，卷积核为5，padding=2，
                    groups=in_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(in_channels),
                nn.SiLU(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(
                in_channels, expanded_channels, kernel_size=1, bias=True
            ),
            nn.BatchNorm2d(expanded_channels),
            nn.SiLU(inplace=True),
        ]) #PW卷积
        if use_dw2:
            layers.extend([
                nn.Conv2d(
                    expanded_channels,
                    expanded_channels,
                    kernel_size=dw2_ks,
                    stride=1,
                    padding=dw2_ks // 2,
                    groups=expanded_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(expanded_channels),
                nn.SiLU(inplace=True),
            ])

        layers.extend([
            nn.Conv2d(
                expanded_channels, out_channels, kernel_size=1, bias=True
            ),
            nn.BatchNorm2d(out_channels),
        ])
        self.model = nn.Sequential(*layers)
        self.use_residual = stride == 1 and in_channels == out_channels
    def forward(self, x):
        y = self.model(x)
        return x + y if self.use_residual else y
class Fused_IB(nn.Module):
    def __init__(
        self, in_ch, out_ch, expanded_ch, kernel_size=3, stride=1
    ):
        super().__init__()
        self.expand = nn.Sequential(
            nn.Conv2d(
                in_ch,
                expanded_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(expanded_ch),
            nn.SiLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(expanded_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.use_residual = stride == 1 and in_ch == out_ch
    def forward(self, x):
        y = self.project(self.expand(x))
        return x + y if self.use_residual else y
class ExtraDW(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        expanded_ch,
        dw_k1=3,
        dw_k2=3,
        stride=1,
    ):
        super().__init__()
        self.block = UIB(
            in_channels=in_ch,
            expanded_channels=expanded_ch,
            out_channels=out_ch,
            dw1_ks=dw_k1,
            dw2_ks=dw_k2,
            stride=stride,
            use_dw1=True,
            use_dw2=True,
        )
    def forward(self, x):
        return self.block(x)
class ConvNextBlock(nn.Module):
    def __init__(self, channels, expanded_ch, kernel_size=3):
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
        )
        self.pw1 = nn.Conv2d(channels, expanded_ch, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(expanded_ch, channels, kernel_size=1)
    def forward(self, x):
        y = self.dw(x)
        y = self.pw2(self.act(self.pw1(y)))
        return x + y
class FFN(nn.Module):
    def __init__(self, channels, hidden_ch):
        super().__init__()
        self.net = nn.Sequential(
            # 两个PW
            nn.Conv2d(channels, hidden_ch, kernel_size=1,bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_ch, channels, kernel_size=1,bias=True),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.net(x)
class MobileNetV4(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        self.features = nn.Sequential(
            # CIFAR-100 输入：32×32×3 -> 32×32×32
            nn.Conv2d(
                3, 32, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            # 32×32×32 -> 32×32×48
            Fused_IB(32, 48, 128, kernel_size=3, stride=1),
            # 32×32×48 -> 16×16×80
            ExtraDW(48, 80, 192, dw_k1=3, dw_k2=5, stride=2),
            # 16×16×80
            ExtraDW(80, 80, 160, dw_k1=3, dw_k2=3, stride=1),
            # 16×16×80 -> 8×8×160
            ExtraDW(80, 160, 480, dw_k1=3, dw_k2=5, stride=2),
            # 8×8×160
            ExtraDW(160, 160, 640, dw_k1=3, dw_k2=3),
            ExtraDW(160, 160, 640, dw_k1=3, dw_k2=3),
            ExtraDW(160, 160, 640, dw_k1=3, dw_k2=5),
            ExtraDW(160, 160, 640, dw_k1=3, dw_k2=3),
            ConvNextBlock(160, 640, kernel_size=3),
            FFN(160, 320),
            ConvNextBlock(160, 640, kernel_size=3),
            # 8×8×160 -> 4×4×256
            ExtraDW(160, 256, 960, dw_k1=5, dw_k2=5, stride=2),
            # 4×4×256
            ExtraDW(256, 256, 1024, dw_k1=5, dw_k2=5),
            ExtraDW(256, 256, 1024, dw_k1=3, dw_k2=5),
            ExtraDW(256, 256, 1024, dw_k1=3, dw_k2=5),
            FFN(256, 1024),
            ConvNextBlock(256, 1024, kernel_size=3),
            ExtraDW(256, 256, 512, dw_k1=3, dw_k2=5),
            ExtraDW(256, 256, 1024, dw_k1=5, dw_k2=5),
            FFN(256, 1024),
            FFN(256, 1024),
            ConvNextBlock(256, 512, kernel_size=5),
            # 4×4×256 -> 4×4×960
            nn.Conv2d(256, 960, kernel_size=1, bias=False),
            nn.BatchNorm2d(960),
            nn.SiLU(inplace=True),
            # 自适应全局池化：4×4×960 -> 1×1×960
            nn.AdaptiveAvgPool2d(1),
            # 分类头：1×1×960 -> 1×1×1280 -> 1×1×100
            nn.Conv2d(960, 1280, kernel_size=1, bias=False),
            nn.BatchNorm2d(1280),
            nn.SiLU(inplace=True),
            nn.Conv2d(1280, num_classes, kernel_size=1),
        )

    def forward(self, x):
        x = self.features(x)
        return torch.flatten(x, 1)    
~~~

## 五、四代实验结果汇总

| 网络模型     | 准确率 | 最佳 Loss | 运行时间   | 参数量 | 计算量（FLOPS） |
| ------------ | ------ | --------- | ---------- | ------ | --------------- |
| MobileNet V1 | 0.51   | 1.82      | 14.25 mins | 3.31M  | 0.0242G         |
| MobileNet V2 | 0.50   | 1.84      | 20.42 mins | 2.35M  | 0.0515G         |
| MobileNet V3 | 0.63   | 1.30      | 46.33 mins | 4.28M  | 0.0431G         |
| MobileNet V4 | 0.69   | 1.26      | 37.67 mins | 8.56M  | 0.501G          |

### 问题：   

#### v2，v3，v1的计算量远低于v4，是否正常？

答：1.V4下采样较晚在32×32->16×16之前，经历了Fused_IB(32, 48, 128, kernel_size=3, stride=1)。

​	2.网络堆叠的层数太多了。

​	 3.v4代码的复现有问题，这个配置不是官方配置

4. NAS（两阶段搜索、跨硬件帕累托）、Mobile‑MQA / Hybrid 版本没有看懂。

## 六、上次讨论问题

#### 1.传统卷积中，特征图是如何在卷积之后得到的？

![image-20261108133522748](./PyTorch Imgs/image-20261108133522748.png)

图中一个卷积核是3*3的尺寸，3的通道数。3个通道分别对应输入的三个通道（比如R、G、B），然后分别得到一组数据，三组数据相加加上偏置，最终得到特征图。

#### 2.随着网络深度增加，卷积核数量的增加，DW卷积是怎样改变的？

![image-20261108134834673](./PyTorch Imgs/image-20261108134834673.png)

矛盾：DW卷积始终保持输入通道数=卷积核数量=输出通道数，如果增加卷积核数量，怎样保持呢？

PW卷积解决了这个问题，逐点卷积通过对输入的每一个像素点进行卷积操作，可以把三个通道的信息进行融合，获得多个特征图，增加了通道数。进而便于增加卷积核数量，也不破坏DW卷积原有规则。  

#### 3.DW+PW卷积减小参数量和计算量为以前的多少

设输入输出通道都是 C，卷积核 k×k，输出空间尺寸 H×W，用 **MACs（乘加次数）** 计：

<img src="./PyTorch Imgs/image-20261118221016544.png" alt="image-20261118221016544" style="zoom: 80%;" />

参数量遵循**完全相同**的公式（把 HW 去掉即可）：

\(\frac{\text{Params}_{\text{DS}}}{\text{Params}_{\text{std}}} = \frac{C k^2 + C^2}{C^2 k^2} = \frac{1}{C} + \frac{1}{k^2}\)
