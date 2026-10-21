# ResNet学习及CIFAR100

## 一、ResNet的学习

### 1.ResNet的思想

随着网络中层数的增加，训练误差反而会升高，于是提出了一种思想：H(x)=F(x)+x，即使输出的目标即包含通过网络的部分，也包含没有通过网络的部分。网络学习的是**残差 F (x)**，不是直接学 H (x)；输出是残差分支输出 + 恒等 shortcut 输入。

<img src="./PyTorch Imgs/resnets_1-1790588427653-3.png" alt="Torch | Training and investigating Residual Nets" style="zoom:50%;" />

### 2.ShortCut捷径链接

ShortCut捷径链接是ResNet的核心，就是绕过网络直接让输出与原始输入相加。

### 3.BasicBlock残差层

<img src="https://pic1.zhimg.com/v2-6a5c7181b49c809f0727c6c2b4531a76_1440w.jpg" alt="ResNet：残差神经网络- 知乎" style="zoom: 25%;" />

其实和之前的VGG很相似，但是要加入ShortCut，如果原始输入尺寸和输出的尺寸大小不同，需要经过一次卷积处理使其相同。

### 4.ResNet18代码实现

网路的框架：

~~~
输入
3 × 32 × 32
┌─────────────────────────────┐
│ Conv2d(3 → 64, 3×3)          │
│ BatchNorm                    │
│ ReLU                        │
└─────────────────────────────
┌─────────────────────────────┐
│ Layer1                       │                    │
│ BasicBlock × 2              │
│ 64 → 64                     │
│ 32×32 → 32×32               │
└─────────────────────────────┘
┌─────────────────────────────┐
│ Layer2                       │
│                             │
│ BasicBlock × 2              │
│ 64 → 128                   │
│ 32×32 → 16×16               │
└─────────────────────────────
┌─────────────────────────────┐
│ Layer3                       │                         │
│ BasicBlock × 2              │
│ 128 → 256                   │
│ 16×16 → 8×8                 │
└─────────────────────────────┘
┌─────────────────────────────┐
│ Layer4                       │
│                             │
│ BasicBlock × 2              │
│ 256 → 512                   │
│ 8×8 → 4×4                   │
└─────────────────────────────┘
    │
    ▼
AdaptiveAvgPool2d(1×1)
    │
    ▼
512 × 1 × 1
    │
    ▼
Flatten
    │
    ▼
512
    │
    ▼
Linear(512 → 100)
    │
    ▼
CIFAR-100 的 100 个类别
~~~

~~~python
from torch import nn
from torch.nn import Flatten
class BasicBlock(nn.Module): #定义残差块
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_chanels)
        self.conv2 = nn.Conv2d(out_channels, out_channels,kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels: #如果残差块stride不等于1或者通道数改变，shortcut就要具备改变尺寸的功能
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity() #保留原来的输出
        self.relu = nn.ReLU(inplace=True)      
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out+=identity
        out = self.relu(out)
        return out
class ResNet18(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        super(ResNet18, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3，padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            #layer1
            BasicBlock(64, 64, stride=1),
            BasicBlock(64, 64, stride=1),
            #layer2
            BasicBlock(64, 128, stride=2),#第一个残差层改变尺寸以获得更多特征
            BasicBlock(128, 128, stride=1),
            #layer3
            BasicBlock(128, 256, stride=2),
            BasicBlock(256, 256, stride=1),
            #layer4
            BasicBlock(256, 512, stride=2),
            BasicBlock(512, 512, stride=1),

            nn.AdaptiveAvgPool2d((1, 1)),#layer4之后每一个图变成了512*4*4，在4*4上取平均变成1*1，降低参数量。
            Flatten(),
            nn.Linear(512 , 100)
        )
    def forward(self, x):
        out = self.net(x)
        return out
~~~

## 二、CIFAR100训练实验

### 1. 目的：因为ResNet的优势就是不会随着卷积层的增加而降低训练质量，所以我想对vgg16，vgg33，ResNet18，ResNet34进行一个实验测试。训练轮数100轮。

## 2.VGG16实验结果

![image-20260924200325971](C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20260924200325971.png)

![image-20260924200000032](C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20260924200000032.png)

![image-20260924200045785](C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20260924200045785.png)

​                                                                    最优时测试集平均loss=1.5

## 3.VGG33实验结果

参数量：36.36M

![image-20260928185542789](./PyTorch Imgs/image-20260928185542789.png)

![image-20260928185605100](./PyTorch Imgs/image-20260928185605100.png)

### 4.ResNet18实验结果



![image-20260928205004584](./PyTorch Imgs/image-20260928205004584.png)

![image-20260928205056499](./PyTorch Imgs/image-20260928205056499.png)

​                                                                               ![image-20260928205120026](./PyTorch Imgs/image-20260928205120026.png)



### 5.ResNet34

​                                                                                        ![image-20260929211024492](./PyTorch Imgs/image-20260929211024492.png)

![image-20260929211008674](./PyTorch Imgs/image-20260929211008674.png)

![image-20260929211621342](./PyTorch Imgs/image-20260929211621342.png)

### 6.实验结果

| 模型     | 深度 | 参数量 | 运行时间   | 最优正确率 | 最优测试集平均loss |
| -------- | ---- | ------ | ---------- | ---------- | ------------------ |
| VGG16    | 16   | 15.14M | 40.46mins  | 0.66       | 1.5                |
| VGG33    | 33   | 36.36M | 137.43mins | 0.21       | 2.9                |
| ResNet18 | 18   | 11.22M | 40.08mins  | 0.74       | 1.0                |
| ResNet34 | 34   | 21.33M | 83.78mins  | 0.74       | 1.0                |

1.随着深度的加深，VGG的学习能力下降，正确率下降，最优测试集loss上升，出现了论文中提到的网络退化的问题。ResNet不会出现这种情况。

2.疑点：ResNet的性能也没有随着深度增加而提高，这个问题还有待探究。