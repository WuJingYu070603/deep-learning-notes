# VGG16学习

##  一、搭建VGG16模型

根据老师发的文档，可以写以下代码，CIFAR-10的图片是3 * 32 *32，每一次最大池化后图片的尺寸会变为一半。因此全连接层Flatten后应该是512 * 1* 1。

~~~python
import torch
from torch import nn
class VGG16(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 4
            nn.Conv2d(256, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 5
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512), 
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
~~~

![image-20260913152240631](C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20260913152240631.png)

可以看到用这个基础网络训练出来的效果特别差，0.10左右的正确率，等于瞎猜，loss也没有降低。

因此我试着加入了BatchNorm。

## 二、加入BatchNorm

我在每个卷积层的之后，Relu之前，加入Batchnorm。

~~~python

from torch import nn
class VGG16(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 4
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 5
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
~~~

运行后观察到，正确率大大提升，由之前的0.1左右上涨到了0.8以上，很震惊:rocket:。

![image-20260913153950106](C:\Users\35641\AppData\Roaming\Typora\typora-user-images\image-20260913153950106.png)

这是我之前的网络

~~~python
from torch import nn
from torch.nn import Flatten
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 32, kernel_size=5, stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=5, stride=1,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            Flatten(),
            nn.Linear(1024, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
    def forward(self, x):
        x = self.model(x)
        return x
~~~

与VGG16对比可以看出来，我的网络只有3个卷积层，VGG16有13个。VGG16更加复杂、更深，所以在训练的过程中问题更多，更加依赖BatchNorm，来让特征分布更稳定。

## 三、加入Normalize

### 3.1只加Normalize测试

​        因为我感觉Normalize和BatchNorm的作用比较相似，所以我不加BatchNorm试一下。

​       Normalize的参数设置，mean 是每个通道的的均值，std是标准差。

<img src="./PyTorch Imgs/image-20260916174521521-1789551922937-5.png" alt="image-20260916174521521" style="zoom:50%;" /><img src="./PyTorch Imgs/image-20260916182300518.png" alt="image-20260916182300518" style="zoom:50%;" />

计算太复杂了，我直接就让ChatGPT给我算了参数 :smile:

~~~python
transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])
train_dataset = torchvision.datasets.CIFAR10(root='./data',train=True,download=True,transform=transform)
test_dataset = torchvision.datasets.CIFAR10(root='./data',train=False,download=True,transform=transform)

~~~

### 3.2测试结果

<img src="./PyTorch Imgs/image-20260916173421704-1789551273086-1-1789551275644-3.png" alt="image-20260916173421704" style="zoom: 67%;" />

可以看到只Normalize的情况下，在不用BatchNorm，只用Normalize的情况下模型依旧无法训练。

### 3.3 为什么Batchnorm在能够极大的改善VGG16的效果，而我之前自己写的网络效果没有这么明显？

+ 相似之处: 都是在做“归一化”，让数据分布更加稳定，防止数据过大过小，以帮助网络训练。

+ 不同之处：1.Normalize是用在处理输入图片的像素，BatchNorm是处理网络运行内部产生的特征图。

  ​                     2.Normalize的参数是固定的，std和mean都是一开始就设置好。BatchNorm的参数：

  ![image-20260916184904511](./PyTorch Imgs/image-20260916184904511.png)

​                                      γ（缩放），β（偏移）会在训练的过程中学习。

## 四、修改学习率

### 4.1学习率

观察test_loss，可以看到前期在下降，但是后期感觉一会儿上升一会儿下降，似乎在震荡:thinking:,所以我考虑变更学习率，

由于是在epoch=10之后，开始有震荡的现象，所以我准备每十次更新一次学习率，一次乘0.5。

<img src="./PyTorch Imgs/image-20260916190824772.png" alt="image-20260916190824772" style="zoom:50%;" />

~~~Python
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=10,#更新的步长
    gamma=0.5 #一次乘0.5
)
~~~

### 4.2代码运行后结果

修改学习率后：<img src="./PyTorch Imgs/image-20260916192943573.png" alt="image-20260916192943573" style="zoom: 33%;" />

<img src="./PyTorch Imgs/image-20260916193007087.png" alt="image-20260916193007087" style="zoom:33%;" />

发现一个奇怪的现象，准确率上升达到了0.87，但是test_loss居然一直在上升？ :scream:

询问GPT后这样回答我：

模型训练本身没有问题，训练 loss 已经降得非常低；但是测试 loss 开始上升，说明主要问题是过拟合，而不是学习率没有调好。

✅ 网络结构没问题
 ✅ BatchNorm有效
 ✅ 学习率0可以训练
 ✅ 优化已经收敛
 ❌ 后期过拟合

因此我决定加入数据强化。

## 五、加入数据强化

### 1.数据增强是啥？

数据增强把数据进行了合理变化，然后创造出新的数据。这种操作可以有效的防止过拟合。

### 2. RandomHorizontalFlip（随机水平翻转）

把图片随机进行左右反转，参数p是翻转的概率。

### 3.RandomCrop（随机裁剪）

先将图片进行填充，再进行随机裁剪。参数padding是在图片四周填充的大小，size是裁剪输出后的大小

~~~python
transform2 = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
    torchvision.transforms.RandomCrop(32, padding=4), #将图片四周先扩大padding=4，最终输出32*32的大小
    torchvision.transforms.RandomHorizontalFlip(p=0.5),#百分之50的翻转概率。
])
~~~

## 六、保存最优的模型

~~~python
 if best_acc > total_acc/len_test:
        best_acc = total_acc/len_test
        torch.save(
            net.state_dict(),
            "best_model.pth"
        )
        print("已保存更优模型")
~~~

在代码中在加上这段代码，保存测试集准确率最优的模型。

![image-20260914202542063](./PyTorch Imgs/image-20260914202542063.png)

训练了30轮之后保留最优模型，经过了这一系列操作，VGG16模型从一开始的无法训练，提升到了0.9的正确率。

如果你的目标是**学习 ResNet18，并且通过 CIFAR-100 上的实验理解 ResNet18 相比 VGG16 的设计优势**，我建议不要一上来只比较“最终准确率”。

你可以把整个实验设计成一个很清晰的对比：

> **相同数据、相同训练条件 → 比较 VGG16 和 ResNet18 的结构、训练过程、最终性能和计算代价 → 理解 ResNet 的残差连接为什么有用。**

------

# 一、首先明确你的实验目标

你现在已经有一个 CIFAR-100 的 VGG16：

```text
CIFAR-100
    ↓
VGG16 + BatchNorm + Dropout
    ↓
训练
    ↓
Test Accuracy ≈ 60%
```

下一步可以做：

```text
                 CIFAR-100
                     │
          ┌──────────┴──────────┐
          ↓                     ↓
       VGG16                  ResNet18
          │                     │
          ↓                     ↓
       训练测试                训练测试
          │                     │
          └──────────┬──────────┘
                     ↓
              对比实验结果
```

你最终要回答几个问题：

1. **ResNet18 的测试准确率是否更高？**
2. **ResNet18 的训练过程是否更容易？**
3. **ResNet18 是否更容易训练更深的网络？**
4. **两者参数量、计算量有什么区别？**
5. **为什么 ResNet 的残差连接能够帮助训练？**

------

# 二、第一步：先保证“公平比较”

这是最重要的。

如果 VGG16：

```python
lr=0.01
momentum=0.9
weight_decay=5e-4
batch_size=64
epochs=100
```

而 ResNet18：

```python
lr=0.1
batch_size=128
epochs=200
```

然后说：

> ResNet18 比 VGG16 准确率高。

这个实验就很难说明问题，因为**训练条件不同**。

所以你第一组实验最好：

| 项目         | VGG16     | ResNet18  |
| ------------ | --------- | --------- |
| 数据集       | CIFAR-100 | CIFAR-100 |
| Batch Size   | 64        | 64        |
| Epoch        | 100       | 100       |
| 数据增强     | 相同      | 相同      |
| Normalize    | 相同      | 相同      |
| Optimizer    | SGD       | SGD       |
| 初始 LR      | 相同      | 相同      |
| Momentum     | 相同      | 相同      |
| Weight Decay | 相同      | 相同      |
| LR Scheduler | 相同      | 相同      |

这样得到的结果才比较有意义。

------

# 三、第二步：不要只比较最终 Accuracy

你之前已经在用 TensorBoard，这个非常适合继续做。

我建议至少比较 **4 个指标**。

## ① Test Accuracy

最直观：

```text
Epoch
│
│                   ResNet18
│                 ／────────
│              ／
│           ／
│ VGG16 ───
│
└──────────────────────
```

比较：

```text
VGG16   → 最终 Test Accuracy
ResNet18 → 最终 Test Accuracy
```

这个是第一项。

------

# 四、② Training Loss

这个其实非常重要。

你可以比较：

```text
VGG16 train loss
ResNet18 train loss
```

例如：

```text
Loss
│\
│ \ VGG16
│  \____
│
│   \ ResNet18
│    \________
│
└──────────────── Epoch
```

这里你要观察的不是简单的：

> 谁 loss 更低。

而是：

> **谁下降得更快、更稳定。**

这会帮助你理解 ResNet 的一个核心思想：

> **残差连接改善深层网络的优化。**

------

# 五、③ Test Loss

同样比较：

```text
VGG16 test loss
ResNet18 test loss
```

然后结合：

```text
Train Loss
Test Loss
Test Accuracy
```

一起看。

例如如果出现：

```text
VGG16：

Train Loss ↓↓↓
Test Loss ↓ → ↑
```

可能说明后期出现过拟合。

而 ResNet：

```text
Train Loss ↓↓↓
Test Loss ↓↓↓
```

你就可以进一步分析两种结构的泛化表现。

------

# 六、④ 参数量

这个非常值得比较。

因为：

> ResNet18 不只是“准确率高不高”的问题。

你可以计算：

```python
total_params = sum(
    p.numel()
    for p in net.parameters()
)

print(total_params)
```

然后分别运行：

```text
VGG16
ResNet18
```

得到：

```text
VGG16      参数量：xxx
ResNet18   参数量：xxx
```

这样你就可以讨论：

> 在不同模型规模下，两种网络的性能和计算代价有什么差异。

------

# 七、最重要的一项：直接做“普通深层网络 vs 残差网络”

如果你只是：

```text
VGG16 vs ResNet18
```

其实只能说明：

> 两个不同网络结构的表现不同。

但还不能很好地说明：

> **为什么 ResNet 的残差连接有用。**

所以我非常推荐你再做一个实验。

------

# 八、做一个“深度实验”

这是你学习 ResNet 最值得做的实验之一。

可以构造：

```text
浅层网络
↓
普通深层 CNN
↓
带 Residual Connection 的深层 CNN
```

例如：

```text
普通网络：

x
 ↓
Conv
 ↓
ReLU
 ↓
Conv
 ↓
ReLU
 ↓
Conv
 ↓
ReLU
 ↓
...
```

ResNet：

```text
              ┌──────────────┐
              │              ↓
x ──────────→ Conv → ReLU → Conv
│                           │
└─────────────── + ─────────┘
                ↓
               ReLU
```

也就是：

$y = F(x) + x$

而不是：

$y = F(x)$

------

# 九、为什么这个实验特别重要？

你可以逐渐增加普通网络的深度。

例如：

```text
网络A：10层普通CNN
网络B：20层普通CNN
网络C：30层普通CNN
```

然后：

```text
网络D：10层ResNet
网络E：20层ResNet
网络F：30层ResNet
```

比较：

```text
              普通CNN       ResNet
10层             ↓             ↓
20层             ↓             ↓
30层             ↓             ↓
```

你可能会观察到：

> 网络变深以后，普通网络的优化变得困难，而残差结构能够让深层网络继续有效训练。

这比单纯比较 VGG16 和 ResNet18 更能帮助你理解：

**“ResNet 为什么被提出？”**

------

# 十、你还可以专门研究一个非常经典的问题：退化问题

这个是学习 ResNet 时非常重要的概念。

很多初学者会认为：

> 网络越深 → 表达能力越强 → 准确率一定越高。

实际上并不是这么简单。

普通网络变深以后可能出现：

```text
网络深度增加
      ↓
优化变困难
      ↓
训练误差反而增加
```

这叫 **degradation problem（网络退化问题）**。

而 ResNet 的核心思想就是通过：

```text
F(x) + x
```

让网络更容易学习。

所以你可以把实验主题定成：

> **VGG16 与 ResNet18 在 CIFAR-100 上的训练性能对比，以及残差连接对深层网络优化的影响**

这个主题其实非常适合你现在的学习阶段。

------

# 十一、你的实验可以分成三个阶段

我比较推荐你按照这个顺序学习。

### 第一阶段：VGG16 Baseline

你现在已经完成了。

记录：

```text
VGG16
├── Train Loss
├── Test Loss
├── Test Accuracy
├── 参数量
└── 训练时间
```

------

### 第二阶段：实现 ResNet18

然后学习：

```text
ResNet18
├── BasicBlock
├── Residual Connection
├── Downsample
├── BatchNorm
├── ReLU
└── Global Average Pooling
```

尤其要搞懂：

```python
out += identity
```

到底是什么意思。

这是学习 ResNet 最核心的一步。

------

### 第三阶段：公平对比

最终得到一个表：

| 指标          | VGG16  | ResNet18 |
| ------------- | ------ | -------- |
| Test Accuracy | XX%    | XX%      |
| Test Loss     | XX     | XX       |
| 参数量        | XX M   | XX M     |
| 训练时间      | XX min | XX min   |
| 最佳 Epoch    | XX     | XX       |

然后再画：

```text
Train Loss
VGG16 vs ResNet18
Test Loss
VGG16 vs ResNet18
Test Accuracy
VGG16 vs ResNet18
```

这样你的实验就非常完整了。

------

# 十二、还有一个特别适合你现在的实验：消融实验

如果你想真正理解 ResNet，而不是只是“跑一下 ResNet18”，我非常推荐。

做两个网络：

### A：普通 CNN

```text
Conv → BN → ReLU
Conv → BN → ReLU
```

### B：Residual CNN

```text
       ┌──────────────┐
       ↓              │
Conv → BN → ReLU → Conv → BN
       ↑              │
       └──── + ───────┘
```

然后保持其他条件完全相同。

这样你就能回答：

> **加入 Shortcut / Residual Connection 后，训练曲线发生了什么变化？**

这才是从“会用 ResNet”走向“理解 ResNet”。

------

## 我建议你现在不要急着开始调 ResNet18 的参数

你现在最合适的路线是：

```text
你已经有 VGG16
       ↓
① 整理 VGG16 baseline
       ↓
② 学习 ResNet18 BasicBlock
       ↓
③ 自己实现 ResNet18
       ↓
④ CIFAR-100 训练
       ↓
⑤ 和 VGG16 做公平对比
       ↓
⑥ 做普通网络 vs 残差网络实验
       ↓
⑦ 理解 degradation problem
```

**其中第③步“自己实现 ResNet18”是最值得花时间的。**不要直接复制一个现成的 `torchvision.models.resnet18()` 就结束了，否则你很容易变成“会调用 ResNet，但没真正理解 ResNet”。

如果你愿意，我下一步可以直接带你**从你现在的 VGG16 出发，一层一层理解并自己写出适用于 CIFAR-100 的 ResNet18**，包括 `BasicBlock`、`shortcut`、`downsample`、`AdaptiveAvgPool2d` 分别为什么要这样写。
