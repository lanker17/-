# 导入所有需要的库
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
# --- 1. 数据预处理 ---
# 定义数据预处理的步骤。
# a. 将图片数据转换为PyTorch的Tensor格式。
# b. 对图片的RGB三个通道进行归一化，使其数值范围在[-1, 1]之间。
# 这是为了让模型更容易收敛。
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
)
# --- 2. 下载并加载数据集 ---
# batch_size 定义了我们每次给模型喂多少张图片
batch_size = 4
# 下载训练集
# train=True 表示这是训练集
# download=True 表示如果本地没有，就自动下载
# transform=transform 应用我们上面定义好的预处理步骤
trainset = torchvision.datasets.CIFAR10(
    root='./work/data',
    train=True,
    download=True,
    transform=transform
)


trainloader = torch.utils.data.DataLoader(
    trainset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)
# 下载测试集
testset = torchvision.datasets.CIFAR10(
    root='./work/data',
    train=False,
    download=True,
    transform=transform
)

testloader = torch.utils.data.DataLoader(
    testset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)
# 定义10个类别的名称
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship',
'truck')
# --- 3. 可视化部分数据 ---
# 定义一个函数来保存图片
def save_img(img, filename="batch.png"):
    img = img / 2 + 0.5 # 反归一化
    img_np = img.numpy()
    plt.imshow(np.transpose(img_np, (1, 2, 0)))
    plt.axis("off")
    plt.savefig(filename, bbox_inches="tight", pad_inches=0)
    plt.close()
# 从训练数据中随机取一个批次(batch)
dataiter = iter(trainloader)
images, labels = next(dataiter)
print("--- 保存一个批次的图片 ---")
save_img(torchvision.utils.make_grid(images), "./work/images/batch.png")
# 打印这批图片的真实标签
print('真实标签: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(batch_size)))

# --- 4. 定义卷积神经网络 ---
# 定义一个继承自 nn.Module 的网络类
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        # 定义网络的层次结构
        # 第一层卷积：输入通道3（RGB），输出通道6，卷积核大小5x5，步长为1
        # out = (in + 2p - k) / s + 1
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=6,
            kernel_size=5,
            stride=1,
            padding=0,
        )
        # 池化层：2x2的最大池化
        self.pool = nn.MaxPool2d(2, 2)
        # 第二层卷积：输入通道6，输出通道16，卷积核大小5x5
        self.conv2 = nn.Conv2d(6, 16, 5)
        # 三个全连接层
        self.fc1 = nn.Linear(16 * 5 * 5, 120) # 16*5*5 是根据卷积和池化后的特征图大小计算得出的
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 42)
        self.fc4 = nn.Linear(42, 10) # 最终输出10个类别
    # 定义数据在网络中的正向传播路径
    def forward(self, x):
        # x -> conv1 -> relu -> pool
        x = self.pool(torch.relu(self.conv1(x)))
        # x -> conv2 -> relu -> pool
        x = self.pool(torch.relu(self.conv2(x)))
        # 将多维特征图展平成一维向量
        x = torch.flatten(x, 1)
        # x -> fc1 -> relu
        x = torch.relu(self.fc1(x))
        # x -> fc2 -> relu
        x = torch.relu(self.fc2(x))
        # x -> fc3 (最后一层不做激活)
        x = self.fc3(x)
        return x
# 实例化我们定义的网络
net = Net()
# --- 5. 将模型移动到GPU (如果可用) ---
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"--- 我们将使用 {device} 设备来训练模型 ---")
net.to(device)
print("\n--- 打印我们定义的网络结构 ---")
print(net)

# --- 6. 定义损失函数和优化器 ---
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.001) # lr=0.001 是学习率
# --- 7. 训练网络 ---
print("\n--- 开始训练 ---")
# 我们将整个数据集迭代训练2轮 (epoch)
for epoch in range(1):
    running_loss = 0.0
    # 遍历训练数据加载器中的所有批次
    for i, data in enumerate(trainloader, 0):
        # 1. 获取输入数据；data 是一个包含 [inputs, labels] 的列表
        inputs, labels = data
        # 将数据也移动到GPU
        inputs, labels = inputs.to(device), labels.to(device)
        # 2. 将优化器的梯度清零
        # 这是必须的，因为PyTorch默认会累积梯度
        optimizer.zero_grad()
        # 3. 正向传播：将输入喂给网络，得到输出
        outputs = net(inputs)
        # 4. 计算损失
        loss = criterion(outputs, labels)
        # 5. 反向传播：计算梯度
        loss.backward()
        # 6. 更新权重：优化器根据梯度更新网络参数
        optimizer.step()
        # 打印统计信息
        running_loss += loss.item()
        if i % 2000 == 1999:
            # 每2000个mini-batches打印一次
            print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}')
            running_loss = 0.0
print("--- 训练结束 ---")
# --- 8. 在测试集上评估模型 ---
correct = 0
total = 0
# 如果没有进行训练，则不需要累计梯度
# 这可以节省计算资源
with torch.no_grad():
    for data in testloader:
        images, labels = data
        # 将数据移动到GPU
        images, labels = images.to(device), labels.to(device)
        # 通过网络计算输出
        outputs = net(images)
        # 预测结果是概率最高的那个类别
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
print(f'\n--- 模型在10000张测试图片上的准确率: {100 * correct // total} % ---')