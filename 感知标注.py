import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
import numpy as np

# 1.数据加载与预处理
print("---步骤一：正在加载与预处理数据---")
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
# 加载完整的训练集
full_trainset = torchvision.datasets.CIFAR10(root='./work/data', train=True, download=True, transform=transform)
# 我们用10%的数据作为有标签数据
labeled_size = int(0.1 * len(full_trainset))
unlabeled_size = len(full_trainset) - labeled_size
# 将数据集分割
labeled_set, unlabeled_set = torch.utils.data.random_split(full_trainset, [labeled_size, unlabeled_size])
# 为有标签和无标签数据创建加载器
labeled_loader = torch.utils.data.DataLoader(labeled_set, batch_size=64, shuffle=True)
unlabeled_loader = torch.utils.data.DataLoader(unlabeled_set, batch_size=64, shuffle=False)
# 加载测试集
testset = torchvision.datasets.CIFAR10(root='./work/data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)
clssses = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
print(f"有标签数据：{len(labeled_set)}张，无标签数据：{len(unlabeled_set)}张，测试数据：{len(testset)}张")
print("数据准备完毕")


# 2. 定义一个简单的CNN模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# 3. 训练老师模型
print("---\n步骤2：开始训练老师模型teacherModel\n---")
teacher_model = SimpleCNN()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
teacher_model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(teacher_model.parameters(), lr=0.001)

# 训练5个轮次
for epoch in range(10):
    for data in labeled_loader:
        inputs, labels = data[0].to(device), data[1].to(device)
        optimizer.zero_grad()
        outputs = teacher_model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
print("老师模型训练完毕")


# 4 评估老师模型的性能
def evaluate_model(model, loader):
    correct = 0
    total = 0
    with torch.no_grad():
        for data in loader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total


teacher_accuracy = evaluate_model(teacher_model, testloader)
print(f"老师模型在测试集上的准确率: {teacher_accuracy:.2f}%")

# 步骤3：用老师模型为无标签数据生成伪标签
print("---步骤3：开始生成伪标签---")
pseudo_labels = []
confidence_threshold = 0.95  # 设定一个置信度阈值
teacher_model.eval()  # 切换到评估模式
with torch.no_grad():
    for data in unlabeled_loader:
        images, _ = data  # 我们不需要原始的、被隐藏的标签
        images = images.to(device)
        outputs = teacher_model(images)
# 计算预测概率和最高概率的类别
probabilities = torch.softmax(outputs, dim=1)
max_probs, predicted_labels = torch.max(probabilities, 1)
# 筛选出那些置信度高于阈值的样本
high_confidence_mask = max_probs > confidence_threshold
# 将符合条件的图片和伪标签存储起来
confident_images = images[high_confidence_mask]
confident_labels = predicted_labels[high_confidence_mask]
for i in range(confident_images.shape[0]):
    pseudo_labels.append((confident_images[i].cpu(), confident_labels[i].cpu().item()))
print(f"--- 生成伪标签完毕！共生成 {len(pseudo_labels)} 个高置信度的伪标签。 ---\n")


# 将列表形式的伪标签也包装成一个Dataset对象，以便合并
class ListDataset(torch.utils.data.Dataset):
    def __init__(self, data_list):
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# 将伪标签数据也转换成一个数据集
pseudo_dataset = ListDataset(pseudo_labels)

# --- 步骤4：合并数据集，训练“学生模型” ---
print("--- 步骤4：开始训练'学生模型'(Student Model)... ---")
# 合并原始的10%有标签数据和我们新生成的伪标签数据
combined_dataset = torch.utils.data.ConcatDataset([labeled_set, pseudo_dataset])
combined_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=64, shuffle=True)
student_model = SimpleCNN()
student_model.to(device)
optimizer_student = optim.Adam(student_model.parameters(), lr=0.001)
# 同样训练5个轮次
for epoch in range(10):
    for data in combined_loader:
        inputs, labels = data[0].to(device), data[1].to(device)
        optimizer_student.zero_grad()
        outputs = student_model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_student.step()
print("--- '学生模型'训练完毕！ ---\n")

# --- 5. 评估“学生模型”的性能 ---
student_accuracy = evaluate_model(student_model, testloader)
print("--- 最终结果对比 ---")
print(f"'老师模型' (只用10%数据) 的准确率: {teacher_accuracy:.2f}%")
print(f"'学生模型' (10%数据 + 伪标签) 的准确率: {student_accuracy:.2f}%")
if student_accuracy > teacher_accuracy:
    print("\n结论：成功！通过利用无标签数据进行自标注，我们有效提升了模型的性能！")
else:
    print("\n结论：本次效果不佳，可能需要调整置信度阈值或模型。但这展示了基本流程。")
