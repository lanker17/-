import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import TensorDataset, DataLoader


# --- 步骤1：生成专家数据 --- # 我们的状态(state)是4个值: [car_x, car_y, target_x, target_y]
# 我们的动作(action)是2个值: [move_x, move_y]
def generate_expert_data(num_samples=1000):
    states = []
    actions = []
    for _ in range(num_samples):
        # 随机生成车和目标的位置
        car_pos = np.random.rand(2) * 10 - 5  # 在[-5, 5]范围内
        target_pos = np.random.rand(2) * 10 - 5
        state = np.concatenate([car_pos, target_pos])
        # “专家”的动作就是直接朝向目标移动
        # 为了简化，我们让移动向量的长度为1（单位向量）
        direction = target_pos - car_pos
        norm = np.linalg.norm(direction)
        if norm > 1e-6:  # 避免除以零
            action = direction / norm
        else:
            action = np.zeros(2)
        states.append(state)
        actions.append(action)
    return torch.tensor(np.array(states), dtype=torch.float32), torch.tensor(np.array(actions), dtype=torch.float32)


# 生成数据并创建DataLoader
states, actions = generate_expert_data(5000)
expert_dataset = TensorDataset(states, actions)
expert_loader = DataLoader(expert_dataset, batch_size=32, shuffle=True)
print(f"--- 生成了 {len(states)} 条专家驾驶数据 ---")
print("一条数据示例:")
print(f"状态 (车x,y, 目标x,y): {states[0].numpy()}")
print(f"专家动作 (移动x,y): {actions[0].numpy()}")


# --- 步骤2：定义一个简单的MLP网络来模仿专家 ---
class ImitationNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 128)  # 输入是4维状态
        self.fc4 = nn.Linear(128, 512)  # 增加1层
        self.fc5 = nn.Linear(512, 128)  # 增加2层
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)  # 输出是2维动作

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        # 模型的输出也归一化，使其与专家动作的格式一致
        x = x / torch.norm(x, dim=1, keepdim=True)
        return x


imitation_model = ImitationNet()
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
imitation_model.to(device)

# 使用均方误差(MSE)作为损失函数，因为这是一个回归问题
criterion = nn.MSELoss()
optimizer = optim.Adam(imitation_model.parameters(), lr=0.001)
print("\n--- 开始训练模仿网络... ---")
# 训练20个轮次
for epoch in range(20):
    for state_batch, action_batch in expert_loader:
        state_batch = state_batch.to(device)
        action_batch = action_batch.to(device)
        optimizer.zero_grad()
        predicted_action = imitation_model(state_batch)
        loss = criterion(predicted_action, action_batch)
        loss.backward()
        optimizer.step()
    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch + 1}/20], Loss: {loss.item():.4f}")
print("--- 模仿网络训练完毕！ ---")


# --- 步骤3：可视化测试AI司机的驾驶效果 ---
def test_driver(model, max_steps, delta_t):
    # 设定一个初始场景
    car_pos = np.array([-4.0, -4.0])
    target_pos = np.array([4.0, 4.0])
    path = [car_pos.copy()]
    model.eval()
    model.to('cpu')  # 测试时用CPU即可
    for s in range(max_steps):  # 最多开多少步
        # 计算当前状态
        current_state = np.concatenate([car_pos, target_pos])
        state_tensor = torch.tensor(current_state, dtype=torch.float32).unsqueeze(0)

        # AI司机做出决策
        with torch.no_grad():
            action = model(state_tensor).numpy().flatten()
        # 更新车的位置
        car_pos += action * delta_t  # 乘以一个步长
        path.append(car_pos.copy())
        # 如果到达目的地，就提前结束
        if np.linalg.norm(car_pos - target_pos) < 0.5:
            print(f"开了{s}步成功到达目的地！")
            break
        else:
            print(f"已开了{s}步，当前位置: {car_pos}, 目标位置: {target_pos}")

            # 可视化路径
    path = np.array(path)
    plt.figure(figsize=(6, 6))
    plt.plot(path[:, 0], path[:, 1], 'b-o', label='AI Driver Path')
    plt.plot(path[0, 0], path[0, 1], 'go', markersize=10, label='Start')
    plt.plot(target_pos[0], target_pos[1], 'ro', markersize=10, label='Target')
    plt.xlim(-6, 6)
    plt.ylim(-6, 6)
    plt.grid(True)
    plt.legend()
    plt.title("Imitation Learning Test Drive")
    plt.savefig("./work/images/learning_path.png", dpi=300, bbox_inches='tight')
    plt.close()


test_driver(imitation_model, max_steps=40, delta_t=0.5)