import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from spikingjelly.clock_driven import neuron, functional, surrogate
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt

# ===================== 0. 解决中文显示+图像可视化配置 =====================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 兼容中英文，无乱码
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (15, 8)  # 可视化图像大小适配

# ===================== 1. 命令行参数解析（核心：训练/推理模式控制） =====================
parser = argparse.ArgumentParser(description='脉冲神经网络SNN-MNIST 训练/推理模式')
parser.add_argument('--epochs', type=int, default=None, help='输入训练轮数则为训练模式，无参数则为推理模式')
args = parser.parse_args()

# ===================== 2. 超参数配置 + 设备配置 =====================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"当前运行设备: {device}")
batch_size = 128       # 显存不足改为64即可，精度不变
lr = 1e-3              # 学习率
T = 16                 # SNN脉冲时间步
tau = 2.0              # LIF神经元时间常数
num_classes = 10       # MNIST 0-9手写数字
model_save_path = "./mnist_snn_model.pth"  # 模型保存路径
result_save_path = "./SNN_train_result.txt" # 训练日志保存路径

# ===================== 3. 图像数据预处理 + 数据集加载 =====================
transform = transforms.Compose([
    transforms.ToTensor(),       
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST官方归一化参数
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

# ===================== 4. 脉冲神经网络(SNN)核心模型 =====================
class ImageSNN(nn.Module):
    def __init__(self, tau=tau, num_classes=num_classes):
        super().__init__()
        self.tau = tau
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False)
        self.lif1 = neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan())
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False)
        self.lif2 = neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan())
        self.pool2 = nn.MaxPool2d(2, 2)

        self.fc = nn.Linear(32 * 7 * 7, num_classes, bias=False)
        self.lif3 = neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan())

    def forward(self, x):
        out_spikes = 0.0
        functional.reset_net(self)
        for t in range(T):
            y = self.conv1(x)
            y = self.lif1(y)
            y = self.pool1(y)
            
            y = self.conv2(y)
            y = self.lif2(y)
            y = self.pool2(y)
            
            y_flat = y.flatten(1)
            y_out = self.fc(y_flat)
            y_out = self.lif3(y_out)
            
            out_spikes += y_out
        return out_spikes / T

# 实例化模型
net = ImageSNN(tau=tau).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=lr)

# ===================== 5. 训练/测试/保存训练结果 核心函数 =====================
train_loss_list = []
train_acc_list = []
test_loss_list = []
test_acc_list = []

def train(epoch):
    net.train()
    train_loss = 0
    correct = 0
    total = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = net(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{batch_idx*len(data)}/{len(train_loader.dataset)}] '
                  f'Loss: {loss.item():.3f} | Acc: {100.*correct/total:.2f}%')
    avg_loss = train_loss / len(train_loader)
    avg_acc = 100.*correct/total
    train_loss_list.append(avg_loss)
    train_acc_list.append(avg_acc)
    return avg_loss, avg_acc

def test():
    net.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = net(data)
            test_loss += criterion(output, target).item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    avg_loss = test_loss / len(test_loader)
    avg_acc = 100.*correct/total
    test_loss_list.append(avg_loss)
    test_acc_list.append(avg_acc)
    print(f'\nTest set: Average loss: {avg_loss:.3f}, Accuracy: {correct}/{total} ({avg_acc:.2f}%)\n')
    return avg_loss, avg_acc

def save_train_results(train_epochs):
    """保存训练日志到txt文件"""
    with open(result_save_path, 'w', encoding='utf-8') as f:
        f.write("脉冲神经网络(SNN) MNIST手写数字分类 训练结果日志\n")
        f.write("="*60 + "\n")
        f.write(f"训练轮数: {train_epochs} | 时间步T: {T} | 学习率: {lr}\n")
        f.write(f"训练设备: {device} | 模型保存路径: {model_save_path}\n")
        f.write("="*60 + "\n")
        f.write("轮数\t训练损失\t训练准确率(%)\t测试损失\t测试准确率(%)\n")
        f.write("-"*60 + "\n")
        for i in range(train_epochs):
            f.write(f"{i+1}\t{train_loss_list[i]:.4f}\t\t{train_acc_list[i]:.2f}\t\t{test_loss_list[i]:.4f}\t\t{test_acc_list[i]:.2f}\n")
        f.write("="*60 + "\n")
        f.write(f"最终测试集最高准确率: {max(test_acc_list):.2f}%\n")
    print(f"\n✅ 训练日志已保存至: {os.path.abspath(result_save_path)}")

# ===================== 6. 核心新增：可视化推理10张图像 + 推理函数 =====================
def inference_and_visualize_10imgs():
    """推理模式核心函数：加载模型 + 随机抽10张图 + 可视化展示 + 结果标注"""
    if not os.path.exists(model_save_path):
        print(f"❌ 错误：未找到训练好的模型文件 {model_save_path}，请先执行训练模式！")
        return
    
    # 加载预训练模型
    net.load_state_dict(torch.load(model_save_path, map_location=device))
    net.eval()
    print(f"✅ 成功加载预训练模型: {model_save_path}")
    print("\n" + "="*80)
    print("📌 推理模式：随机抽取10张测试集图像，可视化展示推理结果")
    print("="*80)
    
    # 随机抽取10个不重复的索引
    random_idxs = np.random.choice(len(test_dataset), size=10, replace=False)
    correct_count = 0

    with torch.no_grad():
        for idx, img_idx in enumerate(random_idxs, 1):
            # 读取图像和真实标签
            test_img, true_label = test_dataset[img_idx]
            img_show = test_img.squeeze().numpy()  # 维度压缩用于可视化 (1,28,28)→(28,28)
            test_img = test_img.unsqueeze(0).to(device) # 增加batch维度
            
            # SNN推理预测
            pred_out = net(test_img)
            pred_label = pred_out.argmax(dim=1).item()
            is_correct = pred_label == true_label
            
            if is_correct:
                correct_count += 1
            
            # 绘制子图 + 标注结果
            plt.subplot(2, 5, idx)
            plt.imshow(img_show, cmap='gray')
            plt.axis('off')  # 关闭坐标轴
            # 标注：颜色区分正确/错误，醒目直观
            if is_correct:
                title_text = f"Img {idx}\nTrue: {true_label} | Pred: {pred_label}\n✅ Correct"
                plt.title(title_text, color='green', fontsize=12)
            else:
                title_text = f"Img {idx}\nTrue: {true_label} | Pred: {pred_label}\n❌ Wrong"
                plt.title(title_text, color='red', fontsize=12)
    
    # 整体标题 + 展示图像
    plt.suptitle(f'Spiking Neural Network (SNN) MNIST Inference | Total Acc: {correct_count/10*100:.0f}%', fontsize=16)
    plt.tight_layout()
    plt.show()

    # 控制台打印统计结果
    print(f"\n📊 推理结果统计：共推理10张图像 → 正确 {correct_count} 张 | 错误 {10-correct_count} 张")
    print(f"🎯 推理准确率: {correct_count/10*100:.0f}%")
    print("="*80)

# ===================== 7. 主程序入口：训练模式/推理模式 分支控制 =====================
if __name__ == '__main__':
    if args.epochs is not None:
        # -------------------------- 训练模式：有--epochs参数 --------------------------
        train_epochs = args.epochs
        print(f"\n===== 🔛 训练模式开启 | 训练轮数: {train_epochs} =====")
        # 检测是否有预训练模型，有则加载进行增量训练
        if os.path.exists(model_save_path):
            net.load_state_dict(torch.load(model_save_path, map_location=device))
            print(f"✅ 检测到预训练模型，已加载并将进行【增量训练/微调】")
        else:
            print(f"ℹ️  未检测到预训练模型，将进行【从头训练】")
        
        # 开始训练
        for epoch in range(1, train_epochs + 1):
            train_loss, train_acc = train(epoch)
            test_loss, test_acc = test()
        
        # 训练完成：保存模型 + 保存训练日志
        torch.save(net.state_dict(), model_save_path)
        print(f"\n✅ 训练好的模型已保存至: {os.path.abspath(model_save_path)}")
        save_train_results(train_epochs)
    
    else:
        # -------------------------- 推理模式：无任何参数 --------------------------
        print("\n===== 🔛 推理模式开启 (无训练参数) =====")
        inference_and_visualize_10imgs()
