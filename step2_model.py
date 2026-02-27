import torch
import torch.nn as nn

# This line is "future-proof" - it works on CPUs and GPUs alike
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Define the Neural Network Architecture
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        
        # 1 input channel (Grayscale), 10 output channels, 5x5 kernel
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        
        # Flattened size is 320 (calculated from 20 channels * 4x4 image remains)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10) 

    def forward(self, x):
        x = self.maxpool(self.relu(self.conv1(x)))
        x = self.maxpool(self.relu(self.conv2(x)))
        
        # Flatten for the linear layers
        x = x.view(-1, 320) 
        
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 2. Instantiate and move to device
model = SimpleCNN().to(device)

print(f"Success! Model is running on: {device.type.upper()}")

print(model)