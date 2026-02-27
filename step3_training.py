import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# --- STEP 1: DEFINE DEVICE & DATA ---
# Since you're on an Inspiron 15, this will likely pick "cpu"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transform: Turn images into Tensors and normalize them
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

# Download the dataset (This is the 'train_dataset' you were missing)
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# --- STEP 2: DEFINE THE MODEL ---
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2)

    def forward(self, x):
        x = self.maxpool(self.relu(self.conv1(x)))
        x = self.maxpool(self.relu(self.conv2(x)))
        x = x.view(-1, 320) 
        x = self.relu(self.fc1(x))
        return self.fc2(x)

# Instantiate the model (This is the 'model' you were missing)
model = SimpleCNN().to(device)

# --- STEP 3: THE TRAINING LOOP ---
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print(f"Starting training on {device}...")

for epoch in range(3): # 3 passes through the data
    model.train()
    running_loss = 0.0
    
    for images, labels in train_loader:
        # Move data to the same device as the model
        images, labels = images.to(device), labels.to(device) 
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
    print(f"Epoch {epoch+1}/3 | Average Loss: {running_loss/len(train_loader):.4f}")

print("Training finished!")

# Save the weights
torch.save(model.state_dict(), "mnist_cnn.pth")
print("Model saved as mnist_cnn.pth")