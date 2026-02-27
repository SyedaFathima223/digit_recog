import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 1. Universal Hardware Check
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using NVIDIA GPU (CUDA) - Fast!")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple Silicon GPU (MPS) - Fast!")
else:
    device = torch.device("cpu")
    print("Using Standard CPU - A bit slower, but works perfectly fine!")

# 2. Define how to transform the image data into numbers (Tensors)
transform = transforms.ToTensor()

# 3. Download the MNIST Dataset (Handwritten digits)
print("Downloading the MNIST dataset...")
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

# 4. Grab the very first image and its correct label from the dataset
image, label = train_dataset[0]

# 5. Show the image on your screen
plt.imshow(image.squeeze(), cmap='gray')
plt.title(f"Actual Number: {label}")
plt.axis('off')
plt.show()