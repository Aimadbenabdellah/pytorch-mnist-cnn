import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import MySimpleCNN

# 1. Prepare Data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

print("⏳ Telechargement d l-Dataset...")
train_set = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)

# 2. Setup
model = MySimpleCNN()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# 3. Training Loop
print("🚀 Bda l-training (2 Epochs)...")
for epoch in range(1, 3):
    running_loss = 0.0
    for i, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward() # Backpropagation
        optimizer.step() # Update Weights
        
        running_loss += loss.item()
        if i % 100 == 99:
            print(f'[Epoch {epoch}, Batch {i + 1}] Loss: {running_loss / 100:.3f}')
            running_loss = 0.0

print("✅ Salina! L-modèle t-sava f 'mnist_model.pth'")
torch.save(model.state_dict(), "mnist_model.pth")