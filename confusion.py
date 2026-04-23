import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from model import MySimpleCNN
from torchvision import datasets, transforms

print("⏳ Jarri l-khidma... sber chwiya")

# 1. Setup l-modèle
model = MySimpleCNN()
model.load_state_dict(torch.load("mnist_model.pth"))
model.eval()

# 2. Data (Batch sghir bach may-t-bloquach l-PC)
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
test_set = datasets.MNIST(root='./data', train=False, transform=transform)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False)

all_preds = []
all_labels = []

print("🧠 L-AI kiy-sa7e7 l-imti7an...")
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.numpy())
        all_labels.extend(labels.numpy())

# 3. Calculer Matrix
print("📊 Kandiro l-7isabat l-akhira...")
cm = confusion_matrix(all_labels, all_preds)

# 4. Affichage (Darouri had l-marahil)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
plt.xlabel('Prediction d l-AI')
plt.ylabel('L-jawab l-7aqiqi')
plt.title('Confusion Matrix: Fin kiy-ghlet l-AI?')

print("✅ Kolchi nady! T-swira khassha t-ban dabba.")
plt.show(block=True)