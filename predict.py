import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from model import MySimpleCNN
import matplotlib.pyplot as plt

# 1. Charji l-modèle
model = MySimpleCNN()
model.load_state_dict(torch.load("mnist_model.pth"))
model.eval()

# 2. Hezz tswira men l-Test Set (li ma-chafhach f training)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
test_set = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=1, shuffle=True)

# 3. Predicti 
images, labels = next(iter(test_loader))
with torch.no_grad():
    output = model(images)
    prediction = output.argmax(dim=1, keepdim=True)

# 4. وريني ach gal l-AI
plt.imshow(images.squeeze(), cmap='gray')
plt.title(f"L-jawab s-7i7: {labels.item()} | Prediction: {prediction.item()}")
plt.show()