import cv2
import torch
import matplotlib.pyplot as plt
from torchvision import transforms

# 1. Charji tswira (OpenCV kiy-choufha b BGR)
# Ila 3ndek chi tswira f l-dossier, beddel 'test.jpg' b smiytha
img = cv2.imread('test.jpeg') 

if img is None:
    print("⚠️ Ma-l9itch tswira smitha test.jpg. 7et chi tswira f l-dossier!")
else:
    # 2. Redha Noir et Blanc (Bach t-s-hal f l-bdia)
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Redha Tensor (L-lugha li kiyfhem Deep Learning)
    # Hna k-n-st3mlo transforms bach n-redou l-arqam bin 0 w 1
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 128)), # N9sou l-hajm bach t-khdem f-sre3$env:Path += ";$env:USERPROFILE\.astral-uv\bin"
        transforms.ToTensor()
    ])

    tensor_img = transform(gray_img)

    print(f"✅ Chkel d l-Tensor (Shape): {tensor_img.shape}")
    # Output ghadi ikoun [1, 128, 128] -> [Channel, Height, Width]

    # 4. وريني t-tswira kifach l-PC kiy-choufha dabba
    plt.imshow(tensor_img.squeeze(), cmap='gray')
    plt.title("Kifach l-PC kiy-choufha (Tensor)")
    plt.show()
    import torch.nn as nn

# 1. Créé wa7d l-couche d Convolution sghira
# 1 input channel (gray), 1 output channel, kernel size 3x3
conv_layer = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)

# 2. Passi tswira dyalk daxel (khass n-zido dimension d "Batch")
# tensor_img shape is [1, 128, 128] -> [1, 1, 128, 128]
input_batch = tensor_img.unsqueeze(0) 

with torch.no_grad():
    output = conv_layer(input_batch)

# 3. وريني ach ban l-PC
plt.imshow(output.squeeze(), cmap='gray')
plt.title("Natija dyal awwel Filter (Feature Map)")
plt.show()
import torch.nn as nn

# 1. Créé wa7d l-couche d Convolution
# in_channels=1 (hit tswira Noir/Blanc)
# out_channels=1 (ghat-3tina tswira wa7da jdida)
# kernel_size=3 (filtre dyal 3x3 pixels)
conv_layer = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)

# 2. Passi tswira (khass n-zido dimension d "Batch" bach t-red [1, 1, 128, 128])
input_batch = tensor_img.unsqueeze(0) 

with torch.no_grad():
    output = conv_layer(input_batch)

# 3. وريني ach ban l-PC (l-Feature Map)
plt.figure()
plt.imshow(output.squeeze(), cmap='gray')
plt.title("L-Feature Map (Natija dyal l-Convolution)")
plt.show()