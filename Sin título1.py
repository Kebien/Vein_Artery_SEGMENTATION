import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import transforms
import matplotlib.pyplot as plt

# Definir las clases RecurrentBlock, RRCNNBlock y R2U_Net (igual que las proporcionadas por ti)

class RecurrentBlock(nn.Module):
    def __init__(self, in_channels, out_channels, t=2):
        super(RecurrentBlock, self).__init__()
        self.t = t
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        x = self.conv1x1(x)
        for i in range(self.t):
            x = self.conv(x) + x
        return x

class RRCNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, t=2):
        super(RRCNNBlock, self).__init__()
        self.RCNN = nn.Sequential(
            RecurrentBlock(in_channels, out_channels, t=t),
            RecurrentBlock(out_channels, out_channels, t=t)
        )
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)  
    
    def forward(self, x):
        x_res = self.conv1x1(x)  
        return self.RCNN(x) + x_res

class R2U_Net(nn.Module):
    def __init__(self, img_ch=3, output_ch=1, t=2):
        super(R2U_Net, self).__init__()
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=1)

        self.RRCNN1 = RRCNNBlock(img_ch, 64, t=t)
        self.RRCNN2 = RRCNNBlock(64, 128, t=t)
        self.RRCNN3 = RRCNNBlock(128, 256, t=t)
        self.RRCNN4 = RRCNNBlock(256, 512, t=t)
        self.RRCNN5 = RRCNNBlock(512, 1024, t=t)

        self.Up5 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2, output_padding=1)
        self.Up_RRCNN5 = RRCNNBlock(1024, 512, t=t)
        
        self.Up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2, output_padding=1)
        self.Up_RRCNN4 = RRCNNBlock(512, 256, t=t)
        
        self.Up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, output_padding=1)
        self.Up_RRCNN3 = RRCNNBlock(256, 128, t=t)
        
        self.Up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, output_padding=1)
        self.Up_RRCNN2 = RRCNNBlock(128, 64, t=t)
        
        self.Conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1)
        self.final_activation = nn.Sigmoid()  # Activación final

    def forward(self, x):
        # Encoder
        x1 = self.RRCNN1(x)
        x2 = self.Maxpool(x1)
        x2 = self.RRCNN2(x2)
        x3 = self.Maxpool(x2)
        x3 = self.RRCNN3(x3)
        x4 = self.Maxpool(x3)
        x4 = self.RRCNN4(x4)
        x5 = self.Maxpool(x4)
        x5 = self.RRCNN5(x5)

        # Decoder
        d5 = self.Up5(x5)
        d5 = F.interpolate(d5, size=(x4.shape[2], x4.shape[3]), mode="bilinear", align_corners=True)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_RRCNN5(d5)
        
        d4 = self.Up4(d5)
        d4 = F.interpolate(d4, size=(x3.shape[2], x3.shape[3]), mode="bilinear", align_corners=True)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_RRCNN4(d4)
        
        d3 = self.Up3(d4)
        d3 = F.interpolate(d3, size=(x2.shape[2], x2.shape[3]), mode="bilinear", align_corners=True)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_RRCNN3(d3)
        
        d2 = self.Up2(d3)
        d2 = F.interpolate(d2, size=(x1.shape[2], x1.shape[3]), mode="bilinear", align_corners=True)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_RRCNN2(d2)

        # Final convolution
        out = self.Conv_1x1(d2)
        
        return self.final_activation(out)  # Aplicar la activación sigmoide al final

# Rutas de las imágenes
IMG_PATH = r"D:\ESCRITORIO\SERVICIO\RUNET\env\Recurrent-U-Net-master\RECURRENTE\TEST.tif"

# Cargar el modelo con pesos aleatorios
model = R2U_Net(img_ch=3, output_ch=1, t=2)

# Verifica el dispositivo (CPU o GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Cargar la imagen
image = cv2.imread(IMG_PATH, cv2.IMREAD_COLOR)  # Leer imagen en BGR
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convertir a RGB

# Normalizar y transformar la imagen
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalización entre -1 y 1
])

image = transform(image).unsqueeze(0).to(device)  # Agregar batch dimension

# Inferencia con pesos aleatorios
with torch.no_grad():
    output = model(image)

# Convertir salida a numpy
output = output.squeeze().cpu().numpy()

# Normalizar la salida a 0-255
output = (output - output.min()) / (output.max() - output.min())  # Escala entre 0 y 1
output = (output * 255).astype(np.uint8)  # Convertir a 0-255

# Visualizar la imagen segmentada
plt.imshow(output, cmap="gray")
plt.axis("off")
plt.show()


