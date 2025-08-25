import torch
import torchvision.transforms as transforms
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import sys

sys.path.append(r"AGREGAR DIRECCIÓN")

from R2UNet import R2U_Net

MODEL_PATH = r"AGREGAR DIRECCIÓN"
IMAGE_PATH = r"AGREGAR DIRECCIÓN"
GT_PATH = r"AGREGAR DIRECCIÓN" 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


model = R2U_Net().to(device)  
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()  


def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")  
    transform = transforms.Compose([ 
        transforms.Resize((512, 512)),  
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  
    ])
    return transform(image).unsqueeze(0).to(device)  


input_tensor = preprocess_image(IMAGE_PATH)
gt_image = preprocess_image(GT_PATH) 


with torch.no_grad():
    output = model(input_tensor)
    output = torch.sigmoid(output)  


if output.shape[1] == 1:  
    output = output.squeeze(0).squeeze(0).cpu().numpy()  
else:  
    output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()  

output = (output * 255).astype(np.uint8)
_, output_bin = cv2.threshold(output, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
kernel = np.ones((3, 3), np.uint8)
output_bin = cv2.morphologyEx(output_bin, cv2.MORPH_OPEN, kernel)


gt_image = gt_image.squeeze(0).squeeze(0).cpu().numpy()  
gt_image = (gt_image > 0.5).astype(np.uint8) 


from metrics import get_accuracy, get_sensitivity, get_specificity, get_precision, get_F1, get_JS, get_DC

accuracy = get_accuracy(output_bin, gt_image)
sensitivity = get_sensitivity(output_bin, gt_image)
specificity = get_specificity(output_bin, gt_image)
precision = get_precision(output_bin, gt_image)
f1_score = get_F1(output_bin, gt_image)
jaccard = get_JS(output_bin, gt_image)
dice_coeff = get_DC(output_bin, gt_image)


print(f"Precisión: {accuracy:.4f}")
print(f"Sensibilidad: {sensitivity:.4f}")
print(f"Especificidad: {specificity:.4f}")
print(f"Precisión: {precision:.4f}")
print(f"F1 Score: {f1_score:.4f}")
print(f"Jaccard: {jaccard:.4f}")
print(f"Dice Coefficient: {dice_coeff:.4f}")


original_img = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)
original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)  


plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(original_img)
plt.title("Imagen Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(output_bin, cmap="gray")
plt.title("Segmentación Mejorada (Binarizada y Filtrada)")
plt.axis("off")

plt.show()

print("✅ Segmentación completada con éxito.")



