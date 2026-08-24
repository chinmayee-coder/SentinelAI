import torch
from PIL import Image
from torchvision import transforms

from src.model import load_model


CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


# Same preprocessing used for our validation/test images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


MODEL_PATH = "models/SentinelAI_EfficientNetB0_best.pth"

model = load_model(MODEL_PATH)


def predict(image_path):

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image)

    # Add batch dimension: [3,224,224] → [1,3,224,224]
    image_tensor = image_tensor.unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)

    probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_index = torch.max(
        probabilities, dim=1
    )

    predicted_class = CLASS_NAMES[predicted_index.item()]

    return {
        "class": predicted_class,
        "confidence": confidence.item()
    }
