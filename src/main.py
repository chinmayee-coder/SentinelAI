from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io

from src.inference import model, transform, CLASS_NAMES
import torch


app = FastAPI(
    title="SentinelAI",
    description="EuroSAT satellite image classification API",
    version="1.0.0"
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "EfficientNet-B0"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)

    probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_index = torch.max(
        probabilities,
        dim=1
    )

    predicted_class = CLASS_NAMES[
        predicted_index.item()
    ]

    return {
        "filename": file.filename,
        "prediction": predicted_class,
        "confidence": round(
            confidence.item() * 100,
            2
        )
    }
