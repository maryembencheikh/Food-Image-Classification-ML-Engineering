
import os
from io import BytesIO

import torch
import torch.nn.functional as F

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from torchvision import transforms

from src.models.model import create_model


# Configuration
CLASSES = [
    "pizza",
    "hamburger",
    "sushi",
    "ice_cream",
    "french_fries",
]

NUM_CLASSES = len(CLASSES)
IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "artifacts/best_model.pth"
)


# Image preprocessing (same as evaluation)
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# Model loading
model = None


def load_model():
    global model

    if model is not None:
        return model

    if not os.path.exists(MODEL_PATH):
        raise HTTPException(
            status_code=503,
            detail=f"Model checkpoint not found: {MODEL_PATH}"
        )

    loaded_model = create_model(
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    loaded_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    loaded_model = loaded_model.to(DEVICE)
    loaded_model.eval()

    model = loaded_model
    return model


# FastAPI application
app = FastAPI(
    title="Food Image Classification API",
    description="Classify food images using a ResNet18 model.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to Food Image Classification API"
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(DEVICE)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    except OSError:
        raise HTTPException(
            status_code=400,
            detail="Unable to read image."
        )

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    current_model = load_model()

    with torch.inference_mode():
        outputs = current_model(image_tensor)

        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_idx = torch.max(
            probabilities, dim=1
        )

    predicted_class = CLASSES[predicted_idx.item()]

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence.item(), 4)
    }
