
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

import matplotlib.pyplot as plt
import seaborn as sns

from src.data.dataset import get_dataloaders
from src.models.model import create_model


# ==========================================
# CONFIGURATION
# ==========================================

NUM_CLASSES = 5
BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = (
    "/content/drive/MyDrive/Food-Image-Classification/"
    "artifacts/best_model.pth"
)

CLASSES = [
    "pizza",
    "hamburger",
    "sushi",
    "ice_cream",
    "french_fries",
]


# ==========================================
# EVALUATION
# ==========================================

def evaluate_model():

    print("=" * 50)
    print("FOOD IMAGE CLASSIFICATION - FINAL EVALUATION")
    print("=" * 50)

    print(f"Device: {DEVICE}")

    # 1. Charger les données
    _, _, test_loader = get_dataloaders(
        data_dir="/content/data",
        batch_size=BATCH_SIZE
    )

    # 2. Créer le modèle
    model = create_model(
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    # 3. Charger le meilleur checkpoint
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE)

    model.eval()

    print(f"Best checkpoint epoch: {checkpoint['epoch']}")
    print(f"Best validation accuracy: "
          f"{checkpoint['best_val_accuracy']:.2%}")

    # 4. Faire les prédictions
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    # 5. Calculer les métriques
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    print("\nFINAL TEST ACCURACY")
    print(f"Accuracy: {accuracy:.4f} ({accuracy:.2%})")

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASSES,
            digits=4,
            zero_division=0
        )
    )

    # 6. Matrice de confusion
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES))
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.title("Food Classification - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()

    return {
        "accuracy": accuracy,
        "predictions": all_predictions,
        "labels": all_labels,
        "confusion_matrix": cm
    }


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":

    results = evaluate_model()
