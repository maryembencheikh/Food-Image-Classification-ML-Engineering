
import os

import torch
import torch.nn as nn
import torch.optim as optim

from src.data.dataset import get_dataloaders
from src.models.model import create_model


# ==========================================
# CONFIGURATION
# ==========================================

NUM_CLASSES = 5
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "artifacts/best_model.pth"


# ==========================================
# TRAINING
# ==========================================

def train_one_epoch(model, train_loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_size = images.size(0)

        running_loss += loss.item() * batch_size

        predictions = torch.argmax(outputs, dim=1)

        correct_predictions += (predictions == labels).sum().item()

        total_samples += batch_size

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


# ==========================================
# VALIDATION
# ==========================================

def validate_one_epoch(model, val_loader, criterion, device):

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            batch_size = images.size(0)

            running_loss += loss.item() * batch_size

            predictions = torch.argmax(outputs, dim=1)

            correct_predictions += (predictions == labels).sum().item()

            total_samples += batch_size

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================

def train_model():

    print("=" * 50)
    print("FOOD IMAGE CLASSIFICATION - TRAINING")
    print("=" * 50)

    print(f"Device: {DEVICE}")

    # 1. Charger les données
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir="/content/data",
        batch_size=BATCH_SIZE
    )

    # 2. Créer le modèle
    model = create_model(
        num_classes=NUM_CLASSES,
        pretrained=True
    )

    model = model.to(DEVICE)

    # 3. Définir la fonction de perte
    criterion = nn.CrossEntropyLoss()

    # 4. Créer l'optimiseur
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # 5. Initialiser le meilleur score
    best_val_accuracy = 0.0

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    # Créer le dossier de sauvegarde
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    # 6. Boucle principale
    for epoch in range(EPOCHS):

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
        print("-" * 40)

        # Entraînement
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            DEVICE
        )

        # Validation
        val_loss, val_accuracy = validate_one_epoch(
            model,
            val_loader,
            criterion,
            DEVICE
        )

        # Enregistrer les métriques
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        # Afficher les résultats
        print(f"Train Loss      : {train_loss:.4f}")
        print(f"Train Accuracy  : {train_accuracy:.2%}")
        print(f"Validation Loss : {val_loss:.4f}")
        print(f"Validation Acc  : {val_accuracy:.2%}")

        # Sauvegarder le meilleur modèle
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_accuracy": best_val_accuracy
                },
                MODEL_PATH
            )

            print("Best model saved!")

    print("\n" + "=" * 50)
    print("TRAINING COMPLETED")
    print(f"Best Validation Accuracy: {best_val_accuracy:.2%}")
    print(f"Model saved at: {MODEL_PATH}")
    print("=" * 50)

    return model, history, test_loader


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":

    model, history, test_loader = train_model()
