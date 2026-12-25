
import os
import json

import torch
import torch.nn as nn
import torch.optim as optim
import mlflow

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

# Google Drive paths
BASE_DIR = "/content/drive/MyDrive/Food-Image-Classification"

DATA_DIR = os.getenv("DATA_DIR", "/content/data")

MODEL_PATH = os.path.join(
    BASE_DIR, "artifacts", "best_model.pth"
)

HISTORY_PATH = os.path.join(
    BASE_DIR, "artifacts", "training_history.json"
)

# MLflow configuration
MLFLOW_DB = os.path.join(BASE_DIR, "mlflow.db")
MLFLOW_ARTIFACTS = os.path.join(BASE_DIR, "mlflow_artifacts")

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
os.makedirs(MLFLOW_ARTIFACTS, exist_ok=True)

mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB}")

EXPERIMENT_NAME = "Food-Image-Classification"
mlflow.set_experiment(EXPERIMENT_NAME)


# ==========================================
# TRAINING ONE EPOCH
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

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


# ==========================================
# VALIDATION ONE EPOCH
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

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


# ==========================================
# COMPLETE TRAINING + MLFLOW
# ==========================================

def train_model():

    print("=" * 50)
    print("FOOD IMAGE CLASSIFICATION - TRAINING")
    print("=" * 50)

    print(f"Device: {DEVICE}")

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE
    )

    model = create_model(
        num_classes=NUM_CLASSES,
        pretrained=True
    )

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_accuracy = 0.0
    best_epoch = 0

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    # Start a new MLflow run
    with mlflow.start_run(run_name="ResNet18_MLflow_Integrated"):

        # 1. Log hyperparameters
        mlflow.log_params({
            "model": "ResNet18",
            "pretrained": True,
            "dataset": "Food101",
            "num_classes": NUM_CLASSES,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "loss_function": "CrossEntropyLoss"
        })

        # 2. Training loop
        for epoch in range(EPOCHS):

            print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
            print("-" * 40)

            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                DEVICE
            )

            val_loss, val_accuracy = validate_one_epoch(
                model,
                val_loader,
                criterion,
                DEVICE
            )

            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)

            print(f"Train Loss      : {train_loss:.4f}")
            print(f"Train Accuracy  : {train_accuracy:.2%}")
            print(f"Validation Loss : {val_loss:.4f}")
            print(f"Validation Acc  : {val_accuracy:.2%}")

            # 3. Log metrics automatically at each epoch
            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }, step=epoch + 1)

            # 4. Save the best model
            if val_accuracy > best_val_accuracy:

                best_val_accuracy = val_accuracy
                best_epoch = epoch + 1

                torch.save(
                    {
                        "epoch": best_epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_accuracy": best_val_accuracy
                    },
                    MODEL_PATH
                )

                print("Best model saved!")

        # 5. Save training history
        with open(HISTORY_PATH, "w") as file:
            json.dump(history, file, indent=4)

        # 6. Log final metrics
        mlflow.log_metrics({
            "best_val_accuracy": best_val_accuracy,
            "best_epoch": best_epoch
        })

        # 7. Log model checkpoint and history as artifacts
        mlflow.log_artifact(MODEL_PATH)
        mlflow.log_artifact(HISTORY_PATH)

        print("\n" + "=" * 50)
        print("TRAINING COMPLETED")
        print(f"Best Validation Accuracy: {best_val_accuracy:.2%}")
        print(f"Best Epoch: {best_epoch}")
        print(f"Model saved at: {MODEL_PATH}")
        print("MLflow run logged successfully!")
        print("Run ID:", mlflow.active_run().info.run_id)
        print("=" * 50)

    return model, history, test_loader


if __name__ == "__main__":
    model, history, test_loader = train_model()
