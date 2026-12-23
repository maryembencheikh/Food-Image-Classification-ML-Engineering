
import torch
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

CLASSES = [
    "pizza",
    "hamburger",
    "sushi",
    "ice_cream",
    "french_fries",
]

CLASS_TO_IDX = {
    class_name: index
    for index, class_name in enumerate(CLASSES)
}

IMAGE_SIZE = 224
BATCH_SIZE = 32
RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ============================================================
# CUSTOM DATASET
# ============================================================

class Food101Subset(Dataset):
    """
    Dataset personnalisé qui sélectionne les cinq classes
    et remappe leurs labels de 0 à 4.
    """

    def __init__(self, base_dataset, indices, transform=None):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform

        self.original_to_new = {
            base_dataset.classes.index(class_name): new_label
            for class_name, new_label in CLASS_TO_IDX.items()
        }

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original_index = self.indices[index]

        image, original_label = self.base_dataset[original_index]

        new_label = self.original_to_new[original_label]

        return image, new_label


# ============================================================
# TRANSFORMATIONS
# ============================================================

def get_transforms():

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    return train_transform, eval_transform


# ============================================================
# DATASET FILTERING
# ============================================================

def get_selected_indices(dataset):
    """
    Sélectionne les indices appartenant aux cinq classes.
    Utilise _labels car torchvision Food101 ne fournit
    pas l'attribut targets dans notre environnement.
    """

    selected_indices = []

    for index, original_label in enumerate(dataset._labels):

        class_name = dataset.classes[original_label]

        if class_name in CLASS_TO_IDX:
            selected_indices.append(index)

    return selected_indices


def get_selected_labels(dataset, indices):
    """
    Retourne les nouveaux labels (0 à 4)
    pour les indices sélectionnés.
    """

    return [
        CLASS_TO_IDX[dataset.classes[dataset._labels[index]]]
        for index in indices
    ]


# ============================================================
# DATALOADERS
# ============================================================

def get_dataloaders(data_dir="data", batch_size=BATCH_SIZE):

    train_transform, eval_transform = get_transforms()

    # --------------------------------------------------------
    # 1. Charger les datasets Food-101
    # --------------------------------------------------------

    full_train_dataset = datasets.Food101(
        root=data_dir,
        split="train",
        download=False,
        transform=train_transform,
    )

    full_test_dataset = datasets.Food101(
        root=data_dir,
        split="test",
        download=False,
        transform=eval_transform,
    )

    # --------------------------------------------------------
    # 2. Sélectionner les cinq classes
    # --------------------------------------------------------

    selected_train_indices = get_selected_indices(
        full_train_dataset
    )

    selected_test_indices = get_selected_indices(
        full_test_dataset
    )

    # --------------------------------------------------------
    # 3. Séparer train et validation
    # --------------------------------------------------------

    selected_labels = get_selected_labels(
        full_train_dataset,
        selected_train_indices,
    )

    train_indices, val_indices = train_test_split(
        selected_train_indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=selected_labels,
    )

    # --------------------------------------------------------
    # 4. Créer les datasets
    # --------------------------------------------------------

    train_dataset = Food101Subset(
        base_dataset=full_train_dataset,
        indices=train_indices,
    )

    # Dataset de validation sans augmentation
    val_base_dataset = datasets.Food101(
        root=data_dir,
        split="train",
        download=False,
        transform=eval_transform,
    )

    val_dataset = Food101Subset(
        base_dataset=val_base_dataset,
        indices=val_indices,
    )

    test_dataset = Food101Subset(
        base_dataset=full_test_dataset,
        indices=selected_test_indices,
    )

    # --------------------------------------------------------
    # 5. Créer les DataLoaders
    # --------------------------------------------------------

    num_workers = 2

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # --------------------------------------------------------
    # 6. Afficher les statistiques
    # --------------------------------------------------------

    print("\nDataset chargé avec succès !")

    print("\nClasses :")

    for class_name, label in CLASS_TO_IDX.items():
        print(f"{label} -> {class_name}")

    print("\nRépartition :")
    print(f"Train      : {len(train_dataset)} images")
    print(f"Validation : {len(val_dataset)} images")
    print(f"Test       : {len(test_dataset)} images")

    return train_loader, val_loader, test_loader
