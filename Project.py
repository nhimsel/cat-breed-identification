# -*- eval: (setq-local python-shell-interpreter "./venv/bin/python") -*-
# above line runs in our venv when using python-mode

import csv
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Subset, DataLoader
from sklearn.model_selection import train_test_split

try:
    # I have an AMD GPU and rocm is broken on my system
    # this allows me to still use GPU acceleration to an extent
    import torchvulkan
except ImportError:
    torchvulkan = None

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using CUDA on {torch.cuda.get_device_name(0)}")
elif torchvulkan is not None and torchvulkan.is_available():
    device = torch.device("vulkan")
    print(f"Using Vulkan on {torchvulkan.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("Falling back to CPU")

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 250
PATIENCE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4

NORMALIZATION_MEAN = (0.5, 0.5, 0.5)
NORMALIZATION_STD = (0.5, 0.5, 0.5)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2)
        )

    def forward(self, x):
        return self.layers(x)

class Net(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

train_tfms = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZATION_MEAN, NORMALIZATION_STD)
])

val_tfms = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.14)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZATION_MEAN, NORMALIZATION_STD)
])

train_source = datasets.ImageFolder(root="images", transform=train_tfms)
val_source = datasets.ImageFolder(root="images", transform=val_tfms)

train_idx, val_idx = train_test_split(
    list(range(len(train_source))),
    test_size=0.30,
    stratify=train_source.targets,
    random_state=42
)

train_dataset = Subset(train_source, train_idx)
val_dataset = Subset(val_source, val_idx)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=(device.type == "cuda")
)

model = Net(num_classes=len(train_source.classes)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=3
)

checkpoint_dir = Path("./checkpoints")
checkpoint_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = checkpoint_dir / "latest"
best_link = checkpoint_dir / "best"

epoch = 0
no_improve_epochs = 0
best_loss = float("inf")

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    best_loss = checkpoint["best_loss"]
    epoch = checkpoint["epoch"]
    try:
        no_improve_epochs = checkpoint["no_improve"]
    except KeyError:
        # forgot to save this in some earlier epochs
        noop = 0
    print(f"Resuming from epoch {epoch}")

csv_path = Path("./epochs.csv")
if not csv_path.exists():
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["epoch",
             "train_loss",
             "train_accuracy",
             "val_loss",
             "val_accuracy",
             "new_best"
            ]
        )

for _ in range(epoch, EPOCHS):
    model.train()

    train_loss_sum = 0.0
    train_correct = 0
    train_count = 0

    for inputs, labels in train_loader:
        optimizer.zero_grad()

        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        train_loss_sum += loss.item() * batch_size
        train_correct += (outputs.argmax(dim=1) == labels).sum().item()
        train_count += batch_size

    model.eval()

    val_loss_sum = 0.0
    val_correct = 0
    val_count = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            val_loss_sum += loss.item() * batch_size
            val_correct += (outputs.argmax(dim=1) == labels).sum().item()
            val_count += batch_size

    train_loss = train_loss_sum / train_count
    train_acc = train_correct / train_count
    val_loss = val_loss_sum / val_count
    val_acc = val_correct / val_count

    scheduler.step(val_loss)

    epoch += 1

    print(
        f"Epoch {epoch}: "
        f"train loss={train_loss:.3f}, "
        f"train acc={train_acc:.1%}, "
        f"val loss={val_loss:.3f}, "
        f"val acc={val_acc:.1%}"
    )

    new_best = False
    if val_loss < best_loss:
        best_loss = val_loss
        new_best = True
        no_improve_epochs = 0
    else:
        no_improve_epochs += 1

    checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_loss": best_loss,
            "no_improve": no_improve_epochs,
            "loss": val_loss,
            "acc": val_acc,
        }

    if new_best:
        epoch_path = checkpoint_dir / f"epoch_{epoch:03d}"
        torch.save(checkpoint, epoch_path)

        best_link.unlink(missing_ok=True)
        best_link.symlink_to(epoch_path.name)

    torch.save(checkpoint, checkpoint_path)

    with csv_path.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            new_best,
        ])

    if no_improve_epochs >= PATIENCE:
        print(
            f"No validation loss improvement for {PATIENCE} epochs."
            "\nStopping."
        )
        break
