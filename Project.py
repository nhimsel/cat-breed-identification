# -*- eval: (setq-local python-shell-interpreter "./venv/bin/python") -*-
# above line runs in our venv when using python-mode

import csv
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

# using torchvulkan as I have an AMD system and ROCm is unstable
# we continue without it if it cannot be imported
try:
    import torchvulkan
except ImportError:
    torchvulkan = None

# select device. use gpu if available
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using CUDA on {torch.cuda.get_device_name(0)}")
elif torchvulkan is not None and torchvulkan.is_available():
    device = torch.device("vulkan")
    print(f"Using Vulkan on {torchvulkan.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("Falling Back to CPU")

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16,
                 in_channels=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, seq_len):
        super().__init__()
        self.pos_embed = nn.Parameter(
            torch.randn(1, seq_len + 1, embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        return x + self.pos_embed

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, batch_first=True
        )

    def forward(self, x):
        return self.attn(x, x, x)[0]

class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_dim):
        super().__init__()
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.ReLU(),
            nn.Linear(mlp_dim, embed_dim)
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class VisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, num_classes=10,
                 embed_dim=768, num_heads=8, depth=6, mlp_dim=1024):
        super().__init__()
        self.patch_embedding = PatchEmbedding(
            img_size, patch_size, 3, embed_dim
        )
        self.pos_encoding = PositionalEncoding(
            embed_dim, (img_size // patch_size) ** 2
        )
        self.transformer_blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim, num_heads, mlp_dim
            ) for _ in range(depth)
        ])
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.mlp_head = nn.Linear(embed_dim, num_classes)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embedding(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.pos_encoding(x)
        for block in self.transformer_blocks:
            x = block(x)
        x = self.norm(x[:, 0])
        return self.mlp_head(x)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        # not sure what this is doing tbh
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# load and split dataset
dataset = datasets.ImageFolder(
    root="data/images",
    transform=transform
)

train_size = int(0.7 * len(dataset))
val_size = int(0.20 * len(dataset))
test_size = len(dataset) - train_size - val_size

targets = dataset.targets
indices = list(range(len(dataset)))

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    stratify=targets
)
val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=1/3,
    stratify=[targets[i] for i in temp_idx]
)

train_dataset = Subset(dataset, train_idx)
val_dataset = Subset(dataset, val_idx)
test_dataset = Subset(dataset, test_idx)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0,
)

# print(f"No. Images: {len(dataset)}")
# print(f"No. Classes: {len(dataset.classes)}")
# print(f"Class Names: {dataset.classes}")

model = VisionTransformer(num_classes=15).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=3e-4, weight_decay=0.01)

# allow loading a checkpoint from ./checkpoints/best
checkpoint_dir= Path("./checkpoints")
checkpoint_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = checkpoint_dir / "best"

start_epoch = 0
best_val_loss = float("inf")

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    best_val_loss = checkpoint["val_loss"]
    start_epoch = checkpoint["epoch"] + 1
    print(f"Resuming from epoch {start_epoch + 1}")

# use a csv for logging each epoch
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

# training loop
for epoch in range(start_epoch, 1500):
    model.train()

    train_loss_sum = 0.0
    train_correct = 0
    train_count = 0

    for inputs, labels in train_loader:
        optimizer.zero_grad(set_to_none=True)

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

    print(
        f"Epoch {epoch + 1}: "
        f"train loss={train_loss:.3f}, "
        f"train acc={train_acc:1%}, "
        f"val loss={val_loss:.3f}, "
        f"val acc={val_acc:.1%}"
    )

    new_best = False
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        new_best = True

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
        }

        epoch_path = checkpoint_dir / f"epoch_{epoch + 1:03d}"
        torch.save(checkpoint, epoch_path)

        best_link = checkpoint_dir / "best"
        best_link.unlink(missing_ok=True)
        best_link.symlink_to(epoch_path.name)
        os.replace(best_link, checkpoint_dir / "best")

    with csv_path.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch + 1,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            new_best,
        ])

# evaluate best epoch against test set
checkpoint = torch.load(
    checkpoint_dir / "best",
    map_location=device,
    weights_only=True,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

test_loss_sum = 0.0
test_correct = 0
test_count = 0

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)
        test_loss_sum += loss.item() * batch_size
        test_correct += (outputs.argmax(dim=1) == labels).sum().item()
        test_count += batch_size

print(f"Test Loss: {test_loss_sum / test_count:.3f}")
print(f"Test Accuracy: {test_correct / test_count:.2%}")
