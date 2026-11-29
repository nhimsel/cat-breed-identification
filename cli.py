# -*- eval: (setq-local python-shell-interpreter "./venv/bin/python") -*-
# above line runs in our venv when using python-mode

# eval image(s) passed with the model

import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets, transforms

try:
    import torchvulkan
except ImportError:
    torchvulkan = None

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torchvulkan is not None and torchvulkan.is_available():
    device = torch.device("vulkan")
else:
    device = torch.device("cpu")

NORMALIZATION_MEAN = (0.5, 0.5, 0.5)
NORMALIZATION_STD = (0.5, 0.5, 0.5)
IMG_SIZE = 224
DEFAULT_CHECKPOINT = Path("./checkpoint")
TOPK = 3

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

transform = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.14)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZATION_MEAN, NORMALIZATION_STD),
])

checkpoint_path = DEFAULT_CHECKPOINT
model_override = None
topk = TOPK
images = []

args = sys.argv[1:]
i = 0
while i < len(args):
    arg = args[i]
    if arg == "--checkpoint":
        i += 1
        checkpoint_path = Path(args[i])
    elif arg == "--topk":
        i += 1
        topk = int(args[i])
    else:
        images.append(arg)
    i += 1

if not images:
    sys.exit(f"usage: {sys.argv[0]} [--checkpoint PATH] [--topk N] image ...")

if not checkpoint_path.exists():
    sys.exit(f"Checkpoint not found: {checkpoint_path}")

checkpoint = torch.load(checkpoint_path, map_location=device)

print(f"Checkpoint: {checkpoint_path}")

classes = datasets.ImageFolder(root="images").classes
if "classes" in checkpoint and checkpoint["classes"] != classes:
    print(
        "Warning: class list in checkpoint differs from ./images layout; "
        "using ./images"
    )

state_dict = checkpoint["model_state_dict"]
head_key = (
    next(
        k for k in reversed(list(state_dict))
        if k.endswith("weight")
        and state_dict[k].dim() == 2
    ))
num_classes = state_dict[head_key].shape[0]
model = Net(num_classes=num_classes).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

if topk > len(classes):
    print(f"--topk reduced to {len(classes)} (that's all the classes there are)")
    topk = len(classes)

# predict each image
for source in images:
    path = Path(source)
    if not path.is_file():
        print(f"{source}: not a file, skipping")
        continue

    try:
        image = Image.open(path).convert("RGB")
    except Exception as error:
        print(f"{source}: failed to load ({error})")
        continue

    with torch.no_grad():
        tensor = transform(image).unsqueeze(0).to(device)
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        values, indices = torch.topk(probs, topk)

    print(f"\n{source}")
    width = max(len(classes[j]) for j in indices)
    for rank, (value, index) in enumerate(zip(values, indices), start=1):
        prob = value.item()
        bar = "#" * round(prob * 40)
        marker = "  <-- predicted" if rank == 1 else ""
        print(f"  {rank}. {classes[index]:<{width}} {prob:6.2%} {bar}{marker}")
