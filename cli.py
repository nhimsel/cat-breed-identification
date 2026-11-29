# -*- eval: (setq-local python-shell-interpreter "./venv/bin/python") -*-
# above line runs in our venv when using python-mode

# eval image(s) passed with the model

import sys
from pathlib import Path

import timm
import torch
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

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224
DEFAULT_CHECKPOINT = Path("./checkpoint")
TOPK = 3

transform = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.14)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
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
    elif arg == "--model":
        i += 1
        model_override = args[i]
    elif arg == "--topk":
        i += 1
        topk = int(args[i])
    else:
        images.append(arg)
    i += 1

if not images:
    sys.exit(f"usage: {sys.argv[0]} [--checkpoint PATH] [--model NAME] [--topk N] image ...")

if not checkpoint_path.exists():
    sys.exit(f"Checkpoint not found: {checkpoint_path}")

checkpoint = torch.load(checkpoint_path, map_location=device)

model_name = model_override
if model_name is None and "model_name" in checkpoint:
    model_name = checkpoint["model_name"]
if model_name is None:
    stem = checkpoint_path.name
    for prefix in ("best_", "latest_"):
        if stem.startswith(prefix):
            model_name = stem[len(prefix):]
            break
    else:
        parts = stem.split("_", 2)
        if len(parts) == 3 and parts[0] == "epoch" and parts[1].isdigit():
            model_name = parts[2]
if model_name is None:
    sys.exit(
        "Cannot determine the model architecture: this checkpoint was saved "
        "without a model_name and the filename doesn't match the known "
        "naming scheme. Pass one with --model."
    )

print(f"Checkpoint: {checkpoint_path} ({model_name})")

classes = datasets.ImageFolder(root="images").classes
if "classes" in checkpoint and checkpoint["classes"] != classes:
    print(
        "Warning: class list in checkpoint differs from ./images layout; "
        "using ./images"
    )

model = timm.create_model(
    model_name,
    pretrained=False,
    num_classes=len(classes),
).to(device)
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
