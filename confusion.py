# -*- eval: (setq-local python-shell-interpreter "./venv/bin/python") -*-
# above line runs in our venv when using python-mode

# eval a test set in ./cats
# if you want the val set instead, see line 112

import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms
from torch.utils.data import Subset, DataLoader

try:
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
VAL_FRACTION = 0.30
SPLIT_SEED = 42

ON_VALIDATION = False
IMAGES = "cats"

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

val_tfms = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.14)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZATION_MEAN, NORMALIZATION_STD),
])

if ON_VALIDATION:
    source = datasets.ImageFolder(root="images", transform=val_tfms)
else:
    source = datasets.ImageFolder(root=IMAGES, transfform=val_tfms)
classes = source.classes

if ON_VALIDATION:
    # reproduce the exact validation split the training run used
    train_idx, val_idx = train_test_split(
        list(range(len(source))),
        test_size=VAL_FRACTION,
        stratify=source.targets,
        random_state=SPLIT_SEED,
    )

    val_dataset = Subset(source, val_idx)
else:
    val_dataset = source
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=(device.type == "cuda"),
)

# evaluate every best* checkpoint
checkpoint_paths = sorted(Path("./checkpoints").glob("best*"))

if not checkpoint_paths:
    sys.exit("No best* checkpoints found in ./checkpoints")

results = []    # (model_name, correct, total, per_class_correct, per_class_total, confusion)

for checkpoint_path in checkpoint_paths:
    checkpoint = torch.load(checkpoint_path, map_location=device)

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

    print(f"\nEvaluating {checkpoint_path.name} "
          f"on {len(val_dataset)} images")

    confusion = Counter()
    per_class_total = Counter()
    per_class_correct = Counter()

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            predictions = outputs.argmax(dim=1)

            for label, prediction in zip(labels.tolist(), predictions.tolist()):
                confusion[(classes[label], classes[prediction])] += 1
                per_class_total[classes[label]] += 1
                if label == prediction:
                    per_class_correct[classes[label]] += 1

    correct = sum(per_class_correct.values())
    total = sum(per_class_total.values())
    results.append((correct, total, per_class_correct, per_class_total, confusion))

    print(f"\noverall accuracy: {correct}/{total} = {correct / total:.2%}\n")

    print("per-class recall (worst first):")
    for name in sorted(classes, key=lambda c: per_class_correct[c] / per_class_total[c]):
        rec = per_class_correct[name] / per_class_total[name]
        print(f"  {name:<20} {rec:6.2%}  ({per_class_correct[name]}/{per_class_total[name]})")

    print("\ntop confusions (true -> predicted):")
    mistakes = [(count, t, p) for (t, p), count in confusion.items() if t != p]
    for count, true_name, pred_name in sorted(mistakes, reverse=True)[:10]:
        share = count / per_class_total[true_name]
        print(f"  {true_name:<20} -> {pred_name:<20} {count:3d}  ({share:.1%} of true class)")

    del model
    torch.cuda.empty_cache()
