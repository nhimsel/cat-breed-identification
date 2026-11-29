# -*- eval: (setq-local python-shell-interpreter "./venv/bin/python") -*-
# above line runs in our venv when using python-mode

# eval a test set in ./cats
# if you want the val set instead, see line 58

import sys
from collections import Counter
from pathlib import Path

import timm
import torch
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

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

val_tfms = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.14)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

source = datasets.ImageFolder(root="cats", transform=val_tfms)
classes = source.classes

# reproduce the exact validation split the training run used
train_idx, val_idx = train_test_split(
    list(range(len(source))),
    test_size=VAL_FRACTION,
    stratify=source.targets,
    random_state=SPLIT_SEED,
)

# val_dataset = Subset(source, val_idx)
val_dataset = source
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=(device.type == "cuda"),
)

# evaluate every best_* checkpoint
checkpoint_paths = sorted(Path("./checkpoints").glob("best_*"))

if not checkpoint_paths:
    sys.exit("No best_* checkpoints found in ./checkpoints")

results = []    # (model_name, correct, total, per_class_correct, per_class_total, confusion)

for checkpoint_path in checkpoint_paths:
    # infer the architecture from the filename: best_<model>
    stem = checkpoint_path.name
    model_name = None
    for prefix in ("best_", "latest_"):
        if stem.startswith(prefix):
            model_name = stem[len(prefix):]
            break
    if model_name is None:
        print(f"Skipping {checkpoint_path.name}: cannot infer model name from filename")
        continue

    if not checkpoint_path.exists():
        print(f"Skipping {checkpoint_path.name}: dangling symlink")
        continue

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=len(classes),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"\nEvaluating {checkpoint_path.name} ({model_name}) "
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
    results.append((model_name, correct, total, per_class_correct, per_class_total, confusion))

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

# summary across models
print("\n" + "=" * 60)
print("summary")
print("=" * 60)
for model_name, correct, total, *_ in sorted(results, key=lambda r: -r[1] / r[2]):
    print(f"  {model_name:<40} {correct / total:6.2%}  ({correct}/{total})")
