# =========================
# 1. Imports & Setup
# =========================
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
import torchvision.transforms.v2 as transforms
from torchvision import datasets
from torchvision.models import vgg16, VGG16_Weights
import matplotlib.pyplot as plt
from run_assessment import run_assessment  # <-- make sure you have this file
from PIL import Image

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =========================
# 2. Configs
# =========================
IMG_HEIGHT = 128
IMG_WIDTH = 128
N_CLASSES = 6
BATCH_SIZE = 32

# Training configs
EPOCHS_PHASE1 = 5   # train classifier only
EPOCHS_PHASE2 = 5   # fine-tune base model
LR_PHASE1 = 1e-3
LR_PHASE2 = 1e-5


# =========================
# 3. Data Transforms & Loaders
# =========================
train_transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.RandomHorizontalFlip(),      # basic augmentation
    transforms.RandomRotation(10),          # small rotation
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

valid_transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

train_dataset = datasets.ImageFolder(root="data/fruits/train", transform=train_transform)
valid_dataset = datasets.ImageFolder(root="data/fruits/valid", transform=valid_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)

print("Classes:", train_dataset.class_to_idx)
print("Train size:", len(train_dataset), "Validation size:", len(valid_dataset))


# =========================
# 4. Model (VGG16 Transfer Learning)
# =========================
weights = VGG16_Weights.DEFAULT
vgg_model = vgg16(weights=weights)

# Freeze convolutional base for phase 1
for param in vgg_model.features.parameters():
    param.requires_grad = False

# Replace classifier
my_model = nn.Sequential(
    vgg_model.features,
    vgg_model.avgpool,
    nn.Flatten(),
    vgg_model.classifier[0:3],   # keep first few FC layers
    nn.Linear(4096, 512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512, N_CLASSES)
)
my_model.to(device)

# Loss & optimizer (Phase 1)
loss_function = nn.CrossEntropyLoss()
optimizer = Adam(my_model.parameters(), lr=LR_PHASE1)


# =========================
# 5. Training & Validation Helpers
# =========================
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        output = model(x)
        loss = loss_fn(output, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = output.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()

    return running_loss/len(loader), 100.*correct/total


def validate(model, loader, loss_fn, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            loss = loss_fn(output, y)

            running_loss += loss.item()
            _, predicted = output.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()

    return running_loss/len(loader), 100.*correct/total


# =========================
# 6. Phase 1: Train Classifier (frozen base)
# =========================
print("\n===== Phase 1: Train classifier (base frozen) =====")
for epoch in range(EPOCHS_PHASE1):
    train_loss, train_acc = train_one_epoch(my_model, train_loader, optimizer, loss_function, device)
    val_loss, val_acc = validate(my_model, valid_loader, loss_function, device)

    print(f"Epoch [{epoch+1}/{EPOCHS_PHASE1}] "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")


# =========================
# 7. Phase 2: Fine-tune Base Model
# =========================
print("\n===== Phase 2: Fine-tuning base model =====")

# Unfreeze base
for param in vgg_model.features.parameters():
    param.requires_grad = True

# New optimizer with smaller LR
optimizer = Adam(my_model.parameters(), lr=LR_PHASE2)

for epoch in range(EPOCHS_PHASE2):
    train_loss, train_acc = train_one_epoch(my_model, train_loader, optimizer, loss_function, device)
    val_loss, val_acc = validate(my_model, valid_loader, loss_function, device)

    print(f"Epoch [{epoch+1}/{EPOCHS_PHASE2}] "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")


# =========================
# 8. Final Validation + Assessment
# =========================
print("\n===== Final Validation =====")
val_loss, val_acc = validate(my_model, valid_loader, loss_function, device)
print(f"Final Validation -> Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")

# Run external assessment (if available)
run_assessment(my_model)
