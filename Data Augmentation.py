#Data augmentation is for teaching our model to be more robust when looking at new data so that we can programmatically increase the size and variance in our dataset
#The increase in variance improves learning while training. 

import torch.nn as nn
import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as transforms
import torchvision.transforms.functional as F
import matplotlib.pyplot as plt

import utils

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.is_available()

IMG_HEIGHT = 28
IMG_WIDTH = 28
IMG_CHS = 1
N_CLASSES = 24

train_df = pd.read_csv("data/asl_data/sign_mnist_train.csv")
valid_df = pd.read_csv("data/asl_data/sign_mnist_valid.csv")

class MyDataset(Dataset):
    def __init__(self, base_df):
        x_df = base_df.copy()
        y_df = x_df.pop('label')
        x_df = x_df.values / 255  # Normalize values from 0 to 1
        x_df = x_df.reshape(-1, IMG_CHS, IMG_WIDTH, IMG_HEIGHT)
        self.xs = torch.tensor(x_df).float().to(device)
        self.ys = torch.tensor(y_df).to(device)

    def __getitem__(self, idx):
        x = self.xs[idx]
        y = self.ys[idx]
        return x, y

    def __len__(self):
        return len(self.xs)

n = 32
train_data = MyDataset(train_df)
train_loader = DataLoader(train_data, batch_size=n, shuffle=True)
train_N = len(train_loader.dataset)

valid_data = MyDataset(valid_df)
valid_loader = DataLoader(valid_data, batch_size=n)
valid_N = len(valid_loader.dataset)


#we will need to create the model again
class MyConvBlock(nn.Module):
    def __init__(self, in_chs, out_chs, dropout_p):
        kernel_size = 3
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(in_chs, out_chs, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(out_chs),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.MaxPool2d(2, stride = 2)
        )

    def forward(self, x):
        return self.model(x)
    
    flattened_img_size = 75*3*3

    base_model = nn.Sequential(
        MyConvBlock(IMG_CHS, 25, 0),
        MyConvBlock(25, 50, 0.2),
        MyConvBlock(50, 75, 0),
        nn.Flatten(),
        nn.Linear(flattened_img_size, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, N_CLASSES)
    )

    #upon printing the model, it will also print the layers within the custom model. 

    loss_function = nn.CrossEntropyLoss()
    optimizer = Adam(base_model.parameters(), lr=0.001)

    model = torch.compile(base_model.to(device))
    model

    #1. we need a sample image to test the model:
    
    row_0 = train.df.head(1)
    y_0 = row_0.pop('label')
    x_0 = row_0.values / 255
    x_0 = x_0.reshape(IMG_CHS, IMG_WIDTH, IMG_HEIGHT)
    x_0 = torch.tensor(x_0)
    x_0.shape

    image = F.to_pil_image(x_0)
    plt.imshow(image, cmap='gray')

    #The RnadomResizeCrop is going to resize the image based on scale and cros to a specified size. 
    trans = transforms.Compose([
        transforms.RandomResizeCrop((IMG_WIDTH, IMG_HEIGHT), scale=(0.7,1.0), ratio = (1,1)),
    ])

    new_x_0 = trans(x_0)
    new_image = F.to_pil_image(new_x_0)
    plt.imshow(new_image, cmap='gray')
##everytime you run this, you should get a different output.
    new_x_0.shape    

trans = transforms.Compose([
    transforms.RandomHorizontalFlip()])

new_x_0 = trans(x_0)
new_image = F.to_pil_image(new_x_0)
plt.imshow(new_image, cmap='gray')

trans = transforms.Compose([
    transforms.RandomRotation(30, resample=False, expand=False, center=None, fill=None
    )])

new_x_0 = trans(x_0)
new_image = F.to_pil_image(new_x_0)
plt.imshow(new_image, cmap='gray')

#ColorJitter is used to change the brightness, contrast, saturation and hue 
brightness = 0.2
contrast = 0.5
trans = transforms.Compose([
    transforms.ColorJitter(brightness=brightness, contrast=contrast)
])

new_x_0 = trans(x_0)
new_image = F.to_pil_image(new_x_0)
plt.imshow(new_image, cmap='gray')

#COMPOSE: 

random_transforms = transforms.Compose([
    transforms.RandomRotation(5),
    transforms.RandomResizeCrop((IMG_WIDTH, IMG_HEIGHT), scale=(0.9, 1.0), ratio=(1, 1)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.5) ])

new_x_0 = random_transforms(x_0)
new_image = F.to_pil_image(new_x_0)
plt.imshow(new_image, cmap='gray')

def train():
    loss = 0
    accuracy = 0
    model.train()
    for x, y in train_loader:
        output = model(random_transforms(x))
        optimizer.zero_grad()
        loss = loss_function(output, y)
        batch_loss.backward()
        optimizer.step()
        loss += batch_loss.item()
        accuracy += utils.get_batch_accuracy(output, y, train_N)
    print(f"Train Loss: {loss / len(train_loader):.4f}, Train Accuracy: {accuracy / len(train_loader):.4f}")



def validate():
    loss = 0
    accuracy = 0
    model.eval()
    with torch.no_grad():
        for x, y in valid_loader:
            output = model(x)

            loss += loss_function(output, y).item()
            accuracy += utils.get_batch_accuracy(output, y, valid_N)
    print(f"Validation Loss: {loss / len(valid_loader):.4f}, Validation Accuracy: {accuracy / len(valid_loader):.4f}")

    epochs = 20

    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        train()
        validate()

    torch.save(base_model, "model.pth")

    import IPython
    app = IPython.Application.instance()
    app.kernel.do_shutdown(True)  # Shutdown the kernel after training is complete  


