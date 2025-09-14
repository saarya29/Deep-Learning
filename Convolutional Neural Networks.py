#Objectives = prep data for CNN, creating a more sophisticated CNN model, understanding a greater variety of model layers, train a CNN model and observe its performance. 

import torch.nn as nn
import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.is_available()

#once again preparing the images: 
train_df = pd.read_csv("data/asl_data/sign_mnist_train.csv")
valid_df = pd.read_csv("data/asl_data/sign_mnist_valid.csv")

#the ASL data here is already flattened, so you don't need to do any reshaping.
sample_df = train_df.head().copy()
sample_df.pop("label")
sample_x = sample_df.values
sample_x 
sample_x.shape

img_height = 28
img_width = 28
img_chs = 1

sample_x = sample_x.reshape(-1, img_chs, img_height, img_width)
sample_x.shape

#Create a dataset
class ASLDataset(Dataset):
    def __init__(self, base_df):
        x_df = base_df.copy()
        y_df = x_df.pop("label")
        x_df = x_df.values / 255.0  # Normalize the pixel values to [0, 1]
        x_df = x_df.reshape(-1, img_chs, img_height, img_width)  # Reshape to (N, C, H, W)
        self.xs = torch.tensor(x_df).float().to(device)
        self.ys = torch.tensor(y_df.values).long().to(device)

    def __getitem__(self, index):
        x = self.xs[index]
        y = self.ys[index] 
        return x, y
    
    def __len__(self):
        return len(self.xs)
    
#Create DataLoaders
Batch_size = 32
train_data = ASLDataset(train_df)
train_loader = DataLoader(train_data, batch_size=Batch_size, shuffle = True)  ##don't forget the shuffle = True in the train_loader. 
train_N = len(train_loader.dataset)
valid_data = ASLDataset(valid_df)
valid_loader = DataLoader(valid_data, batch_size=Batch_size)
valid_N = len(valid_loader.dataset)

batch = next(iter(train_loader))
batch[0].shape
batch[1].shape

#now, we create a convolutional neural network model. There are a bunch of layers

n_classes = 24
kernel_size = 3
flattened_size = 75 * 3 * 3

model = nn.Sequential(
    nn.Conv2d(img_chs, 25, kernel_size, stride = 1, padding = 1),
    nn.BatchNorm2d(25),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size = 2, stride = 2),
    nn.Conv2d(25, 50, kernel_size, stride = 1, padding = 1),
    nn.BatchNorm2d(50),
    nn.ReLU(),
    nn.Dropout(0.20),
    nn.MaxPool2d(kernel_size = 2, stride = 2),
    nn.Flatten(),
    nn.Linear(flattened_size, 512),
    nn.Dropout(0.30),
    nn.ReLU(),
    nn.Linear(512, n_classes)
)

model = torch.compile(model.to(device))
model

loss_fn = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters())  # Optimizer for training

def get_batch_accuracy(output, y, N):
    predictions = output.argmax(dim=1, keepdim = True)  # Get the index of the max log-probability
    correct = predictions.eq(y.view_as(predictions)).sum().item()  # Count correct predictions
    return correct / N  # Return accuracy as a fraction of the batch size
    
#Now, we can train the model.

def train():
    loss = 0.0
    accuracy = 0.0
    model.train()  # Set the model to training mode
    with torch.no_grad():
        for x, y in train_loader:
            output = model(x)  # Get model predictions
            optimizer.zero_grad()  # Zero the gradients
            batch_loss = loss_fn(output, y)  # Calculate the loss
            batch_loss.backward()  # Compute gradients
            optimizer.step()  # Update model parameters
            loss += batch_loss.item()
            accuracy += get_batch_accuracy(output, y, train_N)
    print('Train Loss: {:.4f}, Train Accuracy: {:.2f}%'.format(loss, accuracy * 100)) 

def validate():
    loss = 0.0
    accuracy = 0.0
    model.eval()  # Set the model to evaluation mode
    with torch.no_grad():  # Disable gradient calculation   
        for x, y in valid_loader:
            output = model(x)
            loss += loss_fn(output, y).item()  # Calculate the loss
            accuracy += get_batch_accuracy(output, y, valid_N)  # Calculate accuracy    
    print('Validation Loss: {:.4f}, Validation Accuracy: {:.2f}%'.format(loss, accuracy * 100))

epochs = 20
for epoch in range(epochs):
    print(f'Epoch {epoch + 1}/{epochs}')
    train()  # Train the model
    validate()  # Validate the model


#Clear the Memory

import IPython
app = IPython.Application.instance()
app.kernel.do_shutdown(True)  # This will clear the memory and shutdown the kernel
