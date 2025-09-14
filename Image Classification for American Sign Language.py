import torch.nn as nn
import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.is_available()
# you use this because you want to be in GPU mode instead of CPU mode. 

#you're going to have to load custom data because the data is not available via TorchVision the same way MNIST is. 
#you're going to have x_train, y_train, x_valid, y_valid.

#Pandas is used for loading and manipulating data.. It has a read_csv function that allows you to read a CSV file into a DataFrame.

train_df = pd.read_csv("data/asl_data/sign_mnist_train.csv")
valid_df = pd.read_csv("data/asl_data/sign_mnist_valid.csv")

#you can use the 'head' function to see the first few rows of the DataFrame.
print(train_df.head())  
#you can use the pop method to remove a column from the DataFrame and return it as a Series.
y_train = train_df.pop("label")
y_valid = valid_df.pop("label") 
y_train
#store our training and validation images in x_train and x_valid.
x_train = train_df.values
x_valid = valid_df.values
x_train
#we noe have 27 455 images, each with 784 pixels (28x28) to train
x_train.shape
y_train.shape
x_valid.shape
y_valid.shape

#Visualizing the data
import matplotlib.pyplot as plt
plt.figure(figsize=(40, 40))

num_images = 20
for i in range(num_images):
    row = x_train[i]
    label = y_train[i]

    image = row.reshape(28, 28)  # Reshape the flat array to 28x28
    plt.subplot(1, num_images,i + 1)  # Create a grid
    plt.title(label, fontdict={'fontsize': 20})
    plt.axis('off')  # Hide the axes
    plt.imshow(image, cmap='gray')  # Display the image in grayscale

# you now need to normalize the image data

x_train.min(), x_train.max()
#RECALL from ESC190 you want the numbers to be between 0 and 1 instead of 0 and 255, so you're going to divide everything by 255. 
x_train = train_df.values / 255.0
x_valid = valid_df.values / 255.0

#you can use Pytorch dataset to create a custom dataset class.
class ASLDataset(Dataset):
    def __init__(self, x_df, y_df):
        self.xs = torch.tensor(x_df).float().to(device)
        self.ys = torch.tensor(y_df).to(device)

    def __getitem__(self, index):
        x = self.xs[index]
        y = self.ys[index]
        return x, y
        
    def __len__(self):
        return len(self.xs)
    
BATCH_SIZE = 32
train_dataset = ASLDataset(x_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
train_N = len(train_loader.dataset)
valid_dataset = ASLDataset(x_valid, y_valid)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False) 
valid_N = len(valid_loader.dataset) 

train_loader
batch = next(iter(train_loader))
batch[0].shape, batch[1].shape
#you can now create a simple neural network model using Pytorch.

#now, we're going to build a sequential model using Pytorch's nn module
#STEPS:
       #HA flatten layer, has a dense input layer (containing 512 neurons and use relu activation function), has a second dense layer with 512 neurons and using the relu activation function, has a dense output layer with neurons equal to the number of classes. 


input_size = 28 * 28  # 784 pixels
num_classes = 26  # 25 classes for ASL letters

model = nn.Sequential(
    nn.Flatten(), 
    nn.Linear(input_size, 512),  # First dense layer
    nn.ReLU(),  # Activation function
    nn.Linear(512, 512),  # Second dense layer. This one is hidden
    nn.ReLU(),  # Activation function
    nn.Linear(512, num_classes)  # Output layer
).to(device)  # Move model to device (GPU or CPU)

loss_fn = nn.CrossEntropyLoss()  # Loss function for multi-class classification
optimizer = Adam(model.parameters(), lr=0.001)  # Optimizer with learning rate

#Training the model: before looping through the DataLoader, we will set the model to model.train to make sure its parameters can be updated. To make it easier to follow the training process, we'll track the total loss and accuracy. 

##STEPS: 
    #Get ouput prediction from the model, set the gradient to zero using the oprimizer's zero_grad dunction, calculate teh loss using the loss_function, compute the gradient using backward, update our model parameters with the optimizer's step function, update the loss and accuracy totals

def train():
    loss = 0.0
    accuracy = 0.0
    model.train()  # Set the model to training mode
    for x, y in train_loader: 
        output = model(x)  # Get model predictions
        optimizer.zero_grad()  # Zero the gradients 
        batch_loss = loss_fn(output, y)  # Calculate the loss
        batch_loss.backward()  # Compute gradients
        optimizer.step()  # Update model parameters
        loss += batch_loss.item()
        accuracy += get_batch_accuracy(output, y, train_N)
    print('Train Loss: {:.4f}, Train Accuracy: {:.2f}%'.format(loss, accuracy))


    ##the model is not supposed to learn during the validate function:
def validate():
    loss = 0.0
    accuracy = 0.0
    model.eval()  # Set the model to evaluation mode
    with torch.no_grad():  # Disable gradient calculation   
        for x, y in valid_loader:
            output = model(x)

            loss += loss_fn(output, y).item()  # Calculate the loss
            accuracy += get_batch_accuracy(output, y, valid_N)  # Calculate accuracy    
    print('Validation Loss: {:.4f}, Validation Accuracy: {:.2f}%'.format(loss, accuracy))

        ##PROBLEM: you need to define the get_batch_accuracy function so that train and validate can use it

def get_batch_accuracy(output, y, N):
    predicted = output.argmax(dim=1, keepdim = True)   # Get the index of the max log-probability
    correct = predicted.eq(y.view_as(predicted)).sum().item()  # Count correct predictions
    return correct / N  


epochs = 20
for epoch in range(epochs):
    print(f'Epoch {epoch + 1}/{epochs}')
    train()  # Train the model
    validate()  # Validate the model
    print('-' * 50)  # Print a separator for clarity

#at the end, remember to clea the memory. 
import IPython
app = IPython.Application.instance()
app.kernel.do_shutdown(True)  # This will clear the memory and shutdown the kernel  

