import torch
import torch.nn as nn
import torch.optim as optim
import os
from torch.utils.tensorboard import SummaryWriter

class Classificator:
    class ConvNet(nn.Module):
        def __init__(self, num_classes, image_size=32):
            super(Classificator.ConvNet, self).__init__()
            
            self.layer1 = nn.Sequential(
                nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5, stride=1, padding=2),
                nn.ReLU(),
                nn.Conv2d(in_channels=32, out_channels=32, kernel_size=5, stride=1, padding=2),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout(0.25)
            )
            
            self.layer2 = nn.Sequential(
                nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout(0.25)
            )

            self.image_size = image_size // 4
            
            self.fc1 = nn.Linear(64 * self.image_size**2, 256)
            self.drop = nn.Dropout(0.5)
            self.fc2 = nn.Linear(256, num_classes)
            self.softmax = nn.Softmax(dim=1)

        def forward(self, x):
            out = self.layer1(x)
            out = self.layer2(out)
            out = out.view(out.size(0), -1)  # Flatten the output
            out = self.fc1(out)
            out = self.drop(out)
            out = self.fc2(out)
            out = self.softmax(out)
            return out

    def __init__(self, num_classes=10, image_size=32):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.model = Classificator.ConvNet(num_classes, image_size)
        self.model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.CrossEntropyLoss()

        self.num_classes = num_classes
        self.image_size = image_size
        self.save_dir = "saved_models"

    def train(self, dataloaders = None, epochs = 10, save_interval = 50, early_stop = False, patience=5):
        if dataloaders is None:
            print("No dataloader provided. Aborting...")
            return
        
        self.writer = SummaryWriter()
        
        train_dataloader, val_dataloader, test_dataloader = None, None, None

        if len(dataloaders) == 3:
            train_dataloader, val_dataloader, test_dataloader = dataloaders
        elif len(dataloaders) == 2:
            train_dataloader, test_dataloader = dataloaders
        else:
            train_dataloader = dataloaders

        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        best_val_loss = float('inf')
        epochs_no_improve = 0

        for epoch in range(epochs):
            self.model.train()

            for i, (inputs, labels) in enumerate(train_dataloader):
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                _, predicted = torch.max(outputs, 1)
                correct = (predicted == labels).sum().item()
                running_accuracy = correct / inputs.size(0)

                self.writer.add_scalar('accuracy/train', running_accuracy, epoch * len(train_dataloader) + i)
                self.writer.add_scalar('loss/train', loss.item(), epoch * len(train_dataloader) + i)

                print(f'Epoch {epoch+1}/{epochs}, Step {i+1}/{len(train_dataloader)}, training loss: {loss.item():.4f}, Accuracy: {running_accuracy*100:.2f}%')

                if (epoch * len(train_dataloader) + i) % save_interval == 0:
                    self.writer.flush()

                if val_dataloader is not None:
                    print('Validating...')
                    self.model.eval()
                    val_loss = 0.0
                    correct = 0
                    with torch.no_grad():
                        for inputs, labels in val_dataloader:
                            inputs, labels = inputs.to(self.device), labels.to(self.device)

                            outputs = self.model(inputs)
                            loss = self.criterion(outputs, labels)

                            val_loss += loss.item()

                            _, predicted = torch.max(outputs, 1)
                            correct += (predicted == labels).sum().item()

                    avg_val_loss = val_loss / len(val_dataloader)
                    print(f'Epoch {epoch+1}/{epochs}, Validation Loss: {avg_val_loss:.4f}')

                    self.writer.add_scalar('loss/val', avg_val_loss, epoch)

                if val_dataloader is not None and avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    torch.save(self.model.state_dict(), f'{self.save_dir}/best_model.pth')
                    epochs_no_improve = 0
                elif early_stop:
                    epochs_no_improve += 1
                    if epochs_no_improve == patience:
                        print("Early stopping triggered")
                        break
        if test_dataloader is not None:
            print('Testing...')
            self.model.eval()  # ustawienie modelu w tryb walidacji
            val_loss = 0.0
            with torch.no_grad():  # wyłączenie obliczania gradientów
                for inputs, labels in val_dataloader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)

                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)

                    val_loss += loss.item()

            avg_val_loss = val_loss / len(val_dataloader)
            print(f'Testing Loss: {avg_val_loss:.4f}')
            
        # Zapisanie modelu po treningu
        torch.save(self.model.state_dict(), 'model.pth')