import torch
import torch.nn as nn
import torch.optim as optim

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

    def train(self, dataloaders = None, epochs = 10, save_interval = 50, early_stop = False):
        if dataloaders is None:
            return None
        
        self.model.train()