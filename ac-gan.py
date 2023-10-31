import torch
import torch.nn as nn

class ACGAN:
    class Generator_ImageNet(nn.Module):
        def __init__(self, z_dim=110):
            super().__init__()
            self.z_dim = z_dim
            self.fc = nn.Linear(self.z_dim, 768)
            self.tconv1 = nn.Sequential(
                nn.ConvTranspose2d(768, 384, kernel_size=5, stride=2, bias=False),
                nn.BatchNorm2d(384),
                nn.ReLU(inplace=True)
            )
            self.tconv2 = nn.Sequential(
                nn.ConvTranspose2d(384, 256, kernel_size=5, stride=2, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            )            
            self.tconv3 = nn.Sequential(
                nn.ConvTranspose2d(256, 192, kernel_size=5, stride=2, bias=False),
                nn.BatchNorm2d(192),
                nn.ReLU(inplace=True)
            )            
            self.tconv4 = nn.Sequential(
                nn.ConvTranspose2d(192, 3, kernel_size=5, stride=2, bias=False),
                nn.Tanh(inplace=True)
            )

        def forward(self, z):
            x = self.fc(z)
            x = self.tconv1(x)
            x = self.tconv2(x)
            x = self.tconv3(x)
            x = self.tconv4(x)
            return x
        
    class Discriminator_ImageNet(nn.Module):
        def __init__(self, image_dim=(32, 32, 3), n_classes=11):
            super().__init__()
            self.image_dim = image_dim

            self.conv1 = nn.Sequential(
                nn.Conv2d(self.image_dim[2], 16, kernel_size=3, stride=2, bias=False),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Dropout(0.5)
            )

            self.conv2 = nn.Sequential(
                nn.Conv2d(16, 32, kernel_size=3, stride=1, bias=False),
                nn.BatchNorm2d(32),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Dropout(0.5)
            )

            self.conv3 = nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=3, stride=2, bias=False),
                nn.BatchNorm2d(64),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Dropout(0.5)
            )

            self.conv4 = nn.Sequential(
                nn.Conv2d(64, 128, kernel_size=3, stride=1, bias=False),
                nn.BatchNorm2d(128),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Dropout(0.5)
            )

            self.conv5 = nn.Sequential(
                nn.Conv2d(128, 256, kernel_size=3, stride=2, bias=False),
                nn.BatchNorm2d(256),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Dropout(0.5)
            )

            self.conv6 = nn.Sequential(
                nn.Conv2d(256, 512, kernel_size=3, stride=1, bias=False),
                nn.BatchNorm2d(512),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Dropout(0.5)
            )

            self.fc_dis_class = nn.Linear(13*13*512, n_classes)

            self.fc_dis_real_fake = nn.Linear(13*13*512, 1)
        
        def forward(self, x):
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            x = self.conv6(x)
            x = x.view(-1, 13*13*512)
            class_pred = nn.Softmax(self.fc_dis_class(x))
            real_fake_pred = nn.Sigmoid(self.fc_dis_real_fake(x))
            return class_pred, real_fake_pred

    class Generator_CIFAR_10(nn.Module):
        def __init__(self, z_dim=110):
            super().__init__()
            self.z_dim = z_dim
            self.fc = nn.Linear(self.z_dim, 384)
            self.tconv1 = nn.Sequential(
                nn.ConvTranspose2d(384, 192, kernel_size=5, stride=2, bias=False),
                nn.BatchNorm2d(192),
                nn.ReLU(inplace=True)
            )            
            self.tconv2 = nn.Sequential(
                nn.ConvTranspose2d(192, 96, kernel_size=5, stride=2, bias=False),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True)
            )            
            self.tconv3 = nn.Sequential(
                nn.ConvTranspose2d(96, 3, kernel_size=5, stride=2, bias=False),
                nn.Tanh(inplace=True)
            )

        def forward(self, z):
            x = self.fc(z)
            x = self.tconv1(x)
            x = self.tconv2(x)
            x = self.tconv3(x)
            return x
        
    class Discriminator_CIFAR_10(nn.Module):
        def __init__(self, image_dim=(32, 32, 3), n_classes=11):
            super().__init__()
            self.image_dim = image_dim

            self.conv1 = nn.Sequential(
                nn.Conv2d(self.image_dim[2], 16, kernel_size=3, stride=2, bias=False),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.conv2 = nn.Sequential(
                nn.Conv2d(16, 32, kernel_size=3, stride=1, bias=False),
                nn.BatchNorm2d(32),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.conv3 = nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=3, stride=2, bias=False),
                nn.BatchNorm2d(64),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.conv4 = nn.Sequential(
                nn.Conv2d(64, 128, kernel_size=3, stride=1, bias=False),
                nn.BatchNorm2d(128),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.conv5 = nn.Sequential(
                nn.Conv2d(128, 256, kernel_size=3, stride=2, bias=False),
                nn.BatchNorm2d(256),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.conv6 = nn.Sequential(
                nn.Conv2d(256, 512, kernel_size=3, stride=1, bias=False),
                nn.BatchNorm2d(512),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.fc_dis_class = nn.Linear(4*4*512, n_classes)

            self.fc_dis_real_fake = nn.Linear(4*4*512, 1)
        
        def forward(self, x):
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            x = self.conv6(x)
            x = x.view(-1, 4*4*512)
            class_pred = nn.Softmax(self.fc_dis_class(x))
            real_fake_pred = nn.Sigmoid(self.fc_dis_real_fake(x))
            return class_pred, real_fake_pred

    def __init__(self):
        self.generator = self.Generator()
        self.discriminator = self.Discriminator()
        self.gen_optimizer = torch.optim.Adam(self.generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        self.dis_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    """
    def generator_loss(self, ...):
        # ...

    def discriminator_loss(self, ...):
        # ...
    """