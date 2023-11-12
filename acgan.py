import torch
import torch.nn as nn
import os
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from PIL import Image
import numpy as np
from torch.autograd import Variable
from torchinfo import summary

class ACGAN:
    def init_weights(self, m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            m.weight.data.normal_(0.0, self.std_dev)
        elif classname.find('BatchNorm') != -1:
            m.weight.data.normal_(1.0, self.std_dev)
            m.bias.data.fill_(0)

    def check_device(self):
        print(f"Generator is on CUDA: {next(self.Generator.parameters()).is_cuda}")
        print(f"Discriminator is on CUDA: {next(self.Discriminator.parameters()).is_cuda}")
        print(f"Generator optimizer is on CUDA: {self.gen_optimizer.param_groups[0]['params'][0].is_cuda}")
        print(f"Discriminator optimizer is on CUDA: {self.dis_optimizer.param_groups[0]['params'][0].is_cuda}")

    class Generator_ImageNet(nn.Module):
        def __init__(self, z_dim=110, n_classes=11):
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
                nn.ConvTranspose2d(192, 64, kernel_size=5, stride=2, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            )
            self.tconv5 = nn.Sequential(
                nn.ConvTranspose2d(64, 3, kernel_size=8, stride=2, bias=False),
                nn.Tanh()
            )

            self.n_classes = n_classes

            self.label_embedding = nn.Embedding(self.n_classes, self.z_dim)

        def forward(self, noise, labels):
            gen_input = torch.mul(self.label_embedding(labels), noise)
            input = gen_input.to(self.fc.weight.dtype)
            x = self.fc(input)
            x = x.view(-1, 768, 1, 1)
            x = self.tconv1(x)
            x = self.tconv2(x)
            x = self.tconv3(x)
            x = self.tconv4(x)
            x = self.tconv5(x)
            return x
        
    class Discriminator_ImageNet(nn.Module):
        def __init__(self, image_dim=(128, 128, 3), n_classes=11):
            super().__init__()
            self.image_dim = image_dim

            self.conv1 = nn.Sequential(
                nn.Conv2d(self.image_dim[2], 16, kernel_size=3, stride=2, padding=1, bias=False),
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
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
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
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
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

            self.sigmoid = nn.Sigmoid()

            self.softmax = nn.Softmax(dim=1)
        
        def forward(self, input):
            x = self.conv1(input)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            x = self.conv6(x)
            x = x.view(-1, 13*13*512)
            class_pred = self.softmax(self.fc_dis_class(x))
            real_fake_pred = self.sigmoid(self.fc_dis_real_fake(x)).view(-1, 1).squeeze(1)
            return class_pred, real_fake_pred

    class Generator_CIFAR_10(nn.Module):
        def __init__(self, z_dim=110, n_classes=11):
            super().__init__()
            self.z_dim = z_dim
            self.fc = nn.Linear(self.z_dim, 384)
            self.tconv1 = nn.Sequential(
                nn.ConvTranspose2d(384, 192, kernel_size=4, stride=1, bias=False),
                nn.BatchNorm2d(192),
                nn.ReLU(inplace=True)
            )            
            self.tconv2 = nn.Sequential(
                nn.ConvTranspose2d(192, 96, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True)
            )     
            self.tconv3 = nn.Sequential(
                nn.ConvTranspose2d(96, 48, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True)
            )        
            self.tconv4 = nn.Sequential(
                nn.ConvTranspose2d(48, 3, kernel_size=4, stride=2, padding=1, bias=False),
                nn.Tanh()
            )

            self.n_classes = n_classes

            self.label_embedding = nn.Embedding(self.n_classes, self.z_dim)

        def forward(self, noise, labels):
            gen_input = torch.mul(self.label_embedding(labels), noise)
            input = gen_input.to(self.fc.weight.dtype)
            x = self.fc(input)
            x = x.view(-1, 384, 1, 1)
            x = self.tconv1(x)
            x = self.tconv2(x)
            x = self.tconv3(x)
            x = self.tconv4(x)
            return x
        
    class Discriminator_CIFAR_10(nn.Module):
        def __init__(self, image_dim=(32, 32, 3), n_classes=11):
            super().__init__()
            self.image_dim = image_dim

            self.conv1 = nn.Sequential(
                nn.Conv2d(self.image_dim[2], 16, kernel_size=3, stride=2, padding=1, bias=False),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.conv2 = nn.Sequential(
                nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.conv3 = nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.conv4 = nn.Sequential(
                nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.conv5 = nn.Sequential(
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.conv6 = nn.Sequential(
                nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(512),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(0.5)
            )

            self.fc_dis_class = nn.Linear(4*4*512, n_classes)

            self.fc_dis_real_fake = nn.Linear(4*4*512, 1)

            self.sigmoid = nn.Sigmoid()

            self.softmax = nn.Softmax(dim=1)
        
        def forward(self, input):
            x = self.conv1(input)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            x = self.conv6(x)
            x = x.view(-1, 4*4*512)
            class_pred = self.softmax(self.fc_dis_class(x))
            real_fake_pred = self.sigmoid(self.fc_dis_real_fake(x))
            return class_pred, real_fake_pred
        
    # architecture definition for Generator and Discriminator from https://github.com/eriklindernoren/PyTorch-GAN/blob/master/implementations/acgan/acgan.py
    # MIT License
    class Generator_Custom(nn.Module):
        def __init__(self, z_dim=110, n_classes=11, image_size=128):
            super().__init__()
            self.z_dim = z_dim
            self.n_classes = n_classes
            self.image_size = image_size
            self.label_emb = nn.Embedding(self.n_classes, self.z_dim)

            self.init_size = self.image_size // 4  # Initial size before upsampling
            self.l1 = nn.Sequential(nn.Linear(self.z_dim, 128 * self.init_size ** 2))

            self.conv_blocks = nn.Sequential(
                nn.BatchNorm2d(128),
                nn.Upsample(scale_factor=2),
                nn.Conv2d(128, 128, 3, stride=1, padding=1),
                nn.BatchNorm2d(128, 0.8),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Upsample(scale_factor=2),
                nn.Conv2d(128, 64, 3, stride=1, padding=1),
                nn.BatchNorm2d(64, 0.8),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(64, 3, 3, stride=1, padding=1),
                nn.Tanh(),
            )

        def forward(self, noise, labels):
            gen_input = torch.mul(self.label_emb(labels), noise)
            out = self.l1(gen_input)
            out = out.view(out.shape[0], 128, self.init_size, self.init_size)
            img = self.conv_blocks(out)
            return img


    class Discriminator_Custom(nn.Module):
        def __init__(self, image_size=128, n_classes=11):
            super().__init__()
            self.n_classes = n_classes
            def discriminator_block(in_filters, out_filters, bn=True):
                block = [nn.Conv2d(in_filters, out_filters, 3, 2, 1), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.25)]
                if bn:
                    block.append(nn.BatchNorm2d(out_filters, 0.8))
                return block

            self.conv_blocks = nn.Sequential(
                *discriminator_block(3, 16, bn=False),
                *discriminator_block(16, 32),
                *discriminator_block(32, 64),
                *discriminator_block(64, 128),
            )

            ds_size = image_size // 2 ** 4

            self.adv_layer = nn.Sequential(nn.Linear(128 * ds_size ** 2, 1), nn.Sigmoid())
            self.aux_layer = nn.Sequential(nn.Linear(128 * ds_size ** 2, self.n_classes), nn.Softmax(dim=1))

        def forward(self, img):
            out = self.conv_blocks(img)
            out = out.view(out.shape[0], -1)
            validity = self.adv_layer(out)
            label = self.aux_layer(out)

            return label, validity

    def __init__(self, size="small", z_dim=110, n_classes=10, image_size=128):
        super().__init__()
        self.size = size
        self.n_classes = n_classes

        # loss functions 
        self.criterion_source = nn.BCELoss()
        self.criterion_class = nn.NLLLoss()

        if size == "big":
            self.Generator = self.Generator_ImageNet(z_dim=z_dim, n_classes=n_classes)
            self.Discriminator = self.Discriminator_ImageNet(n_classes=n_classes)
        elif size == "small":
            self.Generator = self.Generator_CIFAR_10(z_dim=z_dim, n_classes=n_classes)
            self.Discriminator = self.Discriminator_CIFAR_10(n_classes=n_classes)
        elif size == "custom":
            self.Generator = self.Generator_Custom(z_dim=z_dim, n_classes=n_classes, image_size=image_size)
            self.Discriminator = self.Discriminator_Custom(n_classes=n_classes, image_size=image_size)
            self.criterion_class = nn.CrossEntropyLoss()

        self.std_dev = 0.02

        if torch.cuda.is_available():
            print("CUDA is available. Moving to GPU...")
            self.Discriminator.cuda()
            self.Generator.cuda()
            self.criterion_source.cuda()
            self.criterion_class.cuda()
            self.cuda = True
        else:
            print("CUDA is not available. Moving to CPU...")
            self.Discriminator.cpu()
            self.Generator.cpu()
            self.criterion_source.cpu()
            self.criterion_class.cpu()
            self.cuda = False
        
        self.gen_optimizer = torch.optim.Adam(self.Generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        self.dis_optimizer = torch.optim.Adam(self.Discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

        self.check_device()

        self.best_val_loss = float("inf")
        self.total_iterations = 0

        # load labels.csv
        self.train_labels = []
        with open("labels.csv", "r") as f:
            for line in f:
                idx, label = line.strip().split(",")
                self.train_labels.append((int(idx), label))

        self.save_dir = os.getcwd() + "/saved_models"

        self.epoch = 0

        self.fixed_labels = torch.randint(0, self.n_classes, (64,), dtype=torch.long)
        self.fixed_noise = torch.randn(64, self.Generator.z_dim)
        if self.cuda:
            self.fixed_noise = self.fixed_noise.cuda()
            self.fixed_labels = self.fixed_labels.cuda()

        self.Discriminator.apply(self.init_weights)
        self.Generator.apply(self.init_weights)

    def train(self, epochs=1, max_iter=100000, save_interval=1000, dataloaders=None):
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
        
        # shortcut for moving to CUDA
        self.FloatTensor = torch.cuda.FloatTensor if self.cuda else torch.FloatTensor
        self.LongTensor = torch.cuda.LongTensor if self.cuda else torch.LongTensor

        self.valid_number = 1.0
        self.fake_number = 0.0

        if self.epoch == 0:
            print(f"Starting training for {epochs} epochs...")
        else:
            print(f"Resuming training from epoch {self.epoch}...")
        for epoch in range(self.epoch, epochs):
            self.epoch = epoch
            print(f"Epoch {epoch}/{epochs}")
            for i, (data, labels) in enumerate(train_dataloader):
                print(f"Batch {i}/{len(train_dataloader)}")
                if self.total_iterations > max_iter:
                    print("Max iterations reached. Finishing training and saving models...")
                    self.save_models()
                    print("Validating discriminator model...")
                    self.validate_model(val_dataloader)
                    print("Testing discriminator model...")
                    self.validate_model(test_dataloader)
                    return

                if self.total_iterations % save_interval == 0 and self.total_iterations > 0:
                    print(f"Saving models at iteration {self.total_iterations}...")
                    self.save_models()
                    print("Validating discriminator model...")
                    self.validate_model(val_dataloader)

                self.total_iterations += 1

                batch_size = data.size(0)

                valid_tensor = Variable(self.FloatTensor(batch_size, 1).fill_(self.valid_number), requires_grad=False)
                fake_tensor = Variable(self.FloatTensor(batch_size, 1).fill_(self.fake_number), requires_grad=False)
                
                real_images_tensor = Variable(data.type(self.FloatTensor))
                labels_tensor = Variable(labels.type(self.LongTensor))

                # Step 1: Train generator

                self.gen_optimizer.zero_grad()

                # generate noise and labels
                z_vector = Variable(self.FloatTensor(np.random.normal(0, 1, (batch_size, self.Generator.z_dim))))
                gen_labels = Variable(self.LongTensor(np.random.randint(0, self.n_classes, batch_size)))

                gen_images = self.Generator(z_vector, gen_labels)

                # validate generated images
                predicted_class, validity = self.Discriminator(gen_images)

                # calculate loss
                errG = 0.5 * self.criterion_source(validity, valid_tensor) + self.criterion_class(predicted_class, gen_labels)
                
                # backpropagation, it's nice
                errG.backward()
                self.gen_optimizer.step()

                # Step 2: Train discriminator
                self.dis_optimizer.zero_grad()

                # predict image
                real_predicted_class, real_validity = self.Discriminator(real_images_tensor)
                errD_real = (self.criterion_source(real_validity, valid_tensor) + self.criterion_class(real_predicted_class, labels_tensor)) / 2

                # predict fake image
                fake_predicted_class, fake_validity = self.Discriminator(gen_images.detach())
                errD_fake = (self.criterion_source(fake_validity, fake_tensor) + self.criterion_class(fake_predicted_class, gen_labels)) / 2

                errD = (errD_real + errD_fake) / 2

                # backpropagation
                errD.backward()
                self.dis_optimizer.step()

                real_predicted_numpy = real_predicted_class.data.cpu().numpy()
                fake_predicted_numpy = fake_predicted_class.data.cpu().numpy()
                labels_numpy = labels.data.cpu().numpy()
                gen_labels_numpy = gen_labels.data.cpu().numpy()
                
                real_validity_numpy = real_validity.data.cpu().numpy()
                fake_validity_numpy = fake_validity.data.cpu().numpy()
                valid_numpy = valid_tensor.data.cpu().numpy()
                fake_numpy = fake_tensor.data.cpu().numpy()

                all_predictions = np.concatenate([real_predicted_numpy, fake_predicted_numpy], axis=0)
                all_labels = np.concatenate([labels_numpy, gen_labels_numpy], axis=0)

                real_acc = self.calculate_accuracy(labels_numpy, real_predicted_numpy)
                fake_acc = self.calculate_accuracy(gen_labels_numpy, fake_predicted_numpy)
                d_acc = self.calculate_accuracy(all_labels, all_predictions)

                real_val = self.calculate_accuracy(valid_numpy, real_validity_numpy, type="validity")
                fake_val = self.calculate_accuracy(fake_numpy, fake_validity_numpy, type="validity")

                all_val = np.concatenate([real_validity_numpy, fake_validity_numpy], axis=0)
                all_real_val = np.concatenate([valid_numpy, fake_numpy], axis=0)

                d_val = self.calculate_accuracy(all_real_val, all_val, type="validity")

                self.writer.add_scalar('train/loss/G', errG.item(), self.total_iterations)
                self.writer.add_scalar('train/loss/D', errD.item(), self.total_iterations)
                self.writer.add_scalar('train/acc/real_label', real_acc, self.total_iterations)
                self.writer.add_scalar('train/acc/fake_label', fake_acc, self.total_iterations)
                self.writer.add_scalar('train/acc/all_label', d_acc, self.total_iterations)
                self.writer.add_scalar('train/acc/real_validity', real_val, self.total_iterations)
                self.writer.add_scalar('train/acc/fake_validity', fake_val, self.total_iterations)
                self.writer.add_scalar('train/acc/all_validity', d_val, self.total_iterations)

                if self.total_iterations % 50 == 0:
                    self.writer.flush()

                # print progress
                print(f"Epoch: {epoch}/{epochs}, Iteration {self.total_iterations}, Batch {i}/{len(train_dataloader)}, Loss_D: {round(errD.item(), 4)}, Loss_G: {round(errG.item(), 4)}, Acc_real: {round(real_acc, 4)}, Acc_fake: {round(fake_acc, 4)}, Acc_mean: {round(d_acc, 4)}")
        
            print(f"Saving models at epoch {self.epoch}...")
            self.save_models()
            print("Validating discriminator model...")
            self.validate_model(val_dataloader)

        print("Max epochs reached. Finishing training and saving models...")
        self.save_models()
        print("Validating discriminator model...")
        self.validate_model(val_dataloader)
        print("Testing discriminator model...")
        self.validate_model(test_dataloader)
        return
    
    def save_generated_images(self):
        fake_images = self.Generator(self.fixed_noise, self.fixed_labels).detach().cpu().numpy()

        fake_images = np.transpose(fake_images, (0, 2, 3, 1))
        fake_images = (fake_images + 1) / 2.0

        fig, axs = plt.subplots(8, 8, figsize=(10, 10))
        fig.suptitle(f'Generated images, epoch {self.epoch}, iter {self.total_iterations}', fontsize=16)  # Dodawanie tytułu

        cnt = 0
        for i in range(8):
            for j in range(8):
                axs[i, j].imshow(fake_images[cnt])
                axs[i, j].axis('off')
                axs[i, j].text(0.5, -0.15, f'{self.train_labels[self.fixed_labels[cnt]][1]}', size=12, ha="center", transform=axs[i, j].transAxes)
                cnt += 1

        fig.savefig(f"{self.save_dir}/epoch_{self.epoch}_iter_{self.total_iterations}.png")
        plt.close()

    def calculate_accuracy(self, labels, predictions, type="class"):
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()

        if type == "class":
            pred = np.argmax(predictions, axis=1)
            acc = np.mean(pred == labels)
        elif type == "validity":
            pred = np.round(predictions)
            acc = np.mean(pred == labels)
        else:
            acc = 0
        return acc
    
    def validate_model(self, dataloader):
        self.Discriminator.eval()

        acc_lab = 0
        acc_val = 0

        for i, (data, labels) in enumerate(dataloader):
            batch_size = data.size(0)

            valid_tensor = Variable(self.FloatTensor(batch_size, 1).fill_(self.valid_number), requires_grad=False)
            
            real_images_tensor = Variable(data.type(self.FloatTensor))
            labels_tensor = Variable(labels.type(self.LongTensor))

            predicted_class, validity = self.Discriminator(real_images_tensor)

            val_loss_source = self.criterion_source(validity, valid_tensor)
            val_loss_label = self.criterion_class(predicted_class, labels_tensor)
            val_loss = val_loss_source + val_loss_label
            val_loss = val_loss * 0.5

            validity = torch.round(validity)

            acc_lab += self.calculate_accuracy(labels, predicted_class)
            acc_val += self.calculate_accuracy(valid_tensor, validity, "validity")

        acc_val = acc_val / (i + 1)
        acc_lab = acc_lab / (i + 1)

        acc = (acc_lab + acc_val) / 2

        self.writer.add_scalar('val/loss/D', val_loss.item(), self.total_iterations)
        self.writer.add_scalar('val/acc/label', acc_lab, self.total_iterations)
        self.writer.add_scalar('val/acc/validity', acc_val, self.total_iterations)
        self.writer.add_scalar('val/acc/all', acc, self.total_iterations)

        print(f"Validation accuracy: {acc_lab*100:.2f}%/{acc_val*100:.2f}% ({acc*100:.2f}%)")
        
        self.save_generated_images()
        
        self.Discriminator.train()
    
    def save_models(self):
        metadata = {
            'n_classes': self.n_classes,
            'epochs': self.epoch,
            'total_iterations': self.total_iterations,
            'test_noise': self.fixed_noise,
            'test_label': self.fixed_labels
        }

        # save generator and discriminator
        torch.save({
            'model_state_dict': self.Generator.state_dict(),
            'optimizer_state_dict': self.gen_optimizer.state_dict(),
            'metadata': metadata
        }, os.path.join(self.save_dir, f"G_model_epoch_{self.epoch}_iter_{self.total_iterations}.pt"))
        
        metadata.pop('test_noise', None)
        metadata.pop('test_label', None)
        
        torch.save({
            'model_state_dict': self.Discriminator.state_dict(),
            'optimizer_state_dict': self.dis_optimizer.state_dict(),
            'metadata': metadata
        }, os.path.join(self.save_dir, f"D_model_epoch_{self.epoch}_iter_{self.total_iterations}.pt"))

    def load_model(self, d_model_path, g_model_path):
        discriminator = torch.load(d_model_path)
        generator = torch.load(g_model_path)

        self.n_classes = discriminator['metadata']['n_classes']
        self.Discriminator = self.Discriminator_ImageNet(n_classes=self.n_classes)

        self.Discriminator.load_state_dict(discriminator['model_state_dict'])
        self.dis_optimizer.load_state_dict(discriminator['optimizer_state_dict'])

        self.Generator.load_state_dict(generator['model_state_dict'])
        self.gen_optimizer.load_state_dict(generator['optimizer_state_dict'])

        self.epoch = discriminator['metadata']['epochs']
        self.total_iterations = discriminator['metadata']['total_iterations']

        self.fixed_noise = generator['metadata']['test_noise']
        self.fixed_labels = generator['metadata']['test_label']

        self.cuda = torch.cuda.is_available()

        if self.cuda:
            self.Discriminator.cuda()
            self.Generator.cuda()

        for state in self.dis_optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.cuda()

        for state in self.gen_optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.cuda()

    def classify(self, image, image_size=128):
        self.Discriminator.eval()

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        #check image type, convert if needed, str, numpy, PIL
        if isinstance(image, str):
            # Convert string path to PIL image
            image = Image.open(image)
        elif isinstance(image, np.ndarray):
            # Convert numpy array to PIL image
            image = Image.fromarray(image)

        image = transform(image)

        # add batch dimension with batch size 1 and move to GPU if available
        image = image.unsqueeze(0)
        if self.cuda:
            image = image.cuda()

        with torch.no_grad():
            classes, outputs = self.Discriminator(image)
            _, predicted_class = classes.max(1)
            return self.train_labels[predicted_class]

        return None
    
    def generate(self, class_id):
        self.Generator.eval()

        noise = torch.randn(1, self.z_dim)
        if self.cuda:
            noise = noise.cuda()

        # generate label embeddings
        label = torch.zeros(1, self.n_classes)
        label[:, class_id] = 1

        if self.cuda:
            label = label.cuda()

        with torch.no_grad():
            generated_images = self.Generator(noise, label).detach().cpu().numpy()

        fake_images = np.transpose(generated_images, (0, 2, 3, 1))
        fake_images = (fake_images + 1) / 2.0

        # save fake_images[0]
        fig, axs = plt.subplots(1, 1, figsize=(10, 10))

        axs.imshow(fake_images[0])

        axs.axis('off')

        fig.savefig(f"{self.save_dir}/test_{self.epoch}_iter_{self.total_iterations}.png")

        return fake_images