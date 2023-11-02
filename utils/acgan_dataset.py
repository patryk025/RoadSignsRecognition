from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

class ACGANDataset:
    def __init__(self, root, image_size):
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.dataset = datasets.ImageFolder(root=root, transform=transform)

    def loader(self, batch_size, shuffle=True, num_workers=0):
        train_size = int(0.8 * len(self.dataset))
        val_size = int(0.1 * len(self.dataset))
        test_size = len(self.dataset) - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = random_split(self.dataset, [train_size, val_size, test_size])
        
        return DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers), \
               DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers), \
               DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
