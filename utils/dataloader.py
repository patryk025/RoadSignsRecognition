from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset
from tqdm import tqdm

class DatasetDataloader:
    def __init__(self, root, image_size):
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.dataset = datasets.ImageFolder(root=root, transform=transform)

    def loader(self, batch_size, shuffle=True, num_workers=0):
        train_split_rate, val_split_rate, test_split_rate = 0.8, 0.1, 0.1

        class_counts = {}
        for _, label in tqdm(self.dataset, desc="Liczenie próbek w klasach"):
            if label not in class_counts:
                class_counts[label] = 0
            class_counts[label] += 1

        print(f"Class counts: {class_counts}")

        class_splits = {}
        for label, count in class_counts.items():
            class_splits[label] = int(count * train_split_rate), int(count * val_split_rate), int(count * test_split_rate)

        print(f"Class splits: {class_splits}")

        train_indices, val_indices, test_indices = [], [], []

        start_idx = 0
        for label, count in tqdm(class_counts.items(), desc="Przetwarzanie klas"):
            indices = list(range(start_idx, start_idx + count))
            train_count, val_count, _ = class_splits[label]

            train_indices += indices[:train_count]
            val_indices += indices[train_count:train_count + val_count]
            test_indices += indices[train_count + val_count:]

            start_idx += count

        train_dataset = Subset(self.dataset, train_indices)
        val_dataset = Subset(self.dataset, val_indices)
        test_dataset = Subset(self.dataset, test_indices)
            
        return DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers), \
               DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers), \
               DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
