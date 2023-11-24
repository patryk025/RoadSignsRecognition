from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset
from tqdm import tqdm
import random
import os

class DatasetDataloader:
    def __init__(self, root, image_size):
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.root = root
        
        removed = 0
        for root, dirs, files in os.walk(root):
            for dir in dirs:
                if len(os.listdir(os.path.join(root, dir))) == 0:
                    os.rmdir(os.path.join(root, dir))
                    removed += 1
                elif len(os.listdir(os.path.join(root, dir))) < 10:
                    for file in os.listdir(os.path.join(root, dir)):
                        os.remove(os.path.join(root, dir, file))
                    os.rmdir(os.path.join(root, dir))
                    removed += 1
        if removed > 0:
            print(f"Removed {removed} empty or almost empty (less than 10 files) subfolders in root.")
        self.dataset = datasets.ImageFolder(root=self.root, transform=transform)
        self.no_of_classes = len(self.dataset.classes)

    def debug(self, subset):
        print(f"Dataset: {len(self.dataset)}")
        print(f"Subset: {len(subset)}")

        # get imgs
        indices = subset.indices
        imgs = [self.dataset.imgs[i] for i in indices]
        classes = [self.dataset[i][1] for i in indices]

        classes_binding = subset.dataset.class_to_idx

        # show first 15 imgs path for each class
        for class_label in classes_binding.keys():
            class_idx = classes_binding[class_label]
            class_indices = [i for i, label in enumerate(classes) if label == class_idx]
            class_imgs = [imgs[i] for i in class_indices[:15]]
            print(f"Class: {class_label}")
            print(class_imgs)
        

    def loader(self, batch_size, shuffle=True, num_workers=0):
        train_split_rate, val_split_rate, test_split_rate = 0.8, 0.1, 0.1

        class_counts = {}
        for _, label in tqdm(self.dataset, desc="Liczenie próbek w klasach"):
            if label not in class_counts:
                class_counts[label] = 0
            class_counts[label] += 1

        print(f"Class counts: {class_counts}")

        # filter classes with too few samples
        min_samples = 10
        class_counts = {label: count for label, count in class_counts.items() if count >= min_samples}
        removed_classes = [label for label, count in class_counts.items() if count < min_samples]

        if len(removed_classes) > 0:
            print(f"Removed classes with too few samples: {removed_classes}")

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

        self.debug(val_dataset)
            
        return DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers), \
               DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers), \
               DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
