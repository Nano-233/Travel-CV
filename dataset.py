# dataset.py
"""
Defines the custom PyTorch Dataset for loading and filtering the COCO data.
"""
import torch
from torchvision.transforms import v2 as T
from torchvision.datasets import CocoDetection

# We import our settings from config.py
import config

class TravelDataset(torch.utils.data.Dataset):
    """
    A custom Dataset wrapper for the COCO 2017 validation set,
    filtered for the 10 classes defined in config.py.
    """
    def __init__(self, subset, class_map):
        self.subset = subset
        self.class_map = class_map
        
        # Define the image transformations
        self.transforms = T.Compose([
            T.ToImage(),
            T.ConvertImageDtype(torch.float),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        """
        Loads one image and its corresponding annotations,
        formats them for Faster R-CNN.
        """
        img, anns = self.subset[idx]
        boxes = []
        labels = []

        # Loop through all annotations for this image
        for ann in anns:
            if ann['category_id'] in self.class_map:
                # 1. Map original COCO ID to our new local ID (1-10)
                labels.append(self.class_map[ann['category_id']])
                
                # 2. Convert COCO's [x, y, w, h] to [xmin, ymin, xmax, ymax]
                xmin, ymin, w, h = ann['bbox']
                xmax = xmin + w
                ymax = ymin + h
                boxes.append([xmin, ymin, xmax, ymax])
        
        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        # Handle cases with no valid objects
        if not boxes.shape[0]:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            
        # Create the final target dictionary
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([idx])
        
        img = self.transforms(img)
        return img, target

def collate_fn(batch):
    """
    Custom collate function for batching images and targets
    since targets can have variable lengths.
    """
    return tuple(zip(*batch))