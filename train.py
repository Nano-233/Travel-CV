# train.py
"""
Main training script for the TravelPack Detector.
Loads the data, initializes the model, and runs the training loop.
"""
import time
import os
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CocoDetection
from tqdm import tqdm

# Import our custom modules
import config
from dataset import TravelDataset, collate_fn
from model import get_model

def get_data_loader():
    """
    Loads and prepares the COCO dataset and returns a DataLoader.
    """
    print("Loading and filtering dataset...")
    
    # Check if dataset exists
    if not os.path.exists(config.COCO_ANN_FILE) or not os.path.exists(config.COCO_IMG_DIR):
        print(f"Error: Dataset not found.")
        print(f"Please download COCO 2017 val set to '{config.COCO_ROOT_DIR}'")
        return None, None

    # Load the full dataset
    full_dataset = CocoDetection(root=config.COCO_IMG_DIR, annFile=config.COCO_ANN_FILE)

    # Filter image IDs (OR logic)
    print("Finding images with *at least one* of our classes...")
    image_ids_with_travel_classes = set()
    for cat_id in config.TRAVEL_CLASS_IDS:
        img_ids = full_dataset.coco.getImgIds(catIds=[cat_id])
        image_ids_with_travel_classes.update(img_ids)
    
    print(f"Found {len(image_ids_with_travel_classes)} relevant images.")

    # Get the 0-based indices for the PyTorch Subset
    filtered_indices = []
    for i, img_id in enumerate(full_dataset.ids):
        if img_id in image_ids_with_travel_classes:
            filtered_indices.append(i)

    # Limit to TRAIN_SIZE
    train_indices = filtered_indices[:config.TRAIN_SIZE]
    travel_subset = Subset(full_dataset, train_indices)
    print(f"Using {len(travel_subset)} images for training.")

    # Create the class map (COCO ID -> local ID)
    class_map = {original_id: new_id + 1 
                 for new_id, original_id in enumerate(config.TRAVEL_CLASS_IDS)}
    
    # Create the custom dataset and dataloader
    wrapped_dataset = TravelDataset(travel_subset, class_map)
    train_loader = DataLoader(
        wrapped_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS
    )
    
    return train_loader, config.NUM_CLASSES

def train_one_epoch(model, optimizer, data_loader, device, epoch):
    """Runs a single epoch of training."""
    model.train()
    total_loss = 0
    
    # Add progress bar with tqdm
    loop = tqdm(data_loader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS}")
    
    for i, (images, targets) in enumerate(loop):
        # Move data to the configured device
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Forward pass
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # Check for non-finite loss
        if not torch.isfinite(losses):
            print(f"Skipping batch {i} due to non-finite loss.")
            continue

        # Backward pass
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()
        
        batch_loss = losses.item()
        total_loss += batch_loss
        # Update progress bar description
        loop.set_postfix(loss=batch_loss)

    avg_loss = total_loss / len(data_loader)
    return avg_loss

def main():
    """Main function to run the training process."""
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Using device: {device}")

    # 1. Get Data
    train_loader, num_classes = get_data_loader()
    if train_loader is None:
        return

    # 2. Get Model
    model = get_model(num_classes)
    model.to(device)

    # 3. Set up optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.LEARNING_RATE)

    print(f"Starting training for {config.NUM_EPOCHS} epochs...")
    
    # 4. Run Training
    for epoch in range(config.NUM_EPOCHS):
        epoch_start_time = time.time()
        
        avg_loss = train_one_epoch(model, optimizer, train_loader, device, epoch)
        
        epoch_time = time.time() - epoch_start_time
        print(f"--- EPOCH {epoch+1}/{config.NUM_EPOCHS} COMPLETE (Time: {epoch_time:.1f}s) --- Average Loss: {avg_loss:.4f} ---")

    print("--- TRAINING COMPLETE ---")

    # 5. Save the final model
    torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
    print(f"Model saved to: {config.MODEL_SAVE_PATH}")

if __name__ == '__main__':
    main()