# config.py
"""
Stores project-wide constants and configuration.
"""

# --- Dataset Config ---
# Original 91-class COCO IDs for our 10 classes
TRAVEL_CLASS_IDS = [
    1,  # person
    5,  # airplane
    6,  # bus
    7,  # train
    9,  # boat
    15, # bench
    27, # backpack
    31, # handbag
    33, # suitcase
    42  # surfboard
]

# Corresponding class names
CLASS_NAMES = [
    'person', 'airplane', 'bus', 'train', 'boat', 
    'bench', 'backpack', 'handbag', 'suitcase', 'surfboard'
]

# Calculated number of classes (10 target + 1 background)
NUM_CLASSES = len(TRAVEL_CLASS_IDS) + 1

# --- Training Config ---
BATCH_SIZE = 4
NUM_WORKERS = 2  # num_workers for Colab/local DataLoader
NUM_EPOCHS = 6
LEARNING_RATE = 1e-4
TRAIN_SIZE = 2000 # Max images to use for training

# --- Paths ---
COCO_ROOT_DIR = 'coco_data'
COCO_ANN_FILE = f'{COCO_ROOT_DIR}/annotations/instances_val2017.json'
COCO_IMG_DIR = f'{COCO_ROOT_DIR}/val2017'
MODEL_SAVE_PATH = 'travel_pack_detector.pth'