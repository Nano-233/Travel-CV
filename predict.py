# predict.py
"""
Runs inference on a single image from a URL.

Example:
python predict.py --url "https://...image.jpg"
"""
import torch
import argparse
import cv2
import matplotlib.pyplot as plt

# Import our custom modules
import config
from model import get_model
from utils import draw_predictions_on_image

def main(args):
    """
    Loads the trained model and runs prediction on the input image URL.
    """
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Using device: {device}")

    # 1. Load the trained model
    print("Loading trained model...")
    model = get_model(num_classes=config.NUM_CLASSES)
    try:
        # Load the saved model weights
        model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=device))
    except FileNotFoundError:
        print(f"Error: Model file not found at '{config.MODEL_SAVE_PATH}'")
        print("Please run train.py first to create the model file.")
        return
        
    model.to(device)
    model.eval() # Set model to evaluation mode

    # 2. Run inference
    print(f"Running inference on URL: {args.url}")
    result_image = draw_predictions_on_image(
        img_url=args.url,
        model=model,
        device=device,
        score_threshold=args.threshold
    )

    # 3. Display the result
    if result_image is not None:
        print("Displaying result...")
        # Convert from OpenCV (BGR) to Matplotlib (RGB)
        result_image_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(15, 10))
        plt.imshow(result_image_rgb)
        plt.title("Model Predictions")
        plt.axis('off')
        plt.show()

if __name__ == '__main__':
    # Set up argument parser for command-line arguments
    # This lets you run: python predict.py --url "..."
    parser = argparse.ArgumentParser(description="Run inference on a travel image.")
    parser.add_argument(
        '--url', 
        type=str, 
        required=True, 
        help="A direct URL to a .jpg or .png image."
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.6,
        help="Confidence threshold for displaying detections (0.0 to 1.0)."
    )
    args = parser.parse_args()
    
    main(args)