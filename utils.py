# utils.py
"""
Contains utility functions for inference and visualization.
"""
import torch
from torchvision.transforms import v2 as T
import cv2
import numpy as np
import requests
from PIL import Image

# Import settings from our config file
import config

# --- Constants for Visualization ---
# Create a map from our local ID (1, 2, 3...) to the class name
ID_TO_NAME_MAP = {i+1: name for i, name in enumerate(config.CLASS_NAMES)}
COLORS = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (255, 255, 0), (0, 255, 255)]

# Transform for a single inference image
INFERENCE_TRANSFORM = T.Compose([
    T.ToImage(),
    T.ConvertImageDtype(torch.float),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def draw_predictions_on_image(img_url, model, device, score_threshold=0.6):
    """
    Downloads an image, runs it through the model,
    and returns an image with bounding boxes drawn on it.
    """
    try:
        # Download the image
        img = Image.open(requests.get(img_url, stream=True).raw).convert("RGB")
    except Exception as e:
        print(f"Error loading image URL: {e}")
        return None
    
    # Convert from PIL (RGB) to OpenCV (BGR) format for drawing
    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # 2. Prepare Image for Model
    model.eval() 
    img_tensor = INFERENCE_TRANSFORM(img).to(device)
    img_tensor = img_tensor.unsqueeze(0) # Add batch dimension [1, 3, H, W]

    # 3. Get Predictions
    with torch.no_grad():
        prediction = model(img_tensor)
        
    # Extract results from the prediction
    boxes = prediction[0]['boxes'].cpu().numpy()
    labels = prediction[0]['labels'].cpu().numpy()
    scores = prediction[0]['scores'].cpu().numpy()
    
    print(f"Found {len(boxes)} total objects. Filtering...")

    # 4. Filter and Draw
    drawn_img = cv_img.copy()
    obj_count = 0
    for box, label, score in zip(boxes, labels, scores):
        # Filter by confidence score
        if score > score_threshold:
            obj_count += 1
            xmin, ymin, xmax, ymax = [int(coord) for coord in box]
            
            # Get class name and a unique color
            class_name = ID_TO_NAME_MAP.get(label, "N/A")
            color = COLORS[label % len(COLORS)]

            # Draw the main bounding box
            cv2.rectangle(drawn_img, (xmin, ymin), (xmax, ymax), color, 2)
            
            # --- Smart Label Placement ---
            # Prepare text label and get its size
            label_text = f"{class_name}: {score:.2f}"
            (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)

            # Check if drawing *above* the box goes off-screen
            if ymin - h - 10 < 0:
                # If YES, draw INSIDE the box
                text_y_pos = ymin + h + 5  
                bg_rect_pt1 = (xmin, ymin)
                bg_rect_pt2 = (xmin + w, ymin + h + 10)
            else:
                # If NO, draw OUTSIDE (above) the box
                text_y_pos = ymin - 5  
                bg_rect_pt1 = (xmin, ymin - h - 10)
                bg_rect_pt2 = (xmin + w, ymin)

            # Draw the text background and the text
            cv2.rectangle(drawn_img, bg_rect_pt1, bg_rect_pt2, color, -1)
            cv2.putText(drawn_img, label_text, (xmin, text_y_pos), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            
    print(f"Drew {obj_count} objects on the image.")
    return drawn_img