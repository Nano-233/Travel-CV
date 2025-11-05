# model.py
"""
Defines the Faster R-CNN model architecture.
"""
import torchvision.models as models
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def get_model(num_classes):
    """
    Loads a Faster R-CNN model pre-trained on COCO and
    replaces the classifier head with a new one for our
    custom number of classes.
    """
    # Load a pre-trained model
    model = models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    
    # Get the number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    # Replace the pre-trained head
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model