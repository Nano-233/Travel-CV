# Travel Object Detector

This project is a computer vision model that detects 10 travel-related objects in images. It's built by finetuning a Faster R-CNN (ResNet-50) model on a custom subset of the COCO 2017 dataset.

---

### Features

* Detects 10 classes: `person`, `airplane`, `bus`, `train`, `boat`, `bench`, `backpack`, `handbag`, `suitcase`, `surfboard`.
* Finetuned on ~2000 images from the COCO dataset.
* Achieves a final training loss of ~0.34.

## **📸 Project Demo**

![My Model's Output](img/output.png)

---

### Setup & Installation

1.  **Clone the repository:**

2.  **Create a virtual environment and install dependencies:**
    ```bash
    # Using conda
    conda create -n travel_pack python=3.10
    conda activate travel_pack
    pip install -r requirements.txt
    ```

3.  **Download the COCO 2017 Dataset:**
    The training script requires the COCO 2017 validation dataset.
    * Download annotations [here](http://images.cocodataset.org/annotations/annotations_trainval2017.zip).
    * Download val2017 images [here](http://images.cocodataset.org/zips/val2017.zip).
    * Create a `coco_data` folder and structure it as follows:
        ```
        TravelPack_Detector/
        |-- coco_data/
            |-- annotations/
                |-- instances_val2017.json
            |-- val2017/
                |-- 000000000139.jpg
                |-- ...
        ```

---

### ⚡ Usage

#### To Train a New Model:
Run the training script. The trained model (`travel_pack_detector.pth`) will be saved in the root directory.

```bash
python train.py
```

#### To Run inference:
Use the `predict.py` script with a direct URL to an image.

```bash
python predict.py --url "[link here]"
```
