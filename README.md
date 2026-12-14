# Deep Learning Applications for Earth Observation

This repository has my notebooks for three deep learning projects on satellite imagery: building detection, landslide detection and flood segmentation. All three are image segmentation tasks built with TensorFlow / Keras.

I wrote this code while taking the Udemy course [Deep Learning Application for Earth Observation](https://www.udemy.com/course/deep-learning-application-for-earth-observation/) by Tek Kshetri (completed December 2026, [certificate](https://ude.my/UC-505c6d3a-1d97-43b5-93e5-c399bef59bed)).

## Projects

| Project | Notebook | Model | Input |
|---------|----------|-------|-------|
| Building Detection | `BuildingDetection.ipynb` | U-Net | 128 x 128 RGB tiles |
| Landslide Detection | `Landslide_inventory_Detection_using_SAR.ipynb` | Attention U-Net | 64 x 64 tiles, 4 bands |
| Flood Segmentation | `Flood-Segmentation/flood_segmentation_v2_keras_tuner_vscode.ipynb` | Attention U-Net with Keras Tuner | 512 x 512 images |

### 1. Building Detection

Finds building footprints in satellite image tiles.

- Data: 70 training tiles and 30 test tiles (128 x 128, RGB), each with a building mask
- Model: U-Net with 3 encoder blocks, skip connections and dropout. The last layer uses sigmoid to give a 0/1 building mask.
- Training: Adam optimizer, mean squared error loss, 100 epochs, batch size 10
- Output: predicted masks are thresholded at 0.5 and compared with the real masks
- Final validation loss: about 0.10

[Open in Colab](https://colab.research.google.com/github/DibikshyaShrestha20/Deep-Learning-Applications/blob/main/BuildingDetection.ipynb)

### 2. Landslide Inventory Detection

Maps landslide areas from multi-band image tiles.

- Data: 752 training tiles and 189 test tiles (64 x 64, 4 bands), each with a landslide mask
- Model: Attention U-Net. Attention gates on the skip connections help the model focus on landslide areas.
- Loss: Dice loss
- Metrics: Precision, Recall, F1-score and IoU (from the `segmentation-models` library)
- Tuning: grid search over number of filters (4, 8, 16, 32), learning rates (0.01 to 0.0001) and batch sizes (4, 8, 16, 32). Results are saved to a CSV file.
- Training: up to 200 epochs with early stopping (patience 30). The best weights are saved.
- The best model (4 filters, batch size 4, learning rate 0.001) is loaded and its predictions are plotted next to the true masks.

[Open in Colab](https://colab.research.google.com/github/DibikshyaShrestha20/Deep-Learning-Applications/blob/main/Landslide_inventory_Detection_using_SAR.ipynb)

### 3. Flood Segmentation

Segments flooded areas in images.

- Data: 290 image and mask pairs, split 80/20 (232 training, 58 testing)
- Data loading: a custom Keras data generator that resizes images to 512 x 512 and adds augmentation (rotation, shifts, zoom, horizontal and vertical flips)
- Model: Attention U-Net
- Hyperparameter tuning with Keras Tuner (Random Search, 15 trials), which tested:
  - first layer filters: 32 or 64
  - activation: ReLU or Leaky ReLU
  - batch normalization: on or off
  - learning rate: 0.0001 to 0.01
  - loss: Dice, binary cross-entropy, weighted binary cross-entropy or focal loss
- Best validation F1-score during tuning: 0.813
- Training: up to 50 epochs with early stopping and model checkpoint based on validation F1-score

Results on the test set:

| Accuracy | F1-score | Precision | Recall | Dice |
|----------|----------|-----------|--------|------|
| 0.851 | 0.747 | 0.913 | 0.656 | 0.747 |


## Repository Structure

```
Deep-Learning-Applications/
├── BuildingDetection.ipynb
├── Landslide_inventory_Detection_using_SAR.ipynb
├── Flood-Segmentation/
│   └── flood_segmentation_v2_keras_tuner_vscode.ipynb
└── README.md
```

## Requirements

- Python 3
- TensorFlow / Keras
- numpy, pandas, matplotlib
- Pillow, OpenCV
- scikit-learn
- rasterio
- segmentation-models (landslide notebook)
- keras-tuner, focal-loss (flood notebook)

```bash
pip install tensorflow numpy pandas matplotlib pillow opencv-python scikit-learn rasterio segmentation-models keras-tuner focal-loss
```

## How to Run

1. Open a notebook in Google Colab using its link above, or clone the repository:

   ```bash
   git clone https://github.com/DibikshyaShrestha20/Deep-Learning-Applications.git
   ```

2. The datasets are not included in this repository. The building and landslide notebooks read data from Google Drive, so put the data in your Drive and change the paths in the notebook.
3. Run the cells from top to bottom. A GPU is recommended (in Colab: Runtime > Change runtime type > GPU).

## Acknowledgement

These projects follow the Udemy course *Deep Learning Application for Earth Observation* by Tek Kshetri. The course data and the original code ideas come from the course. The course's own code is at [iamtekson/deep-learning-for-earth-observation](https://github.com/iamtekson/deep-learning-for-earth-observation).

## Author

Dibikshya Shrestha, Geomatics Engineer
