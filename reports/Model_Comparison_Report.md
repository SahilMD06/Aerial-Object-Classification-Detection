# Aerial Object Classification & Detection — Model Comparison Report

Generated 05 December 2026 from the saved metric files in reports/metrics. Domain: aerial surveillance, wildlife monitoring, and security & defence.

## 1. Problem statement

Classify aerial images as Bird or Drone with a custom CNN and a transfer-learning model, compare the two, deploy the better one in Streamlit, and use YOLOv8 to detect and localise birds and drones in full scenes.

## 2. Datasets

Classification dataset (RGB .jpg, resized to 224×224 and normalised to [0, 1]):

| split   |   bird |   drone |   total |
|:--------|-------:|--------:|--------:|
| train   |   1414 |    1248 |    2662 |
| valid   |    217 |     225 |     442 |
| test    |    121 |      94 |     215 |

Corrupted images found: 0. The training split is imbalanced (1.13:1, bird : drone), so balanced class weights were applied during training.

Object detection dataset (YOLOv8 format, class 0 = bird, 1 = drone):

| split   |   images |   background_images |   bird_boxes |   drone_boxes |
|:--------|---------:|--------------------:|-------------:|--------------:|
| train   |     2728 |                  66 |         2566 |          1357 |
| valid   |      448 |                   6 |          414 |           249 |
| test    |      224 |                   9 |          177 |            96 |

![Figure 1 – Classification images per split and class](figures/cls_class_distribution.png)
*Figure 1 – Classification images per split and class*

![Figure 2 – Training augmentation: crop, flips, rotation, zoom, brightness](figures/cls_augmentation_preview.png)
*Figure 2 – Training augmentation: crop, flips, rotation, zoom, brightness*

## 3. Models and training setup

- Custom CNN: 4 blocks of [Conv2D → BatchNorm → ReLU] ×2 → MaxPooling → Dropout (32-64-128-256 filters), GlobalAveragePooling → Dense 256 → Dropout 0.5 → sigmoid output.
- Transfer learning: ImageNet backbone with a new head (GAP → Dropout → Dense 128 → Dropout → sigmoid). Phase 1 trains the head on the frozen backbone (Adam 1e-3). Phase 2 fine-tunes the top 30 backbone layers (Adam 1e-5, BatchNorm kept frozen).
- Shared: binary cross-entropy, EarlyStopping (val_loss, patience 6, restores the best weights), ModelCheckpoint, ReduceLROnPlateau. Accuracy, Precision, Recall and F1 were tracked every epoch.
- YOLOv8: a COCO-pretrained checkpoint fine-tuned at 640 px with early stopping, then evaluated with mAP@50 and mAP@50-95.

## 4. Classification results (test set)

| Model                           | Accuracy   |   Precision |   Recall |   F1-score |   Train time (min) |   Epochs |   Params (M) | Val→Test gap   | Selected   |
|:--------------------------------|:-----------|------------:|---------:|-----------:|-------------------:|---------:|-------------:|:---------------|:-----------|
| Transfer Learning (MobileNetV2) | 97.21%     |      0.9889 |   0.9468 |     0.9674 |                8.3 |       19 |         2.42 | 0.3 pp         | ✔          |
| Custom CNN                      | 84.19%     |      0.8409 |   0.7872 |     0.8132 |               51.6 |       16 |         1.24 | -3.64 pp       |            |

Precision, recall and F1 treat drone as the positive class. The generalization gap is validation accuracy minus test accuracy.

![Figure 3 – Test-set metrics per model](figures/model_comparison.png)
*Figure 3 – Test-set metrics per model*

### 4.1 Training curves

![Figure 4.1 – Transfer Learning (MobileNetV2): accuracy and loss](figures/tl_mobilenetv2_curves.png)
*Figure 4.1 – Transfer Learning (MobileNetV2): accuracy and loss*

![Figure 4.2 – Custom CNN: accuracy and loss](figures/custom_cnn_curves.png)
*Figure 4.2 – Custom CNN: accuracy and loss*

### 4.2 Confusion matrices and classification reports

![Figure 5.1 – Transfer Learning (MobileNetV2) confusion matrix](figures/tl_mobilenetv2_confusion_matrix.png)
*Figure 5.1 – Transfer Learning (MobileNetV2) confusion matrix*

Transfer Learning (MobileNetV2) — classification report:

| Class        |   Precision |   Recall |   F1-score |   Support |
|:-------------|------------:|---------:|-----------:|----------:|
| bird         |      0.96   |   0.9917 |     0.9756 |       121 |
| drone        |      0.9889 |   0.9468 |     0.9674 |        94 |
| macro avg    |      0.9744 |   0.9693 |     0.9715 |       215 |
| weighted avg |      0.9726 |   0.9721 |     0.972  |       215 |

![Figure 5.2 – Custom CNN confusion matrix](figures/custom_cnn_confusion_matrix.png)
*Figure 5.2 – Custom CNN confusion matrix*

Custom CNN — classification report:

| Class        |   Precision |   Recall |   F1-score |   Support |
|:-------------|------------:|---------:|-----------:|----------:|
| bird         |      0.8425 |   0.8843 |     0.8629 |       121 |
| drone        |      0.8409 |   0.7872 |     0.8132 |        94 |
| macro avg    |      0.8417 |   0.8358 |     0.838  |       215 |
| weighted avg |      0.8418 |   0.8419 |     0.8412 |       215 |

### 4.3 Findings

- **Transfer Learning (MobileNetV2)** was selected for deployment (highest validation F1). On the unseen test set it reached 97.21% accuracy and an F1-score of 0.9674.
- Versus Custom CNN: +13.02 percentage points test accuracy and +0.1542 test F1.
- Training time: 8.3 min vs 51.6 min, so the selected model trained 6.2x faster.
- Generalization: the smallest validation-to-test accuracy gap was Transfer Learning (MobileNetV2) (0.30 pp). Gaps below about 2 pp indicate the model generalizes to unseen images.
- Transfer Learning (MobileNetV2): the lower recall is on 'drone' (0.947), so most of its errors are drones predicted as the other class.
- Custom CNN: the lower recall is on 'drone' (0.787), so most of its errors are drones predicted as the other class.

## 5. Object detection results (YOLOv8)

| split      | class   |   precision |   recall |   mAP@50 |   mAP@50-95 |
|:-----------|:--------|------------:|---------:|---------:|------------:|
| validation | all     |      0.8851 |   0.7308 |   0.8113 |      0.5192 |
| validation | bird    |      0.8612 |   0.5942 |   0.7137 |      0.4113 |
| validation | drone   |      0.909  |   0.8675 |   0.909  |      0.627  |
| test       | all     |      0.8712 |   0.7825 |   0.835  |      0.5333 |
| test       | bird    |      0.8353 |   0.6497 |   0.7475 |      0.4457 |
| test       | drone   |      0.9071 |   0.9152 |   0.9226 |      0.6209 |

- On the test split YOLOv8 reached mAP@50 = 0.835 and mAP@50-95 = 0.533 (precision 0.871, recall 0.782).
- 'drone' is detected more reliably than 'bird' (mAP@50 0.923 vs 0.748). Small, distant objects and cluttered sky backgrounds account for most misses.

![Figure 6 – YOLOv8 training curves (loss, precision, recall, mAP)](figures/yolo_results.png)
*Figure 6 – YOLOv8 training curves (loss, precision, recall, mAP)*

![Figure 7 – YOLOv8 normalised confusion matrix](figures/yolo_confusion_matrix_normalized.png)
*Figure 7 – YOLOv8 normalised confusion matrix*

![Figure 8 – YOLOv8 predictions on test images](figures/yolo_test_predictions.png)
*Figure 8 – YOLOv8 predictions on test images*

## 6. Conclusion and deployment

The Transfer Learning (MobileNetV2) classifier was exported as models/classification/best_model.keras (test accuracy 97.21%, test F1 0.9674). The YOLOv8 weights were exported as models/yolov8/best.pt. The Streamlit app (streamlit run app.py) serves both: a Bird/Drone label with a confidence score, and detection results with bounding boxes.

Possible improvements: train YOLOv8s or YOLOv8m at a larger image size for small birds, add hard-negative examples (kites, planes), and use test-time augmentation for the classifier.
