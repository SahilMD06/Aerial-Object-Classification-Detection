# Project Video — Recording Script (≈8–10 minutes)

**Setup:** record your screen with OBS, the Xbox Game Bar (Win + Alt + R) or Loom. Keep these open in separate tabs/windows before you start:
1. The GitHub repository page
2. VS Code with the project folder
3. `reports/Model_Comparison_Report.docx`
4. The Streamlit app (`streamlit run app.py`) with a few test images ready

Speak at a relaxed pace. The *[On screen]* lines tell you what to show; the quoted text is what to say. Use your own words where it feels more natural.

---

## 1. Introduction (≈45 s)
*[On screen: README on GitHub]*

> "Hi, I'm Sahil Mohammed. This is my project, **Aerial Object Classification and Detection**. The goal is to tell **birds** apart from **drones** in aerial images. That matters for airspace security, where drones need to be flagged in restricted zones; for airports, where bird activity near runways causes bird strikes; and for wildlife protection near wind farms.
> I built two things: an image classifier that answers 'bird or drone?', and a YOLOv8 object detector that finds and boxes every bird and drone in a scene. Both are deployed in a Streamlit app."

## 2. Datasets & EDA (≈1 min)
*[On screen: notebooks/01_EDA.ipynb → class distribution chart, sample grid, augmentation preview, detection samples]*

> "There are two datasets. The classification set has 3,319 images: 2,662 for training, 442 for validation and 215 for testing. The two classes are close to balanced, at about 1.13 birds per drone in training, so I applied class weights.
> I checked every image for corruption, resized everything to 224 by 224 and normalised the pixels to the 0-to-1 range.
> For augmentation I used random crops, horizontal and vertical flips, rotation, zoom and brightness changes. Here's what one image looks like after these transforms.
> The detection set is in YOLOv8 format, with 3,400 images and bounding-box labels. Birds outnumber drones about two to one, and many birds are tiny, which makes detection harder."

## 3. Code structure (≈1 min)
*[On screen: VS Code, expand `src/`]*

> "The code is modular. `config.py` holds every path and hyperparameter. `preprocessing.py` builds the tf.data pipeline. `models.py` defines the architectures. `train_classifier.py`, `evaluate.py` and `yolo_detection.py` are command-line scripts, and the notebooks call the same functions, so there's one source of truth.
> `report.py` generates the model comparison report automatically from the saved metrics."

## 4. Classification models (≈1.5 min)
*[On screen: `models.py` → `build_custom_cnn`, then `build_transfer_model`]*

> "Model one is a **custom CNN**: four convolutional blocks, each with batch normalisation, ReLU, max pooling and dropout, followed by global average pooling, a dense layer with dropout, and a sigmoid output.
> Model two uses **transfer learning** with MobileNetV2 pre-trained on ImageNet. I trained in two phases. First the backbone is frozen and only the new head is trained. Then I unfreeze the top 30 layers and fine-tune them at a very low learning rate.
> Both models use EarlyStopping, ModelCheckpoint and ReduceLROnPlateau, and I tracked accuracy, precision, recall and F1-score."

*[On screen: training curves for both models]*

> "These are the accuracy and loss curves. *(Point out where validation loss stops improving and early stopping kicks in, and the dashed line where fine-tuning starts.)*"

## 5. Evaluation & comparison (≈1.5 min)
*[On screen: Model_Comparison_Report.docx → results table, confusion matrices, findings]*

> "On the unseen test set, the custom CNN reached **84.2 %** accuracy and the transfer-learning model reached **97.2 %**, with F1-scores of **0.81** and **0.97**. Transfer learning also trained six times faster: 8 minutes versus 52.
> The confusion matrices show where each model goes wrong. MobileNetV2 made only 6 mistakes out of 215 images, and 5 of those were small or distant drones predicted as birds.
> I chose the deployed model by **validation F1**, so the test set stayed completely unseen, and I compared training time and the gap between validation and test accuracy as a measure of generalisation. The best model is exported automatically as `best_model.keras`."

## 6. YOLOv8 detection (≈1 min)
*[On screen: `data.yaml`, then the YOLO results in the report]*

> "For detection I wrote this `data.yaml` with the two classes and fine-tuned a pre-trained YOLOv8 model on a GPU. On the test split it reached **mAP@50 of 0.835** and **mAP@50-95 of 0.533**. Drones are detected very reliably at 0.92 mAP@50. Birds are harder at 0.75, because many are only a few pixels wide. Here are some predictions on test images."

## 7. Live demo (≈2 min)
*[On screen: Streamlit app]*

> "Now the app. In **Classification mode** I upload an image…" *(upload a bird)* "…and it predicts **Bird** with *(read the %)* confidence, showing both class probabilities. I can switch between the custom CNN and transfer-learning models, and the confidence slider marks low-confidence predictions as 'Uncertain'."
> *(Upload a drone image.)*
> "In **Object Detection mode**, YOLOv8 draws a box around every object, with its label and confidence. It counts birds and drones and raises an alert when a drone is detected. The sliders control the confidence and overlap thresholds."
> *(Show a scene with several objects, then lower the threshold to show more boxes.)*

## 8. Wrap-up (≈30 s)
*[On screen: GitHub README]*

> "To sum up: I built and compared a custom CNN and a transfer-learning classifier, trained a YOLOv8 detector, and deployed both in a Streamlit app. Everything is on GitHub with documentation and a comparison report. Next steps would be a larger YOLO model for very small birds, and adding hard negatives such as kites and planes. Thank you!"

---

### Checklist before recording
- [x] Results are filled in from the 5 Dec 2026 training run (read the live confidence % from the app during the demo)
- [ ] The app opens and both modes work
- [ ] Notifications are muted and unrelated tabs are closed
- [ ] Do a 30-second test recording to check the audio
