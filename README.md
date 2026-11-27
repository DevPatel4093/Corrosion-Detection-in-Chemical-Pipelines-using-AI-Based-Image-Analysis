# AI-Based Corrosion and Surface Defect Detection in Chemical Pipelines🏭⚠️🛢️📊

An AI-powered image classification system that detects corrosion and different surface defects in chemical pipelines using deep learning, CNN-based image classification, and Grad-CAM explainability.

## 📌 Project Overview

Chemical pipelines are widely used in industries for transporting chemicals and other materials. Over time, pipeline surfaces may develop corrosion, cracks, rust, paint damage, and other defects that can affect their condition and reliability.

Traditional inspection methods often require manual observation, which can be time-consuming and dependent on human expertise.

This project aims to develop an AI-based pipeline inspection system that analyzes uploaded pipeline surface images and classifies them into different defect categories. It also uses Grad-CAM to visualize the image regions that contribute to the model's prediction.

The system provides an interactive web interface built using Streamlit, allowing users to upload images, view predictions, examine confidence scores, and visualize Grad-CAM heatmaps.

## 🎯 Project Objectives

- Develop an image-based pipeline surface defect classification system.
- Identify multiple types of pipeline surface conditions.
- Apply CNN-based deep learning for image classification.
- Use image preprocessing to prepare input images for model inference.
- Implement Grad-CAM for explainable AI visualization.
- Develop an interactive Streamlit application.
- Maintain a local history of image predictions.

## 🔍 Defect Categories

The system is designed to classify pipeline images into seven categories:

| No. | Category | Description |
|---|---|---|
| 1 | Normal | Pipeline surface without an identified defect |
| 2 | Corroded | Surface showing corrosion-related deterioration |
| 3 | Crack | Visible cracks or fractures on the surface |
| 4 | Leakage | Visible signs associated with leakage |
| 5 | Paint Damage | Damaged, peeled, or deteriorated paint |
| 6 | Rust | Visible rust formation on the surface |
| 7 | Surface Wear | General surface deterioration or wear |

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Model loading and inference |
| CNN | Image classification |
| Grad-CAM | Model explainability |
| NumPy | Numerical operations |
| Pillow (PIL) | Image loading and processing |
| Streamlit | Interactive web application |
| Pandas / CSV | Prediction history management |
| Git and GitHub | Version control and project hosting |

## 🧠 System Workflow

The project follows the workflow below:

1. **Dataset Collection:** Collect and organize pipeline surface images into the required defect categories.
2. **Dataset Preparation:** Organize the images into training and testing datasets.
3. **Image Preprocessing:** Convert images into RGB format, resize them to the required dimensions, and prepare numerical input tensors.
4. **Model Training:** Train the CNN-based image classification model using the prepared dataset.
5. **Model Evaluation:** Evaluate the trained model using appropriate classification metrics.
6. **Image Upload:** Allow users to upload pipeline images through the Streamlit interface.
7. **Defect Prediction:** Pass the uploaded image to the trained model to predict its category.
8. **Grad-CAM Visualization:** Generate a heatmap and overlay to explain which regions influenced the prediction.
9. **Prediction History:** Store prediction metadata in a local CSV file.

## 🏗️ Project Architecture

```text
                 Pipeline Surface Image
                           |
                           v
                  Dataset Preparation
                           |
                           v
                    Preprocessing
                           |
                           v
                    CNN Model
                           |
                           v
                 Defect Classification
                           |
              +------------+------------+
              |                         |
              v                         v
       Prediction Result           Grad-CAM
              |                         |
              |                    Heatmap
              |                         |
              |                    Overlay
              +------------+------------+
                           |
                           v
                  Streamlit Application
                           |
              +------------+------------+
              |                         |
              v                         v
         Display Results          Prediction History
```

## Intended Workflow

```text
Dataset intake -> validation and class mapping -> preprocessing and augmentation
-> baseline CNN -> transfer-learning experiments -> evaluation and model selection
-> Grad-CAM explanations -> severity and maintenance services -> report generation
-> Streamlit deployment -> testing and documentation
```

Each workflow stage will write its outputs to a predictable location, record its configuration, and avoid changing the raw dataset. The final inference flow will be: image upload -> quality checks and preprocessing -> classification -> Grad-CAM -> severity estimate -> maintenance recommendation -> downloadable inspection report.

## ✨ Key Features

### 1. Multi-Class Defect Classification

The trained model predicts the pipeline image category from the seven supported classes.

### 2. Image Upload and Preview

Users can upload pipeline images in supported formats:

- JPG
- JPEG
- PNG

The uploaded image is displayed in the application before prediction.

### 3. Prediction and Confidence Score

The application displays:

- Predicted defect category
- Prediction confidence score
- Class-wise prediction probabilities

### 4. Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize the image regions that contribute to the model's prediction.

The application generates:

- Grad-CAM heatmap
- Heatmap overlay on the original image

This makes the model's prediction easier to interpret.

### 5. Prediction History

The application maintains a local CSV-based prediction history.

The stored information includes:

- Prediction timestamp
- Uploaded filename
- SHA-256 image hash
- Predicted class
- Confidence score

The SHA-256 hash provides a fingerprint of the uploaded image and can help identify identical image content.

## 🛠️ Installation and Setup

### Prerequisites

- Python 3.10 or another Python version compatible with the project's installed dependencies
- pip
- Git
- A code editor such as Visual Studio Code

### Step 1: Navigate to the Project Directory

```bash
cd Corrosion Detetction in Chemical Pipelines using AI-Based Image Analysis
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure the Project

Check the configuration files and ensure that:

- The dataset paths are correct.
- The model checkpoint path points to the trained `.keras` model.
- The image size matches the model's training configuration.
- The Grad-CAM target layer and other explainability settings are correctly configured.

### Step 5: Run the Streamlit Application

```bash
streamlit run app/app.py
```

The application will open in your default web browser.

## 📂 Project Structure

The following is a representative structure of the project:

```text
Pipeline-Defect-Detection/
│
├── app/
│   └── app.py
│
├── configs/
│   ├── dataset.yaml
│   ├── training.yaml
│   └── explainability.yaml
│
├── scripts/
│
├── src/
│   └── pipeline_inspection/
│       ├── data/
│       ├── explainability/
│       ├── services/
│       └── utils/
│
├── requirements.txt
├── README.md
└── .gitignore
```

Source code belongs under `src/pipeline_inspection`, which keeps it importable and prevents application code from being coupled to notebooks or Streamlit. `scripts` contains thin, repeatable entry points; the underlying logic remains in `src`. `configs` stores run settings separately from code, allowing experiments to be reproduced without editing Python files.

## 📊 Model Evaluation

The classification model should be evaluated using appropriate performance metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall correct predictions |
| Precision | Measures how many positive predictions are correct for a class |
| Recall | Measures how many actual class samples are identified |
| F1-Score | Balances precision and recall |
| Confusion Matrix | Shows correct and incorrect predictions across classes |

Actual evaluation results should be reported based on the final model's test-set evaluation. Prediction confidence should not be treated as overall model accuracy.

## 🚀 Future Enhancements

The project can be extended with the following features:

- **Corrosion Severity Estimation:** Classify corrosion into mild, moderate, and severe levels using validated severity labels.
- **Defect Area Segmentation:** Identify and outline the exact affected regions of pipeline images.
- **Corrosion Percentage Estimation:** Estimate the percentage of the surface affected by corrosion using segmentation.
- **Real-Time Detection:** Integrate webcam, mobile camera, or CCTV-based inspection.
- **Mobile Application:** Develop a mobile application for field inspections.
- **Maintenance Recommendation System:** Provide preliminary maintenance guidance based on detected defects.
- **Predictive Maintenance:** Analyze historical inspection records to estimate future maintenance requirements.

## ⚠️ Limitations

- Model predictions depend on the quality, diversity, and labeling of the training dataset.
- Performance may vary with lighting conditions, image quality, camera angles, and unfamiliar surface appearances.
- Grad-CAM provides visual explanations but does not guarantee exact defect boundaries.
- Image classification alone cannot determine actual pipeline structural integrity or establish whether a pipeline is safe to operate.
- The system is an academic prototype and should not replace professional industrial inspection or engineering assessment.
