# Harvest-IQ

**Smart Decisions. Better Harvests.**

Harvest-IQ is a smart, data-driven web application designed to help farmers make informed agricultural decisions through crop recommendation, plant disease detection, and fertilizer recommendation.

The application combines Machine Learning, Deep Learning, and web technologies to provide recommendations based on soil nutrients, environmental conditions, and uploaded plant images.

---

## Overview

Harvest-IQ aims to support better agricultural decision-making by providing three main features:

- **Crop Recommendation:** Predicts a suitable crop based on soil nutrients and environmental conditions using a Random Forest classifier.
- **Plant Disease Detection:** Identifies plant diseases from uploaded leaf images using a VGG19-based Convolutional Neural Network (CNN).
- **Fertilizer Recommendation:** Provides fertilizer suggestions based on the selected crop and available soil nutrient information.

The application also provides access to the official Soil Health Card portal, where users can obtain their soil health information.

---

## Features

### 1. Crop Recommendation
- Accepts Nitrogen (N), Phosphorus (P), Potassium (K), temperature, humidity, pH, and rainfall values.
- Uses a trained Random Forest classification model.
- Predicts a suitable crop based on the supplied input parameters.

### 2. Plant Disease Detection
- Accepts uploaded plant leaf images.
- Uses a VGG19-based CNN model with transfer learning.
- Classifies images into 15 plant health and disease categories.
- Displays the predicted disease or healthy condition.

### 3. Fertilizer Recommendation
- Uses soil nutrient information and crop selection to provide fertilizer recommendations.
- Implements rule-based recommendation logic.

### 4. Soil Health Card Access
- Provides a link to the official Government of India Soil Health Card portal.
- Allows users to access the portal to obtain their soil nutrient information.

### 5. User Authentication
- Provides user registration and login functionality.
- Uses a PostgreSQL database for application data storage.

---

## Machine Learning and Deep Learning Models

### Crop Recommendation – Random Forest

A Random Forest classifier is used to predict suitable crops based on seven input features:

- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- pH
- Rainfall

**Model Performance**

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **99.32%** |
| Test Samples | 440 |
| Macro Precision | 99% |
| Macro Recall | 99% |
| Macro F1-Score | 99% |
| Weighted Precision | 99% |
| Weighted Recall | 99% |
| Weighted F1-Score | 99% |

### Plant Disease Detection – VGG19 CNN

The plant disease detection system uses VGG19 with ImageNet-pretrained weights for transfer learning.

**Model Configuration**
- Architecture: VGG19
- Input Image Size: 256 × 256
- Number of Classes: 15
- Optimizer: Adam
- Loss Function: Categorical Crossentropy
- Data Augmentation: Zoom, shear, and horizontal flipping
- Early Stopping: Used during training

**Dataset and Training**
- Total Images: 20,638
- Training Images: 14,446
- Validation Images: 3,096
- Testing Images: 3,096
- Data Split: 70% Training, 15% Validation, 15% Testing

**Model Performance**

| Evaluation Metric | Result |
|---|---:|
| Best Validation Accuracy | **92.05%** |
| Test Accuracy | **91.44%** |
| Macro Precision | 90.41% |
| Macro Recall | 91.13% |
| Macro F1-Score | 90.61% |
| Weighted Precision | 91.84% |
| Weighted Recall | 91.44% |
| Weighted F1-Score | 91.51% |

The CNN classifies images into 15 categories covering Pepper, Potato, and Tomato plant conditions.

---

## Model Evaluation

Model evaluation was performed using test data separate from the training and validation data.

The project includes evaluation reports and visualizations for both models.

### Random Forest Evaluation
- Confusion Matrix
- Feature Importance
- Correlation Heatmap
- Crop Distribution
- Classification Evaluation Report

### CNN Evaluation
- Accuracy Graph
- Loss Graph
- Confusion Matrix
- Class-wise Accuracy
- Classification Report
- Training History

The evaluation files are available in the `rf/` and `cnn/` directories.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Database | PostgreSQL |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras, VGG19 |
| Data Processing | NumPy, Pandas |
| Model Serialization | Joblib |
| Image Processing | Pillow |
| Visualization | Matplotlib |
| Database Integration | Flask-SQLAlchemy, psycopg2 |

---

## Datasets

The datasets used for training the machine learning and deep learning models were obtained from Kaggle.

### 1. Crop Recommendation Dataset
- Source: Kaggle
- File: `Crop_recommendation.csv`
- Used for: Training the Random Forest crop recommendation model.
- Dataset link: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

### 2. Plant Disease Detection Dataset
- Source: Kaggle – PlantVillage dataset
- File: Plant disease image dataset
- Used for: Training the VGG19-based CNN model.
- Dataset link: https://www.kaggle.com/datasets/emmarex/plantdisease

**Note:** The original datasets are not included in this GitHub repository. Please download them from their respective sources and follow the applicable dataset licence and usage terms.

---

## Project Structure

```text
Harvest-IQ/
│
├── app.py
├── crop1.py
├── fertilizer_recommendation.py
├── python_projects.py
│
├── cnn/
│   ├── cnn_accuracy_graph.png
│   ├── cnn_loss_graph.png
│   ├── cnn_confusion_matrix.png
│   ├── cnn_classification_report.txt
│   └── other evaluation visualizations
│
├── rf/
│   ├── crop_confusion_matrix.png
│   ├── crop_correlation_heatmap.png
│   ├── crop_distribution.png
│   ├── crop_feature_importance.png
│   └── crop_evaluation_report.txt
│
├── static/
│   └── ui/
│       ├── home.png
│       ├── signup.png
│       ├── login.png
│       ├── main.png
│       ├── cr1.png
│       ├── cr2.png
│       ├── fr1.png
│       ├── fr2.png
│       ├── pdp1.png
│       └── pdp2.png
│
├── templates/
│
├── requirements.txt
├── README.md
└── .gitignore
```

**Note:** The trained model files, original datasets, virtual environments, and generated CSV files are excluded from the repository.

---

## Application Screenshots

### Home Page
![Home Page](static/ui/home.png)

### User Registration
![Signup Page](static/ui/signup.png)

### User Login
![Login Page](static/ui/login.png)

### Main Dashboard
![Main Dashboard](static/ui/main.png)

### Crop Recommendation
![Crop Recommendation](static/ui/cr1.png)
![Crop Recommendation Result](static/ui/cr2.png)

### Fertilizer Recommendation
![Fertilizer Recommendation](static/ui/fr1.png)
![Fertilizer Recommendation Result](static/ui/fr2.png)

### Plant Disease Detection
![Plant Disease Detection](static/ui/pdp1.png)
![Plant Disease Detection Result](static/ui/pdp2.png)

---

## Installation and Setup

Follow these steps to run Harvest-IQ locally.

### Prerequisites

Make sure the following are installed:

- Python 3.12
- PostgreSQL
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/samfer2359-projects/Harvest-IQ.git
```

Navigate into the project directory:

```bash
cd Harvest-IQ
```

### 2. Create a Virtual Environment

```bash
py -3.12 -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure PostgreSQL

Create a PostgreSQL database named:

```text
harvestiq
```

Configure the database connection in the application using your own PostgreSQL username and password.

Example connection format:

```text
postgresql+psycopg2://USERNAME:PASSWORD@localhost/harvestiq
```

Do not publish your actual database password or other credentials on GitHub.

### 5. Obtain the Trained Models

The trained model files are not included in this repository.

The application requires the following files:

- `crop_recommendation_model.pkl`
- `best_plant_disease_model.keras`

Place both files in the project root directory, alongside `app.py`.

These files must be obtained separately from the project owner or recreated by training the models using the appropriate datasets and training code.

### 6. Run the Application

```bash
python app.py
```

Open the local address displayed in your terminal to access Harvest-IQ.

---

## Limitations

- Crop recommendations depend on the quality and range of the dataset used for model training.
- Plant disease predictions are limited to the 15 categories included in the training dataset.
- Prediction accuracy may vary for images that differ significantly from the training images.
- Fertilizer recommendations follow predefined rules and depend on the supplied soil information.
- The application is currently configured for local development.

---

## Future Improvements

- Expand the plant disease dataset to include additional crops and disease categories.
- Improve model performance with more diverse training images.
- Enhance fertilizer recommendations using more detailed soil information.
- Improve the user interface and overall user experience.
- Explore deployment options for wider accessibility.

---

## Contributors

- Siddhi Kale
- Neha Jaiswal
- Samantha Fernandes

---

## Project Status

**Completed – Local Development Version**

Harvest-IQ integrates machine learning, deep learning, and web technologies to support crop selection, plant disease identification, and fertilizer recommendations.