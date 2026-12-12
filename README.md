# Harvest-IQ

### Smart Decisions. Better Harvests.

Harvest-IQ is a machine-learning-powered agricultural web application designed to support farmers in making informed decisions about crop selection, plant disease identification, and fertilizer usage.

The application combines machine learning, deep learning, web development, and database technologies to provide agricultural recommendations using soil properties, environmental conditions, and uploaded plant images.

---


## Project Overview

Harvest-IQ provides three major agricultural functionalities:

- **Crop Recommendation:** Recommends suitable crops based on soil nutrients and environmental conditions using a Random Forest classification model.
- **Plant Disease Detection:** Identifies plant diseases from uploaded leaf images using a VGG19-based Convolutional Neural Network (CNN).
- **Fertilizer Recommendation:** Suggests suitable fertilizers based on soil nutrient composition and other input parameters.

The application uses Flask for backend development, PostgreSQL for database management, and HTML and CSS for its web interface.

It also provides access to India's official Soil Health Card portal, helping farmers obtain soil nutrient information required by the crop recommendation system.

---

## Key Features

### 1. Crop Recommendation

- Recommends suitable crops based on soil and environmental conditions.
- Uses a Random Forest classification algorithm.
- Accepts the following inputs:
  - Nitrogen (N)
  - Phosphorus (P)
  - Potassium (K)
  - Temperature (°C)
  - Humidity (%)
  - Soil pH
  - Rainfall (mm)
- Displays a predicted crop based on the supplied parameters.

**Soil Health Information**

Farmers can visit the official [ICAR Soil Health Card Portal](https://soilhealth.dac.gov.in/) to access their soil health information and obtain nutrient values.

### 2. Plant Disease Detection

- Identifies plant diseases from uploaded leaf images.
- Uses a VGG19-based CNN with transfer learning.
- Uses ImageNet-pretrained VGG19 weights.
- Supports 15 plant health and disease categories.
- Processes uploaded images and displays the predicted classification.
- Provides suggested treatment information based on the predicted category.

### 3. Fertilizer Recommendation

- Suggests suitable fertilizers based on soil composition.
- Accepts the following inputs:
  - Nitrogen (N)
  - Phosphorus (P)
  - Potassium (K)
  - Soil pH
  - Moisture
- Displays fertilizer recommendations and usage guidance.

---

## Website Screenshots

### Home Page

![Home Page](static/ui/home.png)

### User Authentication

**Sign Up Page**

![Sign Up Page](static/ui/signup.png)

**Login Page**

![Login Page](static/ui/login.png)

### Welcome Dashboard

![Welcome Dashboard](static/ui/main.png)

### Crop Recommendation System

**Input Form**

Users enter soil nutrient values and environmental parameters.

![Crop Recommendation Input](static/ui/cr1.png)

**Recommendation Results**

![Crop Recommendation Results](static/ui/cr2.png)

### Fertilizer Recommendation System

**Input Form**

![Fertilizer Recommendation Input](static/ui/fr1.png)

**Recommendation Results**

![Fertilizer Recommendation Results](static/ui/fr2.png)

### Plant Disease Detection

**Image Upload**

Users upload a plant leaf image for classification.

![Plant Disease Detection Upload](static/ui/pdp1.png)

**Prediction Results**

![Plant Disease Detection Results](static/ui/pdp2.png)

---

## Machine Learning and Deep Learning Models

Harvest-IQ incorporates two trained predictive models for its crop recommendation and plant disease detection functionalities.

### 1. Random Forest – Crop Recommendation

A Random Forest classification algorithm is used to predict suitable crops based on soil and environmental parameters.

**Model Configuration**

| Parameter | Details |
|---|---|
| Algorithm | Random Forest Classifier |
| Framework | Scikit-learn |
| Prediction Task | Crop Classification |
| Input Features | N, P, K, Temperature, Humidity, pH, Rainfall |
| Test Samples | 440 |
| Test Accuracy | **99.32%** |
| Model Format | Joblib (`.pkl`) |

**Evaluation Results**

| Metric | Result |
|---|---:|
| Test Accuracy | 99.32% |
| Macro Precision | 99% |
| Macro Recall | 99% |
| Macro F1-Score | 99% |
| Weighted Precision | 99% |
| Weighted Recall | 99% |
| Weighted F1-Score | 99% |

*The precision, recall, and F1-score values are rounded.*

**Feature Importance**

The model's feature importance analysis produced the following results:

| Feature | Importance |
|---|---:|
| Rainfall | 23.06% |
| Humidity | 21.74% |
| Potassium (K) | 17.89% |
| Phosphorus (P) | 15.05% |
| Nitrogen (N) | 10.28% |
| Temperature | 6.80% |
| pH | 5.19% |

These values represent the relative feature importance reported by the trained Random Forest model.

### 2. VGG19 – Plant Disease Classification

A VGG19-based Convolutional Neural Network is used to classify plant leaf images into 15 different plant health and disease categories.

The model uses transfer learning with ImageNet-pretrained VGG19 weights.

**Model Configuration**

| Parameter | Details |
|---|---|
| Architecture | VGG19 |
| Approach | Transfer Learning |
| Framework | TensorFlow / Keras |
| Dataset | PlantVillage |
| Total Images | 20,638 |
| Number of Classes | 15 |
| Input Image Size | 256 × 256 |
| Training Epochs | 9 |
| Best Validation Accuracy | 92.05% |
| Test Accuracy | **91.44%** |
| Model Format | Keras (`.keras`) |

**Dataset Split**

| Dataset | Number of Images |
|---|---:|
| Training | 14,446 |
| Validation | 3,096 |
| Testing | 3,096 |
| **Total** | **20,638** |

**Evaluation Results**

| Metric | Result |
|---|---:|
| Test Accuracy | 91.44% |
| Macro Precision | 90.41% |
| Macro Recall | 91.13% |
| Macro F1-Score | 90.61% |
| Weighted Precision | 91.84% |
| Weighted Recall | 91.44% |
| Weighted F1-Score | 91.51% |

---

## Model Evaluation

Both predictive models were evaluated using their respective held-out test datasets.

Evaluation reports and visualizations were generated to assess model performance.

### Random Forest Evaluation Outputs

- Test accuracy.
- Classification report.
- Confusion matrix.
- Feature importance values.
- Feature importance visualization.

### CNN Evaluation Outputs

- Training and validation accuracy graph.
- Training and validation loss graph.
- Classification report.
- Class-wise accuracy report.
- Confusion matrix.
- Training history.
- Training, validation, and test dataset split files.
- Performance summary.

The CNN evaluation files are stored in the `cnn/` directory.

These reports help examine classification performance, identify prediction errors, and understand model behaviour across different classes.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Frontend | HTML, CSS |
| Backend | Python, Flask |
| Database | PostgreSQL |
| Machine Learning | Scikit-learn, Random Forest |
| Deep Learning | TensorFlow, Keras, VGG19 |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow |
| Data Visualization | Matplotlib |
| Model Serialization | Joblib, Keras |

---

## System Workflow

1. The user accesses Harvest-IQ through the web interface.
2. The user selects a required agricultural functionality.
3. The application accepts soil and environmental parameters or a plant leaf image.
4. The Flask backend processes the submitted information.
5. The appropriate prediction model or recommendation logic generates a result.
6. The application displays the recommendation or classification result to the user.

---

## Datasets

### 1. Crop Recommendation Dataset

The crop recommendation model uses structured agricultural data containing soil nutrient values and environmental parameters, including:

- Nitrogen
- Phosphorus
- Potassium
- Temperature
- Humidity
- pH
- Rainfall

### 2. Plant Disease Dataset

The plant disease detection model uses the PlantVillage dataset.

- Dataset: [Plant Disease Dataset – Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)
- Total images used: 20,638
- Selected categories: 15
- Training images: 14,446
- Validation images: 3,096
- Testing images: 3,096

The complete dataset is not included in the repository because of its size.

**Dataset Setup**

1. Open the Kaggle dataset link.
2. Download the dataset ZIP archive.
3. Extract the downloaded archive.
4. Arrange the image folders according to the directory structure expected by the CNN training code.

---

## Installation and Setup

### Prerequisites

Ensure that the following software is installed:

- Python 3.12
- PostgreSQL
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Harvest-IQ.git
```

### 2. Navigate to the Project Directory

```bash
cd Harvest-IQ
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

Upgrade pip and install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Configure PostgreSQL

1. Ensure that PostgreSQL is installed and running.
2. Create the database named `harvestiq` if it does not already exist.
3. Configure the database connection in the application.
4. Use your own local PostgreSQL credentials.
5. Ensure that the required database tables are initialized.

**Important:**  Use environment variables or a local configuration file excluded from version control where appropriate.

### 7. Verify Model Files

Ensure that the trained model files are present in the locations expected by `app.py`.

The project uses:

- `crop_recommendation_model.pkl` – Random Forest model.
- `best_plant_disease_model.keras` – CNN model.

The CNN evaluation reports and graphs are stored in the `cnn/` directory.

### 8. Run the Application

```bash
python app.py
```

Open the local URL displayed in the terminal to access Harvest-IQ.

---

## Project Structure

The following is a simplified overview of the main project files and directories:

```text
Harvest-IQ/
│
├── app.py
├── requirements.txt
├── README.md
│
├── crop_recommendation_model.pkl
├── best_plant_disease_model.keras
│
├── cnn/
│   ├── cnn_accuracy_graph.png
│   ├── cnn_loss_graph.png
│   ├── cnn_classification_report.csv
│   ├── cnn_classification_report.txt
│   ├── cnn_class_wise_accuracy.csv
│   ├── cnn_confusion_matrix.csv
│   ├── cnn_confusion_matrix.png
│   ├── cnn_performance_summary.csv
│   ├── cnn_training_history.csv
│   ├── cnn_train_data.csv
│   ├── cnn_validation_data.csv
│   └── cnn_test_data.csv
│
├── static/
│   └── ui/
│       ├── home.png
│       ├── signup.png
│       ├── main.png
│       └── ...
│
└── templates/
    └── ...
```

*This is an illustrative structure. Additional application files, templates, scripts, and directories may be present in the repository.*

---

## Contributors

- **Siddhi Kale**
- **Neha Jaiswal**
- **Samantha Fernandes**

---

## Limitations and Future Improvements

Harvest-IQ demonstrates the integration of machine learning, deep learning, and web application development in an agricultural context.

Potential future improvements include:

- Integrating automated soil information retrieval where an authorized data source or API is available.
- Improving input validation and user guidance.
- Expanding the plant disease dataset to include more real-world images and environmental variations.
- Adding explainability features to help users understand model predictions.
- Improving application deployment and scalability.
- Conducting additional testing with real-world agricultural data.

---

## Project Status

Harvest-IQ is currently configured for local development.

Both predictive models have been trained and evaluated:

- **Random Forest:** 99.32% test accuracy for crop recommendation.
- **VGG19-based CNN:** 91.44% test accuracy for plant disease classification.

The application integrates these models with a Flask backend, PostgreSQL database, and web interface.

The reported results are based on the respective held-out test datasets. Actual predictions on field conditions may vary depending on data quality, environmental factors, image quality, and other real-world variables.

---

**Harvest-IQ – Smart Decisions. Better Harvests.**