# Diabetes Mellitus Type 2 Prediction Using Decision Tree

A Machine Learning project that implements the Decision Tree classification algorithm to predict Type 2 Diabetes Mellitus using patient-related attributes.

This project was developed as an academic implementation to explore data preprocessing, model training, classification, and model evaluation using Python.

---

## 1. Project Overview

Type 2 Diabetes Mellitus is a chronic disease that affects how the body regulates blood glucose. Early identification of potential diabetes cases is important for supporting appropriate medical assessment.

In this project, we developed a Decision Tree classification model to predict whether a person belongs to the diabetes or non-diabetes class based on several numerical attributes.

A published research article, *Implementation of Decision Tree Method for Diabetes Mellitus Type 2 Prediction*, was used as a reference to understand the application of Decision Tree algorithms in diabetes prediction.

**Important:** The research article serves as a reference for our study. The Python code, synthetic dataset, preprocessing process, model training, and experimental results documented here are from our own implementation.

---

## 2. Project Objectives

The main objectives of this project are:

- To understand the application of Machine Learning in disease prediction.
- To implement a Decision Tree classification algorithm.
- To perform data preprocessing and normalization.
- To train and evaluate a classification model.
- To apply 5-Fold Cross Validation.
- To analyze the model's performance using evaluation metrics.
- To visualize the resulting Decision Tree and Confusion Matrix.

---

## 3. Dataset Description

The project uses a synthetic diabetes dataset containing 200 records.

The dataset includes five columns:

| Attribute | Description |
|---|---|
| `usia` | Patient's age |
| `tekanan_darah` | Patient's blood pressure |
| `bmi` | Body Mass Index |
| `gdp` | Fasting blood glucose |
| `catatan` | Diabetes classification |

### Target Classes

The target variable contains two categories:

| Class | Numerical Label |
|---|---:|
| Tidak Terkena | 0 |
| Terkena | 1 |

### Dataset Distribution

| Classification | Number of Records |
|---|---:|
| Tidak Terkena | 120 |
| Terkena | 80 |
| **Total** | **200** |

**Note:** The dataset is synthetic and intended for academic experimentation. It does not represent actual patient records.

---

## 4. Technologies and Libraries

The project was developed using Python and the following libraries:

| Library | Purpose |
|---|---|
| Pandas | Loading and manipulating the dataset |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning model development and evaluation |
| Matplotlib | Data and model visualization |
| Joblib | Saving the trained model and scaler |

---

## 5. Project Workflow

The implementation follows several stages.

### 5.1 Data Loading

The dataset is loaded using Pandas.

The program reads the CSV file and prepares the data for further processing.

### 5.2 Data Preparation

The input features are separated from the target variable.

The four input features are:

- Age
- Blood Pressure
- BMI
- GDP

The target variable is the diabetes classification.

### 5.3 Target Encoding

The categorical target values are converted into numerical labels:

- Terkena = 1
- Tidak Terkena = 0

This allows the classification algorithm to process the target variable.

### 5.4 Data Normalization

Min-Max Scaling is applied to normalize the numerical features.

The normalization formula is:

`X_normalized = (X - X_min) / (X_max - X_min)`

This transforms feature values into a range between 0 and 1.

### 5.5 Train-Test Split

The dataset is divided into training and testing sets.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 80% | 160 |
| Testing | 20% | 40 |
| Total | 100% | 200 |

Stratified splitting is used to maintain the class distribution in both datasets.

---

## 6. Decision Tree Model

Decision Tree is a supervised Machine Learning algorithm that can be used for classification.

It creates a tree-like structure in which decisions are made based on feature values.

The model uses entropy as its splitting criterion to determine how the data should be divided.

### Model Parameters

The following parameters are used in our implementation:

| Parameter | Value |
|---|---|
| `criterion` | entropy |
| `splitter` | best |
| `max_depth` | None |
| `min_samples_split` | 4 |
| `min_samples_leaf` | 10 |
| `random_state` | 42 |

The model is implemented using `DecisionTreeClassifier` from Scikit-learn.

---

## 7. Model Validation

To evaluate the consistency of the model, we use 5-Fold Cross Validation.

The dataset is divided into five folds. Each fold is used once as validation data, while the remaining folds are used for training.

### Cross Validation Results

| Fold | Accuracy |
|---|---:|
| Fold 1 | 100% |
| Fold 2 | 90% |
| Fold 3 | 100% |
| Fold 4 | 90% |
| Fold 5 | 97.5% |
| **Average** | **95.5%** |

The average accuracy across the five folds is 95.5%.

---

## 8. Model Evaluation

The model is evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Implementation Results

| Evaluation Metric | Result |
|---|---:|
| Average 5-Fold Accuracy | 95.5% |
| Test Accuracy | 100% |
| Macro Precision | 95.9% |
| Macro Recall | 94.8% |
| Macro F1-Score | 95.3% |

The results above represent the experimental output of our implementation.

The test accuracy and cross-validation results are reported separately because they come from different evaluation procedures.

---

## 9. Generated Outputs

After running the Python program, several output files are generated and stored in the `output` directory.

| File | Description |
|---|---|
| `aturan_pohon_keputusan.txt` | Decision Tree classification rules |
| `confusion_matrix.csv` | Confusion Matrix data |
| `confusion_matrix.png` | Confusion Matrix visualization |
| `dataset_ternormalisasi.csv` | Normalized dataset |
| `evaluasi.csv` | Model evaluation results |
| `hasil_kfold.csv` | Cross-validation results |
| `model_decision_tree.joblib` | Saved trained Decision Tree model |
| `pohon_keputusan.png` | Decision Tree visualization |
| `ringkasan_hasil.txt` | Summary of model results |
| `scaler_minmax.joblib` | Saved Min-Max Scaler |

---

## 10. How to Run the Project

### Requirements

Make sure Python is installed on your computer.

Install the required libraries using:

```bash
pip install pandas numpy scikit-learn matplotlib joblib
```

### Run the Program

Navigate to the project directory and execute:

```bash
python decision_tree_diabetes.py
```

After execution, the program processes the dataset, trains the Decision Tree model, performs evaluation, and generates the output files.

---

## 11. Research Reference

The following research article was used as a reference for understanding the application of the Decision Tree method in Type 2 Diabetes Mellitus prediction.

**Article Title:**

*Implementation of Decision Tree Method for Diabetes Mellitus Type 2 Prediction*

**Journal:** MALCOM: Indonesian Journal of Machine Learning and Computer Science

**Volume:** 4  
**Issue:** 3  
**Year:** 2024  
**Pages:** 1104–1110

**DOI:** https://doi.org/10.57152/malcom.v4i3.1284

The article provides research background and methodological context. Its dataset and reported experimental results should not be confused with the synthetic dataset and results produced by our implementation.

---

## 12. Conclusion

This project demonstrates the implementation of a Decision Tree classification algorithm for Type 2 Diabetes Mellitus prediction.

Through this project, we applied several Machine Learning concepts, including dataset preparation, target encoding, Min-Max normalization, train-test splitting, model training, cross-validation, and performance evaluation.

The experimental results show an average 5-Fold Cross Validation accuracy of 95.5% and a test accuracy of 100% on the synthetic dataset.

Overall, this project provided practical experience in developing and evaluating a Machine Learning classification model using Python and Scikit-learn.

---

## 13. Disclaimer

This project was developed for academic and educational purposes only.

The dataset is synthetic, and the model has not been clinically validated. Therefore, its predictions should not be used as a substitute for professional medical diagnosis or treatment.
