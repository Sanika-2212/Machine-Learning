# Machine Learning with Python

A structured collection of Python programs and machine learning projects covering fundamental concepts, algorithms, data analysis, and practical case studies.

This repository documents my learning journey in **Machine Learning, Data Analysis, and Python programming** through hands-on implementations.

## Repository Structure

| Folder | Topics Covered |
|---|---|
| `01_Python_Data_Analysis` | Pandas, NumPy, Matplotlib and data analysis |
| `02_Regression` | Simple, Multiple and Linear Regression |
| `03_Classification` | Decision Trees, Logistic Regression and Classification |
| `04_KNN_Projects` | K-Nearest Neighbors and Wine Prediction |
| `05_Clustering` | K-Means Clustering |
| `06_Ensemble_Learning` | Bagging, Boosting, Random Forest and Voting |
| `07_End_to_End_Case_Studies` | Iris data analysis, Iris classification and Titanic prediction |
| `08_Model_Deployment` | Loading and using trained machine learning models |

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Datasets

This repository includes the following datasets:

- Iris
- Titanic
- Breast Cancer
- California Housing
- Advertising
- Wine
- Mall Customers

The CSV files are included in the repository root directory.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Sanika-2212/Machine-Learning.git
```

### 2. Navigate to the project directory

```bash
cd Machine-Learning
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run a Python program

Run scripts from the repository root directory so that relative dataset paths resolve correctly.

```bash
python 01_Python_Data_Analysis/PandasSeries1.py
```

You can replace the script path with any other program you want to explore.

## Model Training and Deployment

For the Titanic prediction project:

1. Run `07_End_to_End_Case_Studies/Titanic_Logistic_Regression/TitanicLogistic6.py` to train the model and generate `MarvellousTitanic.pkl`.
2. Run `08_Model_Deployment/ModelLoadTitanic.py` to load the trained model and make predictions.

The generated model file is excluded from Git using `.gitignore`.

## Purpose

The goal of this repository is to develop practical knowledge of machine learning algorithms, understand their implementation, and gain hands-on experience working with real-world datasets.

---

**Author:** Sanika Misal

**GitHub:** [Sanika-2212](https://github.com/Sanika-2212)
