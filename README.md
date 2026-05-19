#  KNN Classification - Income Prediction App

##  Overview
This project is a Machine Learning web application built using **K-Nearest Neighbors (KNN) Classification** and **Streamlit**.  
It predicts whether a person belongs to a **Low, Medium, or High income group** based on features like age, income, loan amount, credit score, city, and employment type.


##  Dataset
**File used:** `knn_regression_dataset.csv`

### Features:
- Age  
- Income  
- Loan Amount  
- Credit Score  
- City  
- Employment Type  

### Target:
- 0 → Low Income Group  
- 1 → Medium Income Group  
- 2 → High Income Group  


##  Machine Learning Model
- Algorithm: **K-Nearest Neighbors (KNN) Classifier**
- Preprocessing:
  - Missing value handling
  - One-hot encoding
  - Feature scaling (StandardScaler)
- Model is trained inside the Streamlit app (no external model file)


##  Features
-  Date of Birth input (auto age calculation)
-  Income input
-  Loan amount input
-  Credit score input
-  City selection
-  Employment type selection
-  Real-time prediction
-  Clean and interactive UI


##  Tech Stack
- Python  
- Streamlit  
- Pandas  
- NumPy 
- Scikit-learn   
