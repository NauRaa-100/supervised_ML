# supervised_ML
# Machine Learning Practice – Supervised Learning

This repository contains my practice exercises and projects while learning **Machine Learning** fundamentals, with a focus on **Supervised Learning**.  
The work covers **Regression** and **Classification** tasks, includes evaluation metrics, and demonstrates hands-on examples using **Python (scikit-learn, pandas, numpy)**.

---

##  Topics Covered

### 1. Machine Learning Basics
- Introduction to **Supervised vs. Unsupervised Learning**.
- Training vs. Testing split (`train_test_split`).
- Difference between **Regression** (predicting continuous values) and **Classification** (predicting discrete labels).
- Evaluation metrics:  
  - Regression → `MSE`, `MAE`, `R² score`.  
  - Classification → `Accuracy`, `Confusion Matrix`, `Precision`, `Recall`.

---

### 2. Supervised Learning – Regression

#### 🔹 Simple Linear Regression
- Predict house prices based on size.  
- Implemented **LinearRegression** model.  
- Evaluated using **MSE & R²**.  

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

model = LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R²:", r2_score(y_test, y_pred))
```
Multiple Linear Regression (Cars Example)

Features: age, mileage

Target: price

Predicted the price of a car given age and mileage.

Evaluation: MAE, R².

### 3. Supervised Learning – Classification
 Logistic Regression (Loan Approval)

Dataset: income, loan_amount, approved.

Built a LogisticRegression classifier.

Predict loan approval probability for new applicants.

 Decision Tree (University Admission)

Features: GPA, test_score

Target: admitted (0/1)

Evaluation: Accuracy, Confusion Matrix.

Used train_test_split(..., stratify=y) to balance classes.

 KNN / Logistic Regression (Medical Example)

Features: age, blood_pressure, cholesterol

Target: disease (0/1)

Checked probability of disease using .predict_proba().

### 4. Key Learnings

Always check if the target variable is continuous → use Regression.

If target is categorical (0/1, classes) → use Classification.

stratify=y helps balance imbalanced datasets during splitting.

Use correct evaluation metric:

Regression → error metrics (MAE, MSE, R²).

Classification → accuracy and classification reports.

predict_proba() is useful when probabilities are needed instead of just labels.

 Tools & Libraries

Python 3

Pandas – data handling

NumPy – numerical operations

Scikit-learn – models & metrics
