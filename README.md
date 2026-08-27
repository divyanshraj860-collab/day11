# Day 11 — Building Your First ML Pipeline

## Titanic Survival Prediction

This project is part of **Day 11 of my Data Science learning journey**, where I built my first complete Machine Learning pipeline using the **Titanic dataset**.

The main goal of this project was to understand how a Machine Learning model works from beginning to end — starting with preparing the data, splitting it into training and testing sets, training a model, generating predictions, and finally evaluating how well the model performed.

---

## Project Objective

The objective of this project is to predict whether a Titanic passenger survived or not based on information such as:

* Passenger class
* Gender
* Age
* Number of siblings/spouses
* Number of parents/children
* Ticket fare
* Port of embarkation

The target variable is:

* `0` → Did not survive
* `1` → Survived

This makes the problem a **binary classification problem**.

---

## Dataset

The dataset used in this project is the **Titanic dataset from Kaggle**.

The training dataset contains **891 passenger records** and 12 columns.

Important columns include:

```text
PassengerId
Survived
Pclass
Name
Sex
Age
SibSp
Parch
Ticket
Fare
Cabin
Embarked
```

The `Survived` column is used as the target variable.

---

## Machine Learning Pipeline

The project follows this basic Machine Learning workflow:

```text
Dataset
   ↓
Data Exploration
   ↓
Data Cleaning
   ↓
Feature Selection
   ↓
Encoding
   ↓
Train-Test Split
   ↓
Model Selection
   ↓
Model Training
   ↓
Prediction
   ↓
Model Evaluation
```

---

## 1. Data Exploration

First, the dataset was loaded using Pandas.

```python
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")
```

The dataset was then explored using functions such as:

```python
head()
info()
describe()
isnull().sum()
```

This helped understand the structure of the dataset, the data types, statistical information, and missing values.

---

## 2. Feature Selection

For the baseline model, the following features were selected:

```text
Pclass
Sex
Age
SibSp
Parch
Fare
Embarked
```

Some columns were not used in the baseline model:

* `PassengerId` — only an identifier
* `Name` — requires additional feature engineering
* `Ticket` — difficult to use directly
* `Cabin` — contains a large number of missing values

The target variable is:

```text
Survived
```

---

## 3. Handling Missing Values

The dataset contains missing values, especially in the `Age` and `Embarked` columns.

For `Age`, missing values were replaced with the median age:

```python
X["Age"] = X["Age"].fillna(X["Age"].median())
```

For `Embarked`, missing values were replaced with the most common value:

```python
X["Embarked"] = X["Embarked"].fillna(X["Embarked"].mode()[0])
```

This prevents missing values from causing problems during model training.

---

## 4. Encoding Categorical Features

Machine Learning models require numerical input.

The `Sex` and `Embarked` columns contain categorical values, so they were converted into numerical features using one-hot encoding:

```python
X = pd.get_dummies(
    X,
    columns=["Sex", "Embarked"],
    drop_first=True
)
```

This converts categorical information into numerical columns that the model can understand.

---

## 5. Train-Test Split

The dataset was divided into training and testing data.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The split uses:

* **80% data for training**
* **20% data for testing**

The training data is used to teach the model, while the testing data is used to evaluate its performance on unseen data.

`random_state=42` ensures that the same split can be reproduced.

`stratify=y` helps maintain a similar distribution of the target classes in both sets.

---

## 6. Baseline ML Algorithm

For the first Machine Learning model, **Logistic Regression** was selected.

```python
model = LogisticRegression(max_iter=1000)
```

Logistic Regression was chosen because the task is a **binary classification problem**.

The model predicts one of two possible outcomes:

```text
0 → Did not survive
1 → Survived
```

It is also a simple and interpretable model, making it a good baseline for the first ML pipeline.

---

## 7. Model Training

The model was trained using the training data:

```python
model.fit(X_train, y_train)
```

During this step, the model learns relationships between the passenger features and their survival outcomes.

---

## 8. Generating Predictions

After training, the model was used to predict the outcomes of the unseen test portion of the dataset:

```python
y_pred = model.predict(X_test)
```

The predictions contain either:

```text
0 → Did not survive
1 → Survived
```

These predictions were then compared with the actual values from `y_test`.

---

## 9. Model Evaluation

The model was evaluated using several metrics.

### Accuracy

Accuracy measures the percentage of predictions that were correct.

```python
accuracy_score(y_test, y_pred)
```

### Precision

Precision tells us how many passengers predicted as survivors actually survived.

### Recall

Recall tells us how many of the actual survivors were correctly identified by the model.

### F1-Score

The F1-score combines precision and recall into a single metric and is useful when we want to consider both.

The classification report was generated using:

```python
classification_report(y_test, y_pred)
```

---

## 10. Confusion Matrix

A confusion matrix was also used to analyze the predictions:

```python
confusion_matrix(y_test, y_pred)
```

It helps identify:

* Correctly predicted survivors
* Correctly predicted non-survivors
* Survivors incorrectly predicted as non-survivors
* Non-survivors incorrectly predicted as survivors

This provides more detail than accuracy alone.

---

## 11. Prediction Output

The actual and predicted values were stored together:

```python
prediction_output = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})
```

The predictions were then exported to:

```text
prediction_outputs.csv
```

This file allows the prediction results to be reviewed separately from the notebook.

---

## Results

The Logistic Regression model was evaluated on the 20% test portion of the training dataset.

The main evaluation metrics include:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

The exact results are available in the notebook output.

---

## Key Learnings

Through this project, I learned how to build a basic Machine Learning pipeline from start to finish.

The main concepts I practiced were:

1. Loading and exploring a dataset
2. Identifying missing values
3. Selecting useful features
4. Handling missing data
5. Encoding categorical variables
6. Splitting data into training and testing sets
7. Selecting a baseline Machine Learning algorithm
8. Training a classification model
9. Generating predictions
10. Evaluating prediction quality
11. Saving prediction results

---

## Conclusion

This project provided practical experience with the complete Machine Learning workflow.

Logistic Regression was used as the baseline model to predict Titanic passenger survival. The model was trained on a portion of the dataset and evaluated on unseen data using multiple evaluation metrics.

This baseline provides a starting point for future improvements. Performance could potentially be improved through better feature engineering, trying different Machine Learning algorithms, hyperparameter tuning, and more detailed data analysis.

## Overall, this project helped me understand how raw data can be transformed into a working Machine Learning model and how the model's predictions can be evaluated.

## Project Files

```text
day11abtalks/
│
├── day11.ipynb
├──  prediction_outputs.csv

```

---

## Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Jupyter Notebook**
* **Git & GitHub**

---

## Day 11 Outcome

**Built my first complete Machine Learning pipeline — from data preparation to model evaluation and prediction output.**

