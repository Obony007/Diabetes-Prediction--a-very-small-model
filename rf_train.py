import numpy as np
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


# Dataset load korbo

df = pd. read_csv("diabetes.csv")

# Dataset er content dekhar jonno

print(df.head())

# Dataset er total number of rows and columns dekhar jonno
print("Shape of the Dataset:")
print(df.shape)

# Preprocessing Step 1:
# Missing values ke replace korbo Nan diye
cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols_with_zeros] = df[cols_with_zeros].replace(0, np.nan)

# Preprocessing Step 2:
# aro Missing values ache kina check korbo
print("Missing values in each column:")
print(df.isnull().sum())

# Preprocessing Step 3:
# Feature(X) and Target(y) define korbo. Here, X = All the health data, y = Outcome
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Preprocessing Step 4:
# Train_Test split korbo
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessing Step 5:
# Automatic Feature selection er jonno
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns

# Preprocessing Step 6:
# Numerical pipeline create korbo
numeric_transformer = Pipeline(steps=[
    # Preprocessing Step 7: Missing values ke Median diye fill korbo
    ('imputer', SimpleImputer(strategy='median')),
    # Preprocessing Step 8: Scaling korbo
    ('scaler', StandardScaler())
])

# Preprocessing Step 9:
# Numeric Pipeline ke Column e apply korbo
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features)
    ])

# Traing and Testing e preprocessed data ke fit korbo
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Final Processed Training Data Shape:")
print(X_train_processed.shape)



# ColumnTransformer use kore Preprocessor define korbo
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features)
    ])

# Final Pipeline create korbo
pipeline_structure = Pipeline(steps=[
    ('preprocessor', preprocessor)
])

print("Pipeline Created Successfully:")
print(pipeline_structure)


# Model initialize korbo
primary_model = RandomForestClassifier(n_estimators=100, random_state=42)

print("Primary Model Selected: Random Forest Classifier")


# Pipeline e preprocessor er shathe Model ke fit korbo
final_model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),   
    ('model', primary_model)          
])

# Training data diye Pipeline ke train korabo
final_model_pipeline.fit(X_train, y_train)
print("Model Training Completed")

# Trained Pipeline er details print korbo
print("Trained Pipeline Details:")
print(final_model_pipeline)


# 5-Fold Cross-Validation korbo
scores = cross_val_score(final_model_pipeline, X, y, cv=5)

print("Cross-Validation Results:")

#Individual result print korbo
print(f"Individual Scores: {scores}")

# Average calculate korbo
average_accuracy = scores.mean()
print(f"Average Accuracy: {average_accuracy * 100:.2f}%")

# Standard Deviation calculate korbo
standard_deviation = scores.std()
print(f"Standard Deviation: {standard_deviation:.4f}")


# kon kon parameter test korbo ta define kore dibo
param_grid = {
    # Number of trees in the forest
    'model__n_estimators': [50, 100, 150], 
    # Maximum depth of the trees
    'model__max_depth': [None, 10, 20], 
    # Minimum samples required to split a node        
    'model__min_samples_split': [2, 5]         
}

print("Parameters to be tested:")
print(param_grid)

# Grid Search initialize korbo
grid_search = GridSearchCV(final_model_pipeline, param_grid, cv=3, scoring='accuracy')

# Parameter er every combination try korbe
grid_search.fit(X_train, y_train)

# Search kore best result pabe and show korbe
print("Best Parameters Found:")
print(grid_search.best_params_)

print("Best Cross-Validation Accuracy Score:")
print(grid_search.best_score_)


# Best performing model ke select korlam (the "Best Estimator")
best_diabetes_model = grid_search.best_estimator_

print("Best-Performing Model Selected successfully")

# Final selected model er structure dispaly korbo
print("Final Model Structure:")

# Selected best estimator er details show korbo
print(best_diabetes_model)

# test set er prediction er jonno best model use korbo
y_pred = best_diabetes_model.predict(X_test)

# Accuracy calculate korbo
accuracy = accuracy_score(y_test, y_pred)
print(f"Final Test Accuracy: {accuracy * 100:.2f}%")

# Detailed Performance Report show korbo
print("Detailed Performance Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix generate korbo
cm = confusion_matrix(y_test, y_pred)

# Visual plot dekhabo
print("Confusion Matrix Visualization:")

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Diabetes', 'Diabetes'])
disp.plot(cmap=plt.cm.Purples)
plt.show()


model_filename = "diabetes_model.pkl"

# Pickle file save korar jonno
with open(model_filename, 'wb') as file:
    pickle.dump(best_diabetes_model, file)

print(f"Success! The model has been saved as: {model_filename}")