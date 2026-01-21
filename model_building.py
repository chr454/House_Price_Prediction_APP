import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import  StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# 1. Load the Real Dataset
print("Downloading dataset from GitHub...")
df = pd.read_csv('train.csv')

# 2. Separate Features and Target

features = [
  'OverallQual',  # Rates the overall material and finish (1-10)
  'GrLivArea',    # Above grade (ground) living area square feet
  'YearBuilt',    # Original construction date
  'TotalBsmtSF',  # Total square feet of basement area
  'FullBath',     # Full bathrooms above grade
  'GarageCars'    # Size of garage in car capacity
    
]

target = 'SalePrice'

X = df[features].fillna(df[features].median())
y = df[target]

#Split dataset

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Create the Full Pipeline (Preprocessor + Model)
model_pipeline = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('regressor', LinearRegression())
])


# 7. Train the Pipeline
print("Training the pipeline (preprocessing + model)...")
model_pipeline.fit(X_train, y_train)

# 8. Evaluate
print("Evaluating...")
predictions = model_pipeline.predict(X_test)
r2 = r2_score(y_test, predictions)
mse = mean_squared_error(y_test, predictions)

print(f"Model Training Complete!")
print(f"R2 Score: {r2:.4f}")
print(f"Mean Squared Error: {mse:.4f}")

# 9. Save the Pipeline
# We only need to save one file now. It contains everything.
joblib.dump(model_pipeline, 'model/house_price_model.pkl')
print("File 'model.pkl' saved successfully.")
joblib.dump(features, 'model/model_features.pkl')