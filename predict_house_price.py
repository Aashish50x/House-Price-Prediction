import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'house_data.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'house_price_model.pkl')
METRICS_PATH = os.path.join(BASE_DIR, 'model_info.json')


def train_and_save_model():
    """Load housing data, preprocess features, compare models, and save the best pipeline."""
    # ---------------------------------------------------------
    # Step 1: Load the Data
    # ---------------------------------------------------------
    print("1. Loading Data...")
    try:
        df = pd.read_csv(DATA_PATH)
        print(f"Data loaded successfully! Number of records: {len(df)}")
    except FileNotFoundError:
        print(f"Error: '{DATA_PATH}' not found. Please run 'generate_data.py' first.")
        return

    # ---------------------------------------------------------
    # Step 2: Separate Features (X) and Target (y)
    # ---------------------------------------------------------
    print("\n2. Separating Features and Target...")
    X = df.drop('Price', axis=1)
    y = df['Price']

    numeric_features = ['BHK', 'Size_sqft', 'Floors', 'Bathrooms', 'Age_years']
    categorical_features = ['City', 'Furnishing', 'Property_Type', 'Parking']
    missing_count = int(X.isna().sum().sum())

    # ---------------------------------------------------------
    # Step 3: Clean and Preprocess the Data
    # ---------------------------------------------------------
    print("3. Preprocessing Data (Handling Missing Values and Encoding)...")
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ]
    )

    # ---------------------------------------------------------
    # Step 4: Split the Data into Training and Testing Sets
    # ---------------------------------------------------------
    print("\n4. Splitting Data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training data size: {len(X_train)} records")
    print(f"Testing data size: {len(X_test)} records")

    # ---------------------------------------------------------
    # Step 5: Train and Tune Machine Learning Models
    # ---------------------------------------------------------
    print("\n5. Training and Evaluating Models...")
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=16, min_samples_leaf=4, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=20,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=42,
        ),
    }

    best_model_name = ""
    best_model_score = -float('inf')
    best_metrics = {}
    best_pipeline = None

    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model),
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        print(f"--- {name} ---")
        print(f"Mean Absolute Error (MAE): ₹{mae:,.2f}")
        print(f"Root Mean Squared Error (RMSE): ₹{rmse:,.2f}")
        print(f"R-squared: {r2:.4f}\n")

        if r2 > best_model_score:
            best_model_score = r2
            best_model_name = name
            best_pipeline = pipeline
            best_metrics = {
                'best_model': name,
                'r2_score': round(float(r2), 4),
                'mae': round(float(mae), 2),
                'rmse': round(float(rmse), 2),
                'records': int(len(df)),
                'missing_values_handled': missing_count,
            }

    print(f"-> The best model is **{best_model_name}** with an R-squared of {best_model_score:.4f}.")

    # ---------------------------------------------------------
    # Step 6: Make a Sample Prediction
    # ---------------------------------------------------------
    print(f"\n6. Making a Prediction using the Best Model ({best_model_name})...")
    sample_house = pd.DataFrame([{
        'BHK': 3,
        'City': 'Bangalore',
        'Size_sqft': 1500,
        'Floors': 5,
        'Bathrooms': 2,
        'Furnishing': 'Semi-furnished',
        'Property_Type': 'Apartment',
        'Age_years': 5,
        'Parking': 'Yes',
    }])

    print("Sample Input House:")
    print(sample_house.to_string(index=False))

    predicted_price = best_pipeline.predict(sample_house)[0]
    print(f"\nPredicted House Price: ₹{predicted_price:,.2f}")

    # Save the trained pipeline (compressed for fast loading & smaller footprint)
    print("\nSaving the best model to 'house_price_model.pkl'...")
    joblib.dump(best_pipeline, MODEL_PATH, compress=3)
    with open(METRICS_PATH, 'w', encoding='utf-8') as f:
        json.dump(best_metrics, f, indent=2)
    print("Model and metrics saved successfully!")


if __name__ == "__main__":
    train_and_save_model()
