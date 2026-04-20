import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, mean_squared_error, r2_score
import joblib
import os

def train_models(df):
    """
    Train Classification and Regression models with fixed paths
    """
    print("Starting model training...")
    
    # Feature columns
    feature_cols = ['BHK', 'Size_in_SqFt', 'Floor_No', 'Total_Floors', 'Age_of_Property',
                    'Nearby_Schools', 'Nearby_Hospitals', 'Parking_Space',
                    'Location_Appeal_Score', 'Property_Quality_Score',
                    'State', 'City', 'Property_Type', 'Furnished_Status', 
                    'Security', 'Public_Transport_Accessibility']
    
    X = df[feature_cols]
    y_class = df['Good_Investment']
    y_reg = df['Future_Price_5Yrs']
    
    # Train-test split
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_class, test_size=0.2, random_state=42, stratify=y_class
    )
    
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )
    
    # Classification Model
    print("\nTraining Classification Model (XGBoost)...")
    model_class = xgb.XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=42
    )
    model_class.fit(X_train_c, y_train_c)
    
    y_pred_c = model_class.predict(X_test_c)
    acc = accuracy_score(y_test_c, y_pred_c)
    f1 = f1_score(y_test_c, y_pred_c)
    
    print(f"✅ Classification Accuracy: {acc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Regression Model
    print("\nTraining Regression Model (XGBoost)...")
    model_reg = xgb.XGBRegressor(
        n_estimators=400, max_depth=10, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.8, random_state=42
    )
    model_reg.fit(X_train_r, y_train_r)
    
    y_pred_r = model_reg.predict(X_test_r)
    rmse = np.sqrt(mean_squared_error(y_test_r, y_pred_r))
    r2 = r2_score(y_test_r, y_pred_r)
    
    print(f"✅ Regression RMSE: {rmse:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # === FIXED SAVING PATH ===
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    joblib.dump(model_class, os.path.join(models_dir, 'classification_model.pkl'))
    joblib.dump(model_reg, os.path.join(models_dir, 'regression_model.pkl'))
    
    print(f"\n✅ Models saved successfully in ./{models_dir}/ folder!")
    print("Files saved:")
    print("   - classification_model.pkl")
    print("   - regression_model.pkl")
    
    return model_class, model_reg


# Run training
if __name__ == "__main__":
    from preprocess import load_and_preprocess
    from feature_engineering import engineer_features
    
    print("=== Starting Full Training Pipeline ===")
    df, _, _ = load_and_preprocess()
    if df is not None:
        df = engineer_features(df)
        train_models(df)