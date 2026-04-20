import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os
import joblib

def load_and_preprocess(data_path='data/india_housing_prices.csv'):
    """
    Load and preprocess the real estate dataset
    """
    print("Loading dataset...")
    
    if not os.path.exists(data_path):
        print(f"❌ ERROR: Dataset not found at {data_path}")
        print("Please ensure 'india_housing_prices.csv' is inside the 'data' folder.")
        return None, None, None
    
    df = pd.read_csv(data_path)
    print(f"✅ Original shape: {df.shape}")
    
    # 1. Remove duplicates
    df.drop_duplicates(inplace=True)
    
    # 2. Handle missing values
    df['Nearby_Schools'].fillna(df['Nearby_Schools'].median(), inplace=True)
    df['Nearby_Hospitals'].fillna(df['Nearby_Hospitals'].median(), inplace=True)
    if 'Public_Transport_Accessibility' in df.columns:
        df['Public_Transport_Accessibility'].fillna('Medium', inplace=True)
    
    # 3. Convert columns that should be numeric but may have strings
    numeric_fix_cols = ['Nearby_Schools', 'Nearby_Hospitals', 'Parking_Space', 'Floor_No', 'Total_Floors']
    for col in numeric_fix_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col].fillna(df[col].median(), inplace=True)
    
    # 4. Remove outliers in Price_per_SqFt
    if 'Price_per_SqFt' in df.columns:
        Q1 = df['Price_per_SqFt'].quantile(0.25)
        Q3 = df['Price_per_SqFt'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df = df[(df['Price_per_SqFt'] >= lower_bound) & (df['Price_per_SqFt'] <= upper_bound)]
    
    print(f"✅ Shape after cleaning: {df.shape}")
    
    # 5. Encode categorical columns
    categorical_cols = ['State', 'City', 'Locality', 'Property_Type', 'Furnished_Status', 
                       'Security', 'Facing', 'Owner_Type', 'Availability_Status', 
                       'Public_Transport_Accessibility']
    
    label_encoders = {}
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
    
    # 6. Scale only truly numerical columns
    numerical_cols = ['Size_in_SqFt', 'BHK', 'Floor_No', 'Total_Floors', 'Age_of_Property',
                     'Nearby_Schools', 'Nearby_Hospitals', 'Parking_Space']
    
    # Ensure all numerical columns are float
    for col in numerical_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col].fillna(df[col].median(), inplace=True)
    
    scaler = StandardScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    # Save artifacts
    os.makedirs('models', exist_ok=True)
    joblib.dump(label_encoders, 'models/label_encoders.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    print("✅ Preprocessing completed successfully!")
    return df, scaler, label_encoders

# Test this file
if __name__ == "__main__":
    df, scaler, encoders = load_and_preprocess()
    if df is not None:
        print("\n✅ First 5 rows of processed data:")
        print(df.head())
        print("\nColumns:", df.columns.tolist())