import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import os
import joblib

def engineer_features(df):
    """
    Create novel features for investment prediction
    """
    print("Engineering new features...")
    
    # === CRITICAL: Handle ALL NaNs properly before any calculation ===
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    
    # Fill any remaining non-numeric NaNs (just in case)
    df = df.fillna(0)
    
    # 1. Location Appeal Score
    df['Location_Appeal_Score'] = (
        df['Nearby_Schools'] * 0.40 +
        df['Nearby_Hospitals'] * 0.30 +
        df['Public_Transport_Accessibility'] * 0.30
    )
    
    # 2. Property Quality Score
    df['Amenities_Count'] = df['Amenities'].astype(str).str.count(',') + 1
    df['Property_Quality_Score'] = (
        df['Amenities_Count'] * 0.35 +
        df['Parking_Space'] * 0.25 +
        (1 - df['Age_of_Property'] / df['Age_of_Property'].max()) * 0.25 +
        df['Security'] * 0.15
    )
    
    # 3. Appreciation Rate
    base_rate = 0.085
    df['Appreciation_Rate'] = base_rate + \
        (df['Location_Appeal_Score'] * 0.025) + \
        (df['Property_Quality_Score'] * 0.035) - \
        (df['Age_of_Property'] * 0.001)
    
    df['Appreciation_Rate'] = df['Appreciation_Rate'].clip(0.04, 0.18)
    
    # 4. Future Price after 5 Years (Regression Target)
    df['Future_Price_5Yrs'] = df['Price_in_Lakhs'] * ((1 + df['Appreciation_Rate']) ** 5)
    
    # 5. Good Investment Label (Classification Target)
    city_median = df.groupby('City')['Price_per_SqFt'].transform('median')
    df['Good_Investment'] = (
        (df['Price_per_SqFt'] < city_median * 0.88) & 
        (df['Appreciation_Rate'] > 0.105) & 
        (df['Property_Quality_Score'] > df['Property_Quality_Score'].quantile(0.55))
    ).astype(int)
    
    print(f"✅ Good Investment distribution:\n{df['Good_Investment'].value_counts()}")
    
    # 6. Property Cluster (for similar properties)
    cluster_features = df[['Size_in_SqFt', 'Price_per_SqFt', 'Location_Appeal_Score', 'Property_Quality_Score']].copy()
    
    # Final safety check - fill any leftover NaNs
    cluster_features = cluster_features.fillna(cluster_features.median())
    
    print(f"NaNs in cluster_features before KMeans: {cluster_features.isnull().sum().sum()}")
    
    kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
    df['Property_Cluster'] = kmeans.fit_predict(cluster_features)
    
    # Save KMeans model
    os.makedirs('../models', exist_ok=True)
    joblib.dump(kmeans, '../models/kmeans_model.pkl')
    
    print("✅ Feature Engineering completed successfully!")
    return df


# Test this file
if __name__ == "__main__":
    from preprocess import load_and_preprocess
    df, scaler, encoders = load_and_preprocess()
    if df is not None:
        df = engineer_features(df)
        print("\n✅ Sample of engineered features:")
        new_cols = ['Location_Appeal_Score', 'Property_Quality_Score', 'Appreciation_Rate', 
                   'Future_Price_5Yrs', 'Good_Investment', 'Property_Cluster']
        print(df[new_cols].head())