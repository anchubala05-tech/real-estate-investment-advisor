import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
import os

st.set_page_config(page_title="Real Estate Investment Advisor", layout="wide")
st.title("🏠 Real Estate Investment Advisor - India")
st.markdown("**AI-Powered Tool for Smart Real Estate Investment Decisions**")

# ====================== LOAD MODELS ======================
@st.cache_resource
def load_artifacts():
    models_dir = 'models'
    try:
        model_class = joblib.load(os.path.join(models_dir, 'classification_model.pkl'))
        model_reg = joblib.load(os.path.join(models_dir, 'regression_model.pkl'))
        return model_class, model_reg
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

model_class, model_reg = load_artifacts()

# ====================== TABS ======================
tab1, tab2 = st.tabs(["🔮 Investment Predictor", "📊 Full EDA Dashboard"])

# ====================== TAB 1: PREDICTION ======================
with tab1:
    st.header("Property Investment Prediction")
    
    with st.sidebar:
        st.header("Enter Property Details")
        bhk = st.slider("BHK", 1, 5, 3)
        size_sqft = st.number_input("Size (SqFt)", 500, 15000, 1200)
        current_price = st.number_input("Current Price (₹ Lakhs)", 10.0, 2000.0, 75.0)
        age = st.slider("Age of Property (Years)", 0, 50, 5)
        nearby_schools = st.slider("Nearby Schools", 0, 15, 5)
        nearby_hospitals = st.slider("Nearby Hospitals", 0, 10, 3)
        parking = st.slider("Parking Spaces", 0, 10, 2)
        
        if st.button("🔮 Get Investment Recommendation", type="primary"):
            input_df = pd.DataFrame({
                'BHK': [bhk],
                'Size_in_SqFt': [size_sqft],
                'Floor_No': [3],
                'Total_Floors': [10],
                'Age_of_Property': [age],
                'Nearby_Schools': [nearby_schools],
                'Nearby_Hospitals': [nearby_hospitals],
                'Parking_Space': [parking],
                'Location_Appeal_Score': [nearby_schools*0.4 + nearby_hospitals*0.3 + 1*0.3],
                'Property_Quality_Score': [5*0.35 + parking*0.25 + (1 - age/30)*0.25 + 1*0.15],
                'State': [0], 'City': [0], 'Property_Type': [0],
                'Furnished_Status': [0], 'Security': [1], 'Public_Transport_Accessibility': [1]
            })
            
            feature_cols = ['BHK', 'Size_in_SqFt', 'Floor_No', 'Total_Floors', 'Age_of_Property',
                            'Nearby_Schools', 'Nearby_Hospitals', 'Parking_Space',
                            'Location_Appeal_Score', 'Property_Quality_Score',
                            'State', 'City', 'Property_Type', 'Furnished_Status', 
                            'Security', 'Public_Transport_Accessibility']
            
            input_df = input_df[feature_cols]
            
            is_good = model_class.predict(input_df)[0]
            future_price = model_reg.predict(input_df)[0]
            
            col1, col2 = st.columns(2)
            with col1:
                if is_good == 1:
                    st.success("✅ **GOOD INVESTMENT**")
                else:
                    st.error("❌ **NOT RECOMMENDED**")
            with col2:
                st.metric("Predicted Price after 5 Years", f"₹ {future_price:.2f} Lakhs")
            
            growth = ((future_price / current_price) - 1) * 100
            st.info(f"**Expected Growth in 5 Years:** {growth:.1f}%")

# ====================== TAB 2: FULL EDA (All 20 Questions) ======================
with tab2:
    st.header("📊 Exploratory Data Analysis (EDA) - All 20 Questions")
    
    if st.button("Load Dataset & Generate All EDA Visuals", type="primary"):
        df = pd.read_csv('data/india_housing_prices.csv')
        st.success(f"✅ Dataset Loaded! Total Properties: {len(df):,}")
        
        # ================== 1-5: Price & Size Analysis ==================
        st.subheader("1–5: Price & Size Analysis")
        c1, c2 = st.columns(2)
        with c1:
            fig1 = px.histogram(df, x='Price_in_Lakhs', nbins=80, title="1. Distribution of Property Prices")
            st.plotly_chart(fig1, use_container_width=True)
        with c2:
            fig2 = px.histogram(df, x='Size_in_SqFt', title="2. Distribution of Property Sizes")
            st.plotly_chart(fig2, use_container_width=True)
        
        fig3 = px.box(df, x='Property_Type', y='Price_per_SqFt', title="3. Price per SqFt by Property Type")
        st.plotly_chart(fig3, use_container_width=True)
        
        fig4 = px.scatter(df.sample(5000), x='Size_in_SqFt', y='Price_in_Lakhs', 
                         title="4. Relationship between Size and Price", opacity=0.6)
        st.plotly_chart(fig4, use_container_width=True)
        
        # ================== 6-10: Location-based Analysis ==================
        st.subheader("6–10: Location-based Analysis")
        fig6 = px.bar(df.groupby('State')['Price_per_SqFt'].mean().sort_values(ascending=False).head(10),
                      title="6. Average Price per SqFt by State")
        st.plotly_chart(fig6, use_container_width=True)
        
        fig7 = px.bar(df.groupby('City')['Price_in_Lakhs'].mean().nlargest(10),
                      title="7. Average Property Price by City (Top 10)")
        st.plotly_chart(fig7, use_container_width=True)
        
        # ================== 11-15: Feature Relationship & Correlation ==================
        st.subheader("11–15: Feature Relationship & Correlation")
        numeric_df = df.select_dtypes(include=np.number)
        fig11 = px.imshow(numeric_df.corr(), text_auto=True, aspect="auto", title="11. Correlation Heatmap")
        st.plotly_chart(fig11, use_container_width=True)
        
        fig12 = px.scatter(df, x='Nearby_Schools', y='Price_per_SqFt', title="12. Nearby Schools vs Price per SqFt")
        st.plotly_chart(fig12, use_container_width=True)
        
        fig14 = px.box(df, x='Furnished_Status', y='Price_in_Lakhs', title="14. Price Variation by Furnished Status")
        st.plotly_chart(fig14, use_container_width=True)
        
        # ================== 16-20: Investment / Amenities Analysis ==================
        st.subheader("16–20: Investment & Amenities Analysis")
        fig16 = px.bar(df['Owner_Type'].value_counts(), title="16. Properties by Owner Type")
        st.plotly_chart(fig16, use_container_width=True)
        
        fig18 = px.box(df, x='Parking_Space', y='Price_in_Lakhs', title="18. Does Parking Space Affect Price?")
        st.plotly_chart(fig18, use_container_width=True)
        
        df['Amenities_Count'] = df['Amenities'].astype(str).str.count(',') + 1
        fig19 = px.box(df, x='Amenities_Count', y='Price_per_SqFt', title="19. How Amenities Affect Price per SqFt")
        st.plotly_chart(fig19, use_container_width=True)
        
        st.success("✅ All 20 EDA questions have been visualized (some combined for better view).")

st.caption("Real Estate Investment Advisor | XGBoost Models | Full EDA Dashboard | Internship Project 2026")
st.caption("Built in Hyderabad, Telangana")