import streamlit as st
import pandas as pd
import sqlite3
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.ensemble import HistGradientBoostingRegressor

def add_features(df):
    df = df.copy()
    df['RoomsPerHousehold'] = df['AveRooms'] / df['AveOccup']
    df['BedroomsRatio'] = df['AveBedrms'] / df['AveRooms']
    df['PopulationPerHousehold'] = df['Population'] / df['AveOccup']
    df['IncomePerRoom'] = df['MedInc'] / df['AveRooms']
    return df

@st.cache_resource
def train_model():
    data = fetch_california_housing(as_frame=True)
    conn = sqlite3.connect(':memory:')
    data.frame.to_sql('housing_data', conn, index=False)
    query = "SELECT * FROM housing_data WHERE HouseAge > 5 AND AveRooms < 15"
    df = pd.read_sql_query(query, conn)
    X = df.drop('MedHouseVal', axis=1)
    y = df['MedHouseVal']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline = Pipeline([
        ('features', FunctionTransformer(add_features)),
        ('scaler', StandardScaler()),
        ('model', HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_depth=None, random_state=42))
    ])
    pipeline.fit(X_train, y_train)
    return pipeline

model = train_model()

st.title("House Price Prediction")
st.write("Details enter cheyandi, price predict chestam")

med_inc = st.number_input("Median Income", value=5.0)
house_age = st.slider("House Age", 1, 52, 15)
ave_rooms = st.number_input("Average Rooms", value=6.0)
ave_bedrms = st.number_input("Average Bedrooms", value=1.0)
population = st.number_input("Population", value=1000)
ave_occup = st.number_input("Average Occupants", value=3.0)
latitude = st.number_input("Latitude", value=34.0)
longitude = st.number_input("Longitude", value=-118.0)

if st.button("Predict Price"):
    new_house = pd.DataFrame([{
        'MedInc': med_inc, 'HouseAge': house_age,
        'AveRooms': ave_rooms, 'AveBedrms': ave_bedrms,
        'Population': population, 'AveOccup': ave_occup,
        'Latitude': latitude, 'Longitude': longitude
    }])
    price = model.predict(new_house)[0] * 100000
    st.success(f"Predicted Price: ${price:,.0f}")
