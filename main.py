from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import sqlite3
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.ensemble import HistGradientBoostingRegressor

app = FastAPI(title="House Price API")

def add_features(df):
    df = df.copy()
    df['RoomsPerHousehold'] = df['AveRooms'] / df['AveOccup']
    df['BedroomsRatio'] = df['AveBedrms'] / df['AveRooms']
    df['PopulationPerHousehold'] = df['Population'] / df['AveOccup']
    df['IncomePerRoom'] = df['MedInc'] / df['AveRooms']
    return df

def train_model():
    data = fetch_california_housing(as_frame=True)
    conn = sqlite3.connect(':memory:')
    data.frame.to_sql('housing_data', conn, index=False)
    df = pd.read_sql_query(
        "SELECT * FROM housing_data WHERE HouseAge > 5 AND AveRooms < 15", conn)
    X = df.drop('MedHouseVal', axis=1)
    y = df['MedHouseVal']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    pipeline = Pipeline([
        ('features', FunctionTransformer(add_features)),
        ('scaler', StandardScaler()),
        ('model', HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, max_depth=None, random_state=42))
    ])
    pipeline.fit(X_train, y_train)
    return pipeline

model = train_model()

class House(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

@app.get("/")
def home():
    return {"message": "House Price API is running"}

@app.post("/predict")
def predict(house: House):
    df = pd.DataFrame([house.dict()])
    price = model.predict(df)[0] * 100000
    return {"predicted_price": round(price, 2)}
