from fastapi import FastAPI, Request
import pickle
import numpy as np
import os

# Load model
model_path = 'models/svr_model.pkl'
with open(model_path, 'rb') as f:
    model = pickle.load(f)
    
# initialize FastAPI app
app = FastAPI()

@app.post('/predict/')
async def predict(request: Request):
    try:
        data = await request.json()
        features = np.array([[data['Volume'], data['Open'], data['High'], data['Low']]])
        prediction = model.predict(features)
        return {'predicted_close_price': prediction[0]}
    except Exception as e:
        return {'error': str(e)}
    
@app.get('/')
def root():
    return {"message": "Welcome to the Stock Price Prediction API. Use the /predict/ endpoint to get predictions."}