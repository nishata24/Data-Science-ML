import yfinance as yf
import pandas as pd
import os

# save data to json file
Data_path = 'data/msft_data.json'
def save_data(Data_path=Data_path):
    if os.path.exists(Data_path):
        with open(Data_path, 'r') as f:
            msft_hist = pd.read_json(f)
    else:
        msft = yf.Ticker("MSFT")
        msft_hist = msft.history(period="max")
        msft_hist.to_json(Data_path)
        msft_hist = pd.read_json(Data_path)
    return msft_hist

# train/test split
def train_test_split(msft_hist):
    X = msft_hist.iloc[:-100]
    y = msft_hist.iloc[-100:]
    return X, y