import streamlit as st
import requests

st.title('MSFT Stock Close Price Predictor')

st.write('Enter the stock features below:')

volume = st.number_input('Volume', min_value=0.0, format='%f')
open_price = st.number_input('Open Price', format='%f')
high_price = st.number_input('High Price', format='%f')
low_price = st.number_input('Low Price', format='%f')

if st.button('Predict Close Price'):
    payload = {
        'Volume': volume,
        'Open': open_price,
        'High': high_price,
        'Low': low_price
    }
    # FastAPI exposes POST /predict/ that expects JSON
    url = 'http://localhost:8000/predict/'
    try:
        response = requests.post(url, json=payload, timeout=10)
    except requests.RequestException as e:
        st.text(f'Error contacting API: {e}')
    else:
        if response.status_code == 200:
            try:
                result = response.json()
            except Exception:
                st.text('API returned non-JSON response')
            else:
                if 'predicted_close_price' in result:
                    st.text(f"Predicted Close Price: {result['predicted_close_price']}")
                else:
                    st.text(f"API error: {result.get('error', 'Unknown error')}")
        else:
            st.text(f'Failed to get prediction from API. Status: {response.status_code} (method may be not allowed)')
