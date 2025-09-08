import packages.data_save as dp
import packages.model_trainer as mt
import pickle

msft_hist = dp.save_data()
X, y = dp.train_test_split(msft_hist)
model = mt.run_model_training(X, y)

# save model
with open('models/svr_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model training complete and saved to 'models/svr_model.pkl'")
