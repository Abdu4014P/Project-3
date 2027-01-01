# House Price Prediction with PyTorch and MLflow

Predicts the median house value of California districts (California Housing, 20,640 rows, 8 features).

## How to Run
    pip install -r requirements.txt
    Run all cells in project3.ipynb
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Then open http://127.0.0.1:5000

## Files
- project3.ipynb: data loading, splits, scaling, HouseNet model, Optuna tuning, MLflow tracking, test evaluation, loss curves, and live predictions
- california_housing.csv: dataset (20,640 rows, 8 features + MedHouseVal)
- index.html: static web app (open locally in a browser or deploy on Vercel)
- export.py: regenerates index.html from best_model.pt, scaler.joblib, and loss_curves.png

## Results
- Tuning: 15 Optuna runs, 40 epochs each
- Ranges: lr 0.0001 to 0.01, batch size 32/64/128,
  hidden size 32/64/128, dropout 0 to 0.3
- Best learning rate: 0.00449
- Best batch size: 128
- Best hidden size: 128
- Best dropout: 0.008
- Test RMSE: 0.495 (about $49,540)

## Web page
Open index.html directly in any browser (or deploy on Vercel).

