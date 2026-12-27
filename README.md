# House Price Prediction with PyTorch and MLflow

Predicts the median house value of California districts (California Housing, 20,640 rows, 8 features).

## Run
    pip install -r requirements.txt
    python train.py
    python predict.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Then open http://127.0.0.1:5000

## Files
- train.py: data, model, tuning, tracking, test score
- predict.py: loads the logged model and predicts

## Results
- Tuning: 15 Optuna runs, 40 epochs each
- Ranges: lr 0.0001 to 0.01, batch size 32/64/128,
  hidden size 32/64/128, dropout 0 to 0.3
- Best learning rate: 0.00449
- Best batch size: 128
- Best hidden size: 128
- Best dropout: 0.008
- Test RMSE: 0.495 (about $49,500)

## Web page
Run python app.py, then open http://127.0.0.1:8000