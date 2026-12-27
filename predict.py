"""Load the model logged in MLflow and predict a few test houses."""
import mlflow
import mlflow.pytorch
import torch

from train import load_data

mlflow.set_tracking_uri("sqlite:///mlflow.db")
with open("model_uri.txt") as f:
    model = mlflow.pytorch.load_model(f.read())
model.eval()

_, _, test_data = load_data()
X, y = test_data[:5]
with torch.no_grad():
    predictions = model(X)

for predicted, actual in zip(predictions, y):
    print(f"Predicted: ${predicted.item() * 100000:,.0f}   Actual: ${actual.item() * 100000:,.0f}")
