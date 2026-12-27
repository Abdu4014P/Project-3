"""Web page for the house price model. Run train.py first."""
import joblib
import mlflow
import mlflow.pytorch
import torch
from flask import Flask, render_template, request, send_file

mlflow.set_tracking_uri("sqlite:///mlflow.db")
with open("model_uri.txt") as f:
    model = mlflow.pytorch.load_model(f.read())  # model logged in MLflow
model.eval()
scaler = joblib.load("scaler.joblib")

# newest finished training run, for the numbers shown on the page
run = mlflow.search_runs(experiment_names=["house_price_prediction"],
                         filter_string="metrics.test_rmse > 0",
                         order_by=["start_time DESC"], max_results=1).iloc[0]

# name, label, example value (same order as the dataset)
FIELDS = [("MedInc", "Median income (in $10,000s)", 3.5),
          ("HouseAge", "Median house age (years)", 29),
          ("AveRooms", "Average rooms per household", 5.2),
          ("AveBedrms", "Average bedrooms per household", 1.05),
          ("Population", "District population", 1166),
          ("AveOccup", "Average people per household", 2.8),
          ("Latitude", "Latitude", 34.26),
          ("Longitude", "Longitude", -118.49)]

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():
    values = {name: example for name, _, example in FIELDS}
    price = None
    if request.method == "POST":
        values = {name: float(request.form[name]) for name, _, _ in FIELDS}
        row = scaler.transform([list(values.values())])
        with torch.no_grad():
            price = model(torch.tensor(row, dtype=torch.float32)).item() * 100000
    return render_template("index.html", fields=FIELDS, values=values, price=price,
                           rmse=run["metrics.test_rmse"] * 100000,
                           best={k: run[f"params.best_{k}"] for k in ["lr", "batch_size", "hidden", "dropout"]})


@app.route("/loss_curves.png")
def loss_curves():
    return send_file("loss_curves.png")


if __name__ == "__main__":
    app.run(port=8000)
