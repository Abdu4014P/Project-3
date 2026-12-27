"""Project 3: House price prediction with PyTorch, Optuna and MLflow."""
import copy

import joblib
import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import optuna
import torch
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

N_TRIALS = 15   # number of Optuna runs
EPOCHS = 40     # passes over the training data in each run
SEED = 42       # same splits and starting weights every time


# 1. Data: 70% train, 15% validation, 15% test
def load_data():
    X, y = fetch_california_housing(return_X_y=True)  # y is in units of $100,000
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.30, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.50, random_state=SEED)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)  # fit on training data only
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    joblib.dump(scaler, "scaler.joblib")

    def to_dataset(features, target):
        return TensorDataset(torch.tensor(features, dtype=torch.float32),
                             torch.tensor(target, dtype=torch.float32).view(-1, 1))

    return to_dataset(X_train, y_train), to_dataset(X_val, y_val), to_dataset(X_test, y_test)


# 2. Model: 8 inputs -> hidden -> hidden -> 1 price
class HouseNet(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(8, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.layers(x)


# 3. Evaluation: average loss (MSE) without changing the model
def evaluate(model, loader):
    model.eval()                  # turns dropout off
    total = 0.0
    with torch.no_grad():         # no gradients needed
        for X, y in loader:
            total += nn.functional.mse_loss(model(X), y, reduction="sum").item()
    return total / len(loader.dataset)


# 4. One Optuna trial = one MLflow run
def objective(trial, train_data, val_data):
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "hidden": trial.suggest_categorical("hidden", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
    }
    torch.manual_seed(SEED)
    train_loader = DataLoader(train_data, batch_size=params["batch_size"], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=256)

    model = HouseNet(params["hidden"], params["dropout"])
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    best_loss, best_weights = float("inf"), None

    with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
        mlflow.log_params(params)
        for epoch in range(EPOCHS):
            model.train()
            total = 0.0
            for X, y in train_loader:
                optimizer.zero_grad()          # clear old gradients
                prediction = model(X)          # forward pass
                loss = loss_fn(prediction, y)  # how wrong are we?
                loss.backward()                # compute gradients
                optimizer.step()               # update weights
                total += loss.item() * len(X)

            train_loss = total / len(train_data)
            val_loss = evaluate(model, val_loader)
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)

            if val_loss < best_loss:           # keep the best epoch
                best_loss, best_weights = val_loss, copy.deepcopy(model.state_dict())
        mlflow.log_metric("best_val_loss", best_loss)

    # remember the best model across all trials
    if best_loss < trial.study.user_attrs.get("best_loss", float("inf")):
        trial.study.set_user_attr("best_loss", best_loss)
        torch.save({"weights": best_weights, "params": params}, "best_model.pt")
    return best_loss


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("house_price_prediction")
    train_data, val_data, test_data = load_data()

    with mlflow.start_run(run_name="optuna_search") as parent:
        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(lambda t: objective(t, train_data, val_data), n_trials=N_TRIALS)

        # 5. Test the best model (test data is used only here)
        saved = torch.load("best_model.pt")
        params = saved["params"]
        model = HouseNet(params["hidden"], params["dropout"])
        model.load_state_dict(saved["weights"])
        test_mse = evaluate(model, DataLoader(test_data, batch_size=256))
        test_rmse = test_mse ** 0.5

        mlflow.log_params({f"best_{k}": v for k, v in params.items()})
        mlflow.log_metrics({"test_mse": test_mse, "test_rmse": test_rmse})

        # 6. Loss curves of the best run
        best_run = mlflow.search_runs(
            filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
            order_by=["metrics.best_val_loss ASC"], max_results=1)
        client = mlflow.MlflowClient()
        for name in ["train_loss", "val_loss"]:
            history = client.get_metric_history(best_run.run_id[0], name)
            history.sort(key=lambda m: m.step)
            plt.plot([m.step for m in history], [m.value for m in history], label=name)
        plt.xlabel("epoch")
        plt.ylabel("MSE loss")
        plt.legend()
        plt.savefig("loss_curves.png")

        # 7. Log the plot, scaler and final model
        mlflow.log_artifact("loss_curves.png")
        mlflow.log_artifact("scaler.joblib")
        info = mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")
        with open("model_uri.txt", "w") as f:
            f.write(info.model_uri)

    print("\nBest settings:", params)
    print(f"Test RMSE: {test_rmse:.3f} (about ${test_rmse * 100000:,.0f})")


if __name__ == "__main__":
    main()
