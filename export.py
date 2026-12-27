import base64
import json
import joblib
import torch

saved = torch.load("best_model.pt", weights_only=True)
scaler = joblib.load("scaler.joblib")
weights = saved["weights"]

layers = []
for i in (0, 3, 6):
    layers.append({
        "w": weights[f"layers.{i}.weight"].tolist(),
        "b": weights[f"layers.{i}.bias"].tolist(),
    })

model_data = {
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "layers": layers,
}

with open("loss_curves.png", "rb") as f:
    chart_base64 = base64.b64encode(f.read()).decode("utf-8")

FIELDS = [
    ("Median income (in $10,000s)", 3.5),
    ("Median house age (years)", 29),
    ("Average rooms per household", 5.2),
    ("Average bedrooms per household", 1.05),
    ("District population", 1166),
    ("Average people per household", 2.8),
    ("Latitude", 34.26),
    ("Longitude", -118.49),
]

inputs_html = ""
for label, default_value in FIELDS:
    inputs_html += f'<label>{label}<input type="number" step="any" value="{default_value}" required></label>\n'

html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>California House Price Predictor</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }
  main { max-width: 760px; margin: auto; }
  .card { background: #1e293b; border-radius: 12px; padding: 20px; margin-bottom: 16px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
  input { width: 100%; box-sizing: border-box; margin-top: 4px; padding: 9px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #fff; }
  button { margin-top: 16px; padding: 11px 24px; border: 0; border-radius: 8px; background: #38bdf8; font-weight: 700; cursor: pointer; }
  #price { font-size: 32px; font-weight: 700; color: #4ade80; }
  img { max-width: 100%; border-radius: 8px; }
</style>
</head>
<body>
<main>
  <p>Project 3 · PyTorch + MLflow</p>
  <h1>California House Price Predictor</h1>

  <form class="card">
    <div class="grid">
__INPUTS__
    </div>
    <button type="submit">Predict Price</button>
    <p>Estimated district median value (1990 prices)</p>
    <div id="price">-</div>
  </form>

  <div class="card">
    <h2>Loss curves of the best run</h2>
    <img alt="Loss curves" src="data:image/png;base64,__CHART__">
  </div>
</main>

<script>
const MODEL = __MODEL__;

function predict(values) {
  let x = [];
  for (let i = 0; i < values.length; i++) {
    x.push((values[i] - MODEL.mean[i]) / MODEL.scale[i]);
  }

  for (let n = 0; n < MODEL.layers.length; n++) {
    const layer = MODEL.layers[n];
    const nextX = [];
    for (let j = 0; j < layer.w.length; j++) {
      let sum = layer.b[j];
      for (let i = 0; i < x.length; i++) {
        sum += layer.w[j][i] * x[i];
      }
      if (n < 2) {
        sum = Math.max(0, sum);
      }
      nextX.push(sum);
    }
    x = nextX;
  }

  return x[0] * 100000;
}

document.querySelector("form").addEventListener("submit", function (event) {
  event.preventDefault();
  const inputs = document.querySelectorAll("input");
  const values = Array.from(inputs).map(el => Number(el.value));
  const price = Math.round(predict(values));
  document.getElementById("price").textContent = "$" + price.toLocaleString("en-US");
});
</script>
</body>
</html>
"""

html = html.replace("__INPUTS__", inputs_html)
html = html.replace("__CHART__", chart_base64)
html = html.replace("__MODEL__", json.dumps(model_data))

with open("index.html", "w", encoding="utf-8") as f:
    f.write(html)

print("Created index.html")
