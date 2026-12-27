"""Build public/index.html: an online copy of the trained model (run after train.py)."""
import base64
import json
import os

import joblib
import torch

saved = torch.load("best_model.pt")
scaler = joblib.load("scaler.joblib")
w = saved["weights"]
model = {
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    # the three Linear layers of HouseNet
    "layers": [{"w": w[f"layers.{i}.weight"].tolist(), "b": w[f"layers.{i}.bias"].tolist()}
               for i in (0, 3, 6)],
}
with open("loss_curves.png", "rb") as f:
    chart = base64.b64encode(f.read()).decode()

fields = [("Median income (in $10,000s)", 3.5), ("Median house age (years)", 29),
          ("Average rooms per household", 5.2), ("Average bedrooms per household", 1.05),
          ("District population", 1166), ("Average people per household", 2.8),
          ("Latitude", 34.26), ("Longitude", -118.49)]
inputs = "".join(f'<label>{n}<input type="number" step="any" value="{v}" required></label>'
                 for n, v in fields)

page = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>California House Price Predictor</title>
<style>
body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:20px}
main{max-width:760px;margin:auto}
.card{background:#1e293b;border-radius:12px;padding:20px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
input{width:100%;box-sizing:border-box;margin-top:4px;padding:9px;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#fff}
button{margin-top:16px;padding:11px 24px;border:0;border-radius:8px;background:#38bdf8;font-weight:700}
#price{font-size:32px;font-weight:700;color:#4ade80}
img{max-width:100%;border-radius:8px}
</style></head><body><main>
<p>Project 3 · PyTorch + MLflow</p>
<h1>California House Price Predictor</h1>
<form class="card"><div class="grid">__INPUTS__</div>
<button>Predict Price</button>
<p>Estimated district median value (1990 prices)</p><div id="price">-</div></form>
<div class="card"><h2>Loss curves of the best run</h2>
<img alt="Loss curves" src="data:image/png;base64,__CHART__"></div>
</main><script>
const M = __MODEL__;
function predict(values) {
  let x = values.map((v, i) => (v - M.mean[i]) / M.scale[i]);   // scale
  M.layers.forEach((layer, n) => {
    x = layer.w.map((row, j) => row.reduce((s, w, i) => s + w * x[i], layer.b[j]));
    if (n < 2) x = x.map(v => Math.max(0, v));                  // ReLU
  });
  return x[0] * 100000;
}
document.querySelector("form").addEventListener("submit", e => {
  e.preventDefault();
  const values = [...document.querySelectorAll("input")].map(i => Number(i.value));
  document.getElementById("price").textContent = "$" + Math.round(predict(values)).toLocaleString("en-US");
});
</script></body></html>
"""
os.makedirs("public", exist_ok=True)
with open("public/index.html", "w", encoding="utf-8") as f:
    f.write(page.replace("__INPUTS__", inputs).replace("__CHART__", chart)
                .replace("__MODEL__", json.dumps(model)))
print("Created public/index.html")
