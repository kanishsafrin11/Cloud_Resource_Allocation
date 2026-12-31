import pandas as pd, numpy as np, torch, joblib
import torch.nn as nn
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

torch.manual_seed(42); np.random.seed(42)
BASE = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE / "dataset/preprocessed_cloud_data.csv")
print("Dataset Shape:", df.shape)

data = df.values.astype(np.float32)
cpu, mem = df.columns.get_loc("cpu_util_percent"), df.columns.get_loc("mem_util_percent")

X, y = [], []
for i in range(len(data) - 10):
    X.append(data[i:i+10]); y.append(data[i+10, [cpu, mem]])
X, y = np.array(X, np.float32), np.array(y, np.float32)

split = int(len(X) * 0.8)
loader = DataLoader(TensorDataset(torch.tensor(X[:split]), torch.tensor(y[:split])), batch_size=16, shuffle=True)
X_test, y_test = torch.tensor(X[split:]), y[split:]

class CloudLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(5, 16, batch_first=True)
        self.fc = nn.Linear(16, 2)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = CloudLSTM()
loss_fn = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(15):
    total = 0
    for bx, by in loader:
        opt.zero_grad()
        loss = loss_fn(model(bx), by)
        loss.backward(); opt.step()
        total += loss.item()
    print(f"Epoch {epoch+1}/15 - Loss: {total/len(loader):.6f}")

model.eval()
with torch.no_grad():
    pred = model(X_test).numpy()

scaler = joblib.load(BASE / "dataset/scaler.pkl")
def restore(v):
    full = np.zeros((len(v), 5)); full[:, cpu] = v[:, 0]; full[:, mem] = v[:, 1]
    return scaler.inverse_transform(full)[:, [cpu, mem]]

actual, predicted = restore(y_test), restore(pred)
print("\nLSTM Model Training Completed!")
print("MAE:", round(mean_absolute_error(actual, predicted), 3))
print("MSE:", round(mean_squared_error(actual, predicted), 3))
print("R2 Score:", round(r2_score(actual, predicted), 3))

torch.save(model.state_dict(), BASE / "prediction/lstm_cloud_model.pth")
pd.DataFrame({"Actual_CPU": actual[:,0], "Predicted_CPU": predicted[:,0],
              "Actual_Memory": actual[:,1], "Predicted_Memory": predicted[:,1]}
             ).to_csv(BASE / "prediction/lstm_predictions.csv", index=False)
print("Saved: lstm_cloud_model.pth")
print("Saved: lstm_predictions.csv") 
