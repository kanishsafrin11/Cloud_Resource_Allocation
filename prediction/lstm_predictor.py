import pandas as pd, numpy as np, torch, joblib
import torch.nn as nn
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

class CloudLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(5, 16, batch_first=True)
        self.fc = nn.Linear(16, 2)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def predict_lstm(cpu, memory):
    df = pd.read_csv(BASE / "dataset/preprocessed_cloud_data.csv")
    scaler = joblib.load(BASE / "dataset/scaler.pkl")
    c, m = df.columns.get_loc("cpu_util_percent"), df.columns.get_loc("mem_util_percent")
    seq = df.values[-10:].astype(np.float32).copy()
    row = np.zeros((1, 5)); row[0, c], row[0, m] = cpu, memory
    scaled = scaler.transform(row)[0]
    seq[-1, c], seq[-1, m] = scaled[c], scaled[m]
    model = CloudLSTM()
    model.load_state_dict(torch.load(BASE / "prediction/lstm_cloud_model.pth"))
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(seq).unsqueeze(0)).numpy()[0]
    full = np.zeros((1, 5)); full[0, c], full[0, m] = pred
    result = scaler.inverse_transform(full)[0]
    pcpu, pmem = float(np.clip(result[c], 0, 100)), float(np.clip(result[m], 0, 100))
    demand = round(max(pcpu, pmem), 1)
    status = "Critical" if demand >= 85 else "High" if demand >= 70 else "Normal"
    return {"predicted_cpu": round(pcpu, 1), "predicted_memory": round(pmem, 1),
            "predicted_demand": demand, "status": status} 
