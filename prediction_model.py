import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
# Load real cloud workload dataset
df = pd.read_csv("dataset/machine_usage_days_1_to_8_grouped_300_seconds.csv")

# CPU and Memory as input features
X = df[["cpu_util_percent", "mem_util_percent"]].values

# Next interval resource demand as target
df["future_demand"] = df[
    ["cpu_util_percent", "mem_util_percent"]
].max(axis=1).shift(-1)

df = df.dropna()
X = df[["cpu_util_percent", "mem_util_percent"]].values
y = df["future_demand"].values

# Lightweight neural network model
model = MLPRegressor(
    hidden_layer_sizes=(8,),
    max_iter=1000,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
# Store evaluation metrics for dashboard
evaluation_metrics = {
    "mae": round(float(mae), 2),
    "mse": round(float(mse), 2),
    "r2_score": round(float(r2), 2),
    "model_name": "MLPRegressor Neural Network"
}
print("Model Evaluation Results")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("R2 Score:", round(r2, 2))

model.fit(X, y)

def predict_demand(cpu, memory):
    prediction = model.predict([[cpu, memory]])[0]
    prediction = max(0, min(100, prediction))

    status = "High" if prediction >= 70 else "Normal"
    return round(prediction, 2), status

if __name__ == "__main__":
    value, status = predict_demand(60, 75)
    print("Predicted Resource Demand:", value, "%")
    print("Demand Status:", status)

# Save prediction results into CSV
results = pd.DataFrame({
    "Actual_Demand": y_test,
    "Predicted_Demand": y_pred
})

results.to_csv("prediction_results.csv", index=False)

print("Prediction results saved successfully!")
# Performance Comparison Graph
plt.figure(figsize=(8, 4))
plt.plot(y_test[:50], label="Actual Demand")
plt.plot(y_pred[:50], label="Predicted Demand")

plt.xlabel("Test Samples")
plt.ylabel("Resource Demand (%)")
plt.title("Actual vs Predicted Resource Demand")
plt.legend()
plt.tight_layout()

plt.savefig("performance_comparison.png")
plt.close()

print("Performance graph saved successfully!")
