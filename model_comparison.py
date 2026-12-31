import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def score(actual, predicted):
    return [
        mean_absolute_error(actual, predicted),
        mean_squared_error(actual, predicted),
        r2_score(actual, predicted)
    ]

mlp = pd.read_csv("prediction_results.csv")
lstm = pd.read_csv("prediction/lstm_predictions.csv")

result = pd.DataFrame([
    ["MLP"] + score(mlp["Actual_Demand"], mlp["Predicted_Demand"]),
    ["LSTM"] + score(lstm["Actual_CPU"], lstm["Predicted_CPU"])
], columns=["Model", "MAE", "MSE", "R2"])

print(result)
result.to_csv("model_comparison.csv", index=False) 
