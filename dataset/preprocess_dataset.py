import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import joblib

folder = Path(__file__).parent
df = pd.read_csv(folder / "machine_usage_days_1_to_8_grouped_300_seconds.csv")
print("Original Shape:", df.shape)

df = df.drop_duplicates().fillna(df.median())

scaler = MinMaxScaler()
processed_df = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

processed_df.to_csv(folder / "preprocessed_cloud_data.csv", index=False)
joblib.dump(scaler, folder / "scaler.pkl")

print("Data Preprocessing Completed!")
print("Final Shape:", processed_df.shape)
print("Missing Values:", processed_df.isnull().sum().sum())
print(processed_df.head()) 
