import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Attention, Concatenate
from tensorflow.keras.callbacks import EarlyStopping

# ---------- Load and Merge Datasets ----------
dataset_main = pd.read_csv("dataset.csv")
dataset_manual = pd.read_csv("datasetmanual.csv")

# Normalize column names
dataset_main.columns = [col.strip() for col in dataset_main.columns]
dataset_manual.columns = [col.strip() for col in dataset_manual.columns]

# Combine datasets
data = pd.concat([dataset_main, dataset_manual], ignore_index=True)

# Drop rows with missing values in key columns
data.dropna(subset=['AQI', 'PM2.5', 'PM10', 'NO2', 'CO'], inplace=True)

# ---------- Simulate weather data (if missing) ----------
if 'temperature' not in data.columns:
    data['temperature'] = np.random.uniform(15, 40, len(data))
if 'humidity' not in data.columns:
    data['humidity'] = np.random.uniform(30, 90, len(data))
if 'wind_speed' not in data.columns:
    data['wind_speed'] = np.random.uniform(0, 10, len(data))

# ---------- Prepare features and target ----------
features = data[['PM2.5', 'PM10', 'NO2', 'CO', 'temperature', 'humidity', 'wind_speed']]
target = data['AQI']

# ---------- Scale inputs ----------
scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(features)

# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Reshape for LSTM input
X = features_scaled.reshape((features_scaled.shape[0], 1, features_scaled.shape[1]))
y = target.values

# ---------- Train-Test Split ----------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------- Build LSTM + Attention Model ----------
input_layer = Input(shape=(1, X.shape[2]))
lstm = LSTM(64, return_sequences=True)(input_layer)
attention = Attention()([lstm, lstm])
concat = Concatenate()([lstm, attention])
dense = Dense(64, activation='relu')(concat[:, -1, :])
output = Dense(1)(dense)

model = Model(inputs=input_layer, outputs=output)
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

# ---------- Train the Model ----------
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    callbacks=[EarlyStopping(patience=5)],
    verbose=1
)

# Save trained model
model.save("trained_model.h5")
print(" Model trained and saved as trained_model.h5 and scaler.pkl")

# ---------- Save Training Plots ----------
plt.figure()
plt.plot(history.history['loss'], label='Training Loss', color='blue')
plt.plot(history.history['val_loss'], label='Validation Loss', color='orange')
plt.title('Model Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.savefig("loss_plot.png")

plt.figure()
plt.plot(history.history['mae'], label='Training MAE', color='green')
plt.plot(history.history['val_mae'], label='Validation MAE', color='red')
plt.title('Mean Absolute Error (MAE) over Epochs')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()
plt.grid(True)
plt.savefig("mae_plot.png")

# ---------- Evaluate on Test Set ----------
y_pred = model.predict(X_test).flatten()
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\n Evaluation on Test Set:")
print(f"MAE      : {mae:.2f}")
print(f"RMSE     : {rmse:.2f}")
print(f"R² Score : {r2:.4f}")
