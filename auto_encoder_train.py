import os
import glob
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

# CONFIG
CSV_PATH_PATTERN = "/tmp/host_traffic_*.csv"
FEATURE_COLUMNS = [
    "arpCount", "icmpCount", "ipv4Count", "ipv6Count",
    "not_ipv4_ipv6Count", "udpCount", "tcpCount"
]
LATENT_DIM = 4

# Autoencoder
def build_autoencoder(input_dim, latent_dim):
    input_layer = Input(shape=(input_dim,))
    encoded = Dense(16, activation='relu')(input_layer)
    encoded = Dense(latent_dim, activation='relu')(encoded)
    decoded = Dense(16, activation='relu')(encoded)
    output_layer = Dense(input_dim, activation='linear')(decoded)

    autoencoder = Model(inputs=input_layer, outputs=output_layer)
    autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return autoencoder

# Load and Preprocess in one CSV File
def load_csv_features(csv_file):
    df = pd.read_csv(csv_file)
    if not set(FEATURE_COLUMNS).issubset(df.columns):
        print(f"Skipping {csv_file}: missing required columns")
        return None
    return df[FEATURE_COLUMNS].astype(float)

# Main Training Loop
def train_autoencoder_from_csv():
    print("Searching for CSV files...")
    csv_files = sorted(glob.glob(CSV_PATH_PATTERN))
    if not csv_files:
        print("No CSV files found.")
        return

    # Initialize scaler and model lazily
    scaler = MinMaxScaler()
    model = None

    for i, csv_file in enumerate(csv_files):
        print(f"\n[Batch {i+1}] Loading {csv_file}")
        batch_data = load_csv_features(csv_file)
        if batch_data is None or batch_data.empty:
            continue

        # Fit scaler on first batch
        if i == 0:
            scaler.fit(batch_data)
            input_dim = batch_data.shape[1]
            model = build_autoencoder(input_dim, LATENT_DIM)

        # Transform and train
        X_scaled = scaler.transform(batch_data)
        model.fit(X_scaled, X_scaled, epochs=1, verbose=1)

    if model:
        print("\nTraining complete. Saving model as autoencoder_model.h5")
        model.save("autoencoder_model.h5")
    else:
        print("No valid data batches were found.")

if __name__ == "__main__":
    train_autoencoder_from_csv()
