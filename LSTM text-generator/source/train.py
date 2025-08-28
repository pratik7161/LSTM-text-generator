from tensorflow.keras.callbacks import ModelCheckpoint
from text_preprocess import load_and_preprocess
from model import build_model

# Parameters
seq_length = 40
file_path = "data/shakespeare.txt"

# Load data
X, y, char_to_idx, idx_to_char, chars = load_and_preprocess(file_path, seq_length)

# Build model
model = build_model(len(chars), seq_length)

# Save best model
checkpoint = ModelCheckpoint("best_model.h5", monitor="loss", save_best_only=True, verbose=1)

# Train
model.fit(X, y, epochs=20, batch_size=128, callbacks=[checkpoint])
