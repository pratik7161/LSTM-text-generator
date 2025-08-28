import numpy as np
import re

def load_and_preprocess(file_path, seq_length=40):
    # Load dataset
    text = open(file_path, 'r', encoding='utf-8').read().lower()
    # Remove punctuation, keep only letters & spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Character vocabulary
    chars = sorted(list(set(text)))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for i, c in enumerate(chars)}

    # Create sequences
    X_data, y_data = [], []
    for i in range(0, len(text) - seq_length):
        seq_in = text[i:i+seq_length]
        seq_out = text[i+seq_length]
        X_data.append([char_to_idx[ch] for ch in seq_in])
        y_data.append(char_to_idx[seq_out])

    return np.array(X_data), np.array(y_data), char_to_idx, idx_to_char, chars
