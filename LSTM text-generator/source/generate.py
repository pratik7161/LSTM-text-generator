import numpy as np
from tensorflow.keras.models import load_model
from text_preprocess import load_and_preprocess

def generate_text(seed, model, char_to_idx, idx_to_char, seq_length=40, gen_length=300):
    text = seed.lower()
    for _ in range(gen_length):
        x = np.array([[char_to_idx.get(ch, 0) for ch in text[-seq_length:]]])
        preds = model.predict(x, verbose=0)[0]
        next_idx = np.argmax(preds)
        next_char = idx_to_char[next_idx]
        text += next_char
    return text

if __name__ == "__main__":
    file_path = "data/shakespeare.txt"
    seq_length = 40
    X, y, char_to_idx, idx_to_char, chars = load_and_preprocess(file_path, seq_length)

    model = load_model("best_model.h5")

    # Generate text
    seed = "to be or not to be"
    result = generate_text(seed, model, char_to_idx, idx_to_char)

    print("Generated text:\n", result)

    # Save sample output
    with open("outputs/sample_output.txt", "w") as f:
        f.write(result)
