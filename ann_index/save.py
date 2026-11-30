import os
from joblib import dump, load

def save_index(index, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump(index, path)

def load_index(path):
    if os.path.exists(path):
        print(f"Successfully load trained index from {path}.")
        return load(path)
    else:
        print("No trained index locally.")
        return None