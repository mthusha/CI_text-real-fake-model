import os
import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from features.feature_extraction import extract_features_from_folder

TRAIN_DATA_DIR = 'data/train'
LABEL_FILE = 'data/train.csv'

def load_training_data():
    import pandas as pd
    df = pd.read_csv(LABEL_FILE)

    X = []
    y = []

    for _, row in df.iterrows():
        folder_path = os.path.join(TRAIN_DATA_DIR, f"article_{int(row['id']):04d}")
        try:
            features = extract_features_from_folder(folder_path)
            X.append(features.flatten())
            label = 0 if row['real_text_id'] == 1 else 1
            y.append(label)
        except Exception as e:
            print(f"Error reading {folder_path}: {e}")

    return np.array(X), np.array(y)


def train_model():
    print("Loading training data...")
    X, y = load_training_data()

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training MLPClassifier...")
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42
    )
    model.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(X_val)
    print("Accuracy:", accuracy_score(y_val, y_pred))
    print(classification_report(y_val, y_pred))

    # Save model
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/fake_real_ann_model.pkl")
    print("Model saved to model/fake_real_ann_model.pkl")

if __name__ == "__main__":
    train_model()
