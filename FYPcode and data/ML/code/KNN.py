import os

os.environ["TCL_LIBRARY"] = r"C:\Users\17370\AppData\Local\Programs\Python\Python313\tcl\tcl8.6"
os.environ["TK_LIBRARY"] = r"C:\Users\17370\AppData\Local\Programs\Python\Python313\tcl\tk8.6"


import pandas as pd
import numpy as np
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, classification_report
import matplotlib.pyplot as plt
import joblib


def load_data_from_folder(data_folder):
    all_data = []
    files = [f for f in os.listdir(data_folder) if f.endswith('.txt')]
    if len(files) == 0:
        return None
    for f in files:
        file_path = os.path.join(data_folder, f)
        with open(file_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()
        parsed_rows = []
        for line in lines:
            line = line.strip()
            if not line or 'Time' in line:
                continue
            line = line.replace(',', '|')
            parts = line.split('|')
            parts = [p.strip() for p in parts]
            if len(parts) >= 9:
                parsed_rows.append(parts)
        if parsed_rows:
            columns = ['Time(s)', 'AccX(g)', 'AccY(g)', 'AccZ(g)',
                       'GyroX(deg/s)', 'GyroY(deg/s)', 'GyroZ(deg/s)', 'Temp(C)',
                       'Algorithm', 'Label']
            df = pd.DataFrame(parsed_rows, columns=columns)
            all_data.append(df)
    if not all_data:
        return None
    return pd.concat(all_data, ignore_index=True)


def load_single_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()
    parsed_rows = []
    for line in lines:
        line = line.strip()
        if not line or 'Time' in line:
            continue
        line = line.replace(',', '|')
        parts = line.split('|')
        parts = [p.strip() for p in parts]
        if len(parts) >= 9:
            parsed_rows.append(parts)
    columns = ['Time(s)', 'AccX(g)', 'AccY(g)', 'AccZ(g)',
               'GyroX(deg/s)', 'GyroY(deg/s)', 'GyroZ(deg/s)', 'Temp(C)',
               'Algorithm', 'Label']
    return pd.DataFrame(parsed_rows, columns=columns)


def extract_features(df, window_size=30, stride=10):
    features, labels = [], []
    data_cols = ['AccX(g)', 'AccY(g)', 'AccZ(g)',
                 'GyroX(deg/s)', 'GyroY(deg/s)', 'GyroZ(deg/s)']
    for col in data_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=data_cols)
    if len(df) < window_size:
        return None, None
    data = df[data_cols].values.astype(np.float32)
    label_data = df['Label'].values
    for i in range(0, len(data) - window_size + 1, stride):
        window = data[i:i + window_size]
        window_labels = label_data[i:i + window_size]
        unique, counts = np.unique(window_labels, return_counts=True)
        if len(unique) == 0:
            continue
        final_label = unique[np.argmax(counts)]
        ax, ay, az = window[:, 0], window[:, 1], window[:, 2]
        acc_mag = np.sqrt(ax**2 + ay**2 + az**2)
        acc_std = np.std(acc_mag)
        acc_peak = np.max(acc_mag) - np.min(acc_mag)
        acc_mean = np.mean(acc_mag)
        ax_mean, ay_mean, az_mean = np.mean(ax), np.mean(ay), np.mean(az)
        roll = np.arctan2(ay_mean, np.sqrt(ax_mean**2 + az_mean**2)) * 180 / np.pi
        gx, gy, gz = window[:, 3], window[:, 4], window[:, 5]
        gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)
        gz_std = np.std(gz)
        gyro_std = np.std(gyro_mag)
        features.append([acc_std, acc_peak, acc_mean, roll, gz_std, gyro_std])
        labels.append(final_label)
    return np.array(features), np.array(labels)


def main():
    # ==================== Load data ====================
    print("Loading data...")
    train_df = load_data_from_folder('data')
    val_df = load_single_file('validation/data1.txt')
    if train_df is None or val_df is None:
        print("Data loading failed")
        return

    # ==================== Extract features ====================
    X_train, y_train = extract_features(train_df, window_size=30, stride=10)
    X_val, y_val = extract_features(val_df, window_size=30, stride=10)
    if X_train is None or X_val is None:
        print("Feature extraction failed")
        return
    print(f"Training samples: {X_train.shape[0]}, Validation samples: {X_val.shape[0]}")

    # ==================== Standardisation ====================
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    print("Standardisation complete")

    # ==================== K-value search (1 to 10, evaluated on validation set) ====================
    print("\nSearching K = 1 to 10, evaluating on validation set...")
    k_values = list(range(1, 11))
    k_scores = []
    best_k = 1
    best_acc = -1

    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_val_scaled)
        acc = accuracy_score(y_val, y_pred)
        k_scores.append(acc)
        if acc > best_acc:
            best_acc = acc
            best_k = k

    print(f"\nBest K = {best_k}, Validation accuracy = {best_acc:.2%}")

    # ==================== Figure 1: K-value selection bar chart ====================
    colors = ['#ff4444' if k == best_k else '#4472C4' for k in k_values]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(k_values, k_scores, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_xlabel('K (Number of Neighbours)')
    ax.set_ylabel('Validation Accuracy')
    ax.set_title(f'KNN K-Value Selection — Best K={best_k}, Accuracy={best_acc:.2%}')
    ax.set_xticks(k_values)
    ax.set_ylim(0, max(k_scores) + 0.1)
    ax.axhline(y=0.25, color='gray', linestyle='--', alpha=0.5, label='Random guess (4 classes)')
    ax.legend()
    for bar, score in zip(bars, k_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.2%}', ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig('knn_k_selection_bar.png', dpi=150)
    plt.show()
    print("Bar chart saved: knn_k_selection_bar.png")

    # ==================== Figure 2: Best model on validation set ====================
    best_model = KNeighborsClassifier(n_neighbors=best_k)
    best_model.fit(X_train_scaled, y_train)
    y_pred = best_model.predict(X_val_scaled)

    acc = accuracy_score(y_val, y_pred)
    classes = np.unique(np.concatenate([y_val, y_pred]))
    recalls = recall_score(y_val, y_pred, average=None, labels=classes, zero_division=0)
    precisions = []
    for c in classes:
        tp = np.sum((y_val == c) & (y_pred == c))
        fp = np.sum((y_val != c) & (y_pred == c))
        precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 0)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(classes))
    width = 0.25
    ax.bar(x - width, [acc]*len(classes), width, label=f'Overall Accuracy: {acc:.2%}', color='steelblue')
    ax.bar(x, recalls, width, label='Recall', color='coral')
    ax.bar(x + width, precisions, width, label='Precision', color='seagreen')
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel('Score')
    ax.set_title(f'KNN Best Model - Validation Set Performance (K={best_k})')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.15)
    for i, r in enumerate(recalls):
        ax.text(i, r + 0.02, f'{r:.2%}', ha='center', fontsize=8)
    for i, p in enumerate(precisions):
        ax.text(i + width, p + 0.02, f'{p:.2%}', ha='center', fontsize=8)
    plt.tight_layout()
    plt.savefig('knn_best_model_performance.png', dpi=150)
    plt.show()
    print("Best model performance chart saved: knn_best_model_performance.png")

    # ==================== Console output ====================
    print(f"\nBest K = {best_k}, Validation accuracy = {acc:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, zero_division=0))

    print("\nValidation accuracy for each K:")
    for k, score in zip(k_values, k_scores):
        marker = ' ★ BEST' if k == best_k else ''
        print(f"  K={k:2d}  ->  Validation accuracy: {score:.2%}{marker}")

    joblib.dump(best_model, 'knn_model.pkl')
    joblib.dump(scaler, 'knn_scaler.pkl')
    print("\nModels saved: knn_model.pkl, knn_scaler.pkl")


if __name__ == "__main__":
    main()