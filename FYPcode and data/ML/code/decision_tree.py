
import os

os.environ["TCL_LIBRARY"] = r"C:\Users\17370\AppData\Local\Programs\Python\Python313\tcl\tcl8.6"
os.environ["TK_LIBRARY"] = r"C:\Users\17370\AppData\Local\Programs\Python\Python313\tcl\tk8.6"


import pandas as pd
import numpy as np
import os
from sklearn.tree import DecisionTreeClassifier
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

    # ==================== Grid search + validation set evaluation (no augmentation) ====================
    print("\nSearching all parameter combinations, evaluating on validation set...")
    max_depths = [3, 5, 7, 10, None]
    min_samples_leaf_list = [1, 3, 5, 10]

    all_results = []
    best_val_acc = -1
    best_model = None
    best_params = None

    for depth in max_depths:
        for leaf in min_samples_leaf_list:
            model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            val_acc = accuracy_score(y_val, y_pred)
            all_results.append({
                'depth': depth,
                'leaf': leaf,
                'val_acc': val_acc
            })
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model = model
                best_params = (depth, leaf)

    print(f"\nBest parameters: max_depth={best_params[0]}, min_samples_leaf={best_params[1]}")
    print(f"Validation accuracy: {best_val_acc:.2%}")

    # ==================== Figure 1: Grid search bar chart (validation accuracy) ====================
    labels_list = []
    scores_list = []
    for r in all_results:
        depth_str = f'{r["depth"]}' if r["depth"] is not None else 'None'
        labels_list.append(f'depth={depth_str}\nleaf={r["leaf"]}')
        scores_list.append(r['val_acc'])

    best_idx = scores_list.index(max(scores_list))
    colors = ['#ff4444' if i == best_idx else '#4472C4' for i in range(len(labels_list))]

    fig, ax = plt.subplots(figsize=(16, 7))
    bars = ax.bar(range(len(labels_list)), scores_list, color=colors,
                  edgecolor='white', linewidth=0.5)
    ax.set_xticks(range(len(labels_list)))
    ax.set_xticklabels(labels_list, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Validation Accuracy')
    ax.set_title('Decision Tree Grid Search Results (max_depth x min_samples_leaf) — Red = Best on Validation Set')
    ax.set_ylim(0, max(scores_list) + 0.1)
    ax.axhline(y=0.25, color='gray', linestyle='--', alpha=0.5, label='Random guess (4 classes)')
    ax.legend()
    for bar, score in zip(bars, scores_list):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.2%}', ha='center', fontsize=7)
    plt.tight_layout()
    plt.savefig('decision_tree_grid_search_val_bar.png', dpi=150)
    plt.show()
    print("Bar chart saved: decision_tree_grid_search_val_bar.png")

    # ==================== Figure 2: Best model on validation set ====================
    y_pred = best_model.predict(X_val)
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
    ax.set_title(f'Decision Tree Best Model - Validation Set Performance\n'
                 f'(max_depth={best_params[0]}, min_samples_leaf={best_params[1]})')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.15)
    for i, r in enumerate(recalls):
        ax.text(i, r + 0.02, f'{r:.2%}', ha='center', fontsize=8)
    for i, p in enumerate(precisions):
        ax.text(i + width, p + 0.02, f'{p:.2%}', ha='center', fontsize=8)
    plt.tight_layout()
    plt.savefig('decision_tree_best_model_val_performance.png', dpi=150)
    plt.show()
    print("Best model performance chart saved: decision_tree_best_model_val_performance.png")

    # ==================== Console output ====================
    print(f"\nBest parameters: max_depth={best_params[0]}, min_samples_leaf={best_params[1]}")
    print(f"Validation accuracy: {acc:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, zero_division=0))

    print("\nAll parameter combinations (validation accuracy):")
    for r in sorted(all_results, key=lambda x: x['val_acc'], reverse=True):
        depth_str = f'{r["depth"]}' if r["depth"] is not None else 'None'
        marker = ' ★ BEST' if (r['depth'], r['leaf']) == best_params else ''
        print(f"  max_depth={depth_str:5s}, min_samples_leaf={r['leaf']:2d}  "
              f"-> Validation accuracy: {r['val_acc']:.2%}{marker}")

    joblib.dump(best_model, 'decision_tree_model.pkl')
    print("\nModel saved: decision_tree_model.pkl")


if __name__ == "__main__":
    main()