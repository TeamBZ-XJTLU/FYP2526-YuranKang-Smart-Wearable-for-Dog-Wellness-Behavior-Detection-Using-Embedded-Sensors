
import os

os.environ["TCL_LIBRARY"] = r"C:\Users\17370\AppData\Local\Programs\Python\Python313\tcl\tcl8.6"
os.environ["TK_LIBRARY"] = r"C:\Users\17370\AppData\Local\Programs\Python\Python313\tcl\tk8.6"

import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

torch.manual_seed(42)
np.random.seed(42)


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


def extract_raw_sequences(df, window_size=30, stride=10):
    sequences, labels = [], []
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
        window = window.T
        sequences.append(window)
        labels.append(final_label)
    return np.array(sequences), np.array(labels)


def augment_sequences(X, y, noise_std=0.03, stretch_range=(0.9, 1.1)):
    X_aug, y_aug = [], []
    for i in range(len(X)):
        x = X[i].copy()
        label = y[i]
        X_aug.append(x)
        y_aug.append(label)
        x_noise = x + np.random.normal(0, noise_std, x.shape)
        X_aug.append(x_noise)
        y_aug.append(label)
        stretch = np.random.uniform(*stretch_range)
        x_stretch = x * stretch
        X_aug.append(x_stretch)
        y_aug.append(label)
    return np.array(X_aug), np.array(y_aug)


class Light1DCNN(nn.Module):
    def __init__(self, input_channels=6, seq_len=30, num_classes=7, dropout=0.85):
        super().__init__()
        self.conv1 = nn.Conv1d(input_channels, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.pool2 = nn.MaxPool1d(2)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(64)
        self.pool3 = nn.MaxPool1d(2)
        self._to_linear = 64 * (seq_len // 8)
        self.fc = nn.Sequential(
            nn.Linear(self._to_linear, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class SequenceDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    train_df = load_data_from_folder('data')
    val_df = load_single_file('validation/data1.txt')

    X_train, y_train_raw = extract_raw_sequences(train_df, window_size=30, stride=10)
    X_val, y_val_raw = extract_raw_sequences(val_df, window_size=30, stride=10)
    print(f"Training windows: {X_train.shape[0]}, Validation windows: {X_val.shape[0]}")

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_val = label_encoder.transform(y_val_raw)

    X_train, y_train = augment_sequences(X_train, y_train)
    print(f"Augmented training windows: {X_train.shape[0]}")

    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    train_dataset = SequenceDataset(X_train, y_train)
    val_dataset = SequenceDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    model = Light1DCNN(input_channels=6, seq_len=30, num_classes=7, dropout=0.85).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)

    best_val_acc = 0
    best_state = None
    history = {'train_loss': [], 'val_acc': []}

    for epoch in range(100):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)

        model.eval()
        all_preds, all_labels = [], []
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                output = model(x)
                val_loss += criterion(output, y).item()
                all_preds.extend(output.argmax(dim=1).cpu().numpy())
                all_labels.extend(y.cpu().numpy())
        val_loss /= len(val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        history['val_acc'].append(val_acc)

        scheduler.step(val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict().copy()
            torch.save(best_state, 'cnn_best_81.pth')

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/100 | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.2%} | Best: {best_val_acc:.2%}")

    # Load best model and final evaluation
    model.load_state_dict(torch.load('cnn_best_81.pth'))
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            output = model(x)
            all_preds.extend(output.argmax(dim=1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    present_classes = np.unique(all_labels)
    present_class_names = label_encoder.classes_[present_classes]

    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Best validation accuracy: {best_val_acc:.2%}")
    print(f"Final model accuracy: {acc:.2%}")
    print(f"\nClassification Report:")
    print(classification_report(all_labels, all_preds, labels=present_classes,
                                target_names=present_class_names, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds, labels=present_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=present_class_names, yticklabels=present_class_names)
    plt.title(f'1D CNN Confusion Matrix (Best Model, Acc: {acc:.2%})', fontsize=14)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig('cnn_best_81_confusion_matrix.png', dpi=150)
    plt.show()

    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['train_loss'], color='blue')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Train Loss')
    axes[0].set_title('Training Loss')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['val_acc'], color='green')
    axes[1].axhline(y=best_val_acc, color='red', linestyle='--', label=f'Best: {best_val_acc:.2%}')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Validation Accuracy')
    axes[1].set_title('Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('cnn_best_81_training_curves.png', dpi=150)
    plt.show()

    print(f"\nModel saved: cnn_best_81.pth")


if __name__ == "__main__":
    main()