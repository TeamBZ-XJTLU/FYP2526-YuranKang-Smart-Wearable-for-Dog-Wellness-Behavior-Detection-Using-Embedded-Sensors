import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

torch.manual_seed(42)
np.random.seed(42)


def load_data_from_folder(data_folder):
    """Load all .txt files from a folder and concatenate them."""
    all_data = []
    files = [f for f in os.listdir(data_folder) if f.endswith('.txt')]
    
    if len(files) == 0:
        print(f"Error: No .txt files found in '{data_folder}'")
        return None
    
    print(f"Found {len(files)} data files:")
    for f in files:
        print(f"  - {f}")
        file_path = os.path.join(data_folder, f)
        
        with open(file_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()
        
        parsed_rows = []
        for line in lines:
            line = line.strip()
            if not line or '时间(s)' in line:
                continue
            line = line.replace(',', '|')
            parts = line.split('|')
            parts = [p.strip() for p in parts]
            if len(parts) >= 9:
                parsed_rows.append(parts)
        
        if parsed_rows:
            columns = ['Time(s)', 'Accel_X(g)', 'Accel_Y(g)', 'Accel_Z(g)',
                       'Gyro_X(°/s)', 'Gyro_Y(°/s)', 'Gyro_Z(°/s)', 'Temp(℃)',
                       'Algorithm_Label', 'Manual_Label']
            df = pd.DataFrame(parsed_rows, columns=columns)
            all_data.append(df)
            print(f"    Loaded {len(df)} records")
    
    if not all_data:
        return None
    return pd.concat(all_data, ignore_index=True)


def load_single_file(file_path):
    """Load a single .txt data file."""
    with open(file_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()
    
    parsed_rows = []
    for line in lines:
        line = line.strip()
        if not line or '时间(s)' in line:
            continue
        line = line.replace(',', '|')
        parts = line.split('|')
        parts = [p.strip() for p in parts]
        if len(parts) >= 9:
            parsed_rows.append(parts)
    
    columns = ['Time(s)', 'Accel_X(g)', 'Accel_Y(g)', 'Accel_Z(g)',
               'Gyro_X(°/s)', 'Gyro_Y(°/s)', 'Gyro_Z(°/s)', 'Temp(℃)',
               'Algorithm_Label', 'Manual_Label']
    return pd.DataFrame(parsed_rows, columns=columns)


def extract_sequences(df, window_size=30, stride=10):
    """Extract sliding window sequences from time series data."""
    sequences = []
    labels = []
    
    data_cols = ['Accel_X(g)', 'Accel_Y(g)', 'Accel_Z(g)',
                 'Gyro_X(°/s)', 'Gyro_Y(°/s)', 'Gyro_Z(°/s)']
    
    for col in data_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=data_cols)
    
    if len(df) < window_size:
        return None, None
    
    data = df[data_cols].values.astype(np.float32)
    label_data = df['Manual_Label'].values
    
    for i in range(0, len(data) - window_size + 1, stride):
        window = data[i:i+window_size]
        window_labels = label_data[i:i+window_size]
        
        unique, counts = np.unique(window_labels, return_counts=True)
        if len(unique) == 0:
            continue
        final_label = unique[np.argmax(counts)]
        
        sequences.append(window)
        labels.append(final_label)
    
    return np.array(sequences), np.array(labels)


class Attention(nn.Module):
    """Attention mechanism for LSTM outputs."""
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)
        
    def forward(self, lstm_output):
        attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
        context = torch.sum(attention_weights * lstm_output, dim=1)
        return context, attention_weights


class BiLSTMAttention(nn.Module):
    """BiLSTM with attention for sequence classification."""
    def __init__(self, input_size=6, hidden_size=64, num_layers=2, num_classes=7, dropout=0.3):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.attention = Attention(hidden_size * 2)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        context, attention_weights = self.attention(lstm_out)
        output = self.fc(context)
        return output, attention_weights


class SequenceDataset(Dataset):
    """PyTorch dataset for sequence data."""
    def __init__(self, sequences, labels):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def augment_sequences(X, y, noise_std=0.03, stretch_range=(0.9, 1.1)):
    """Apply data augmentation: noise injection and time stretching."""
    X_aug, y_aug = [], []
    
    for i in range(len(X)):
        x = X[i].copy()
        label = y[i]
        
        # Original
        X_aug.append(x)
        y_aug.append(label)
        
        # Gaussian noise
        x_noise = x + np.random.normal(0, noise_std, x.shape)
        X_aug.append(x_noise)
        y_aug.append(label)
        
        # Time stretching
        stretch = np.random.uniform(*stretch_range)
        x_stretch = x * stretch
        X_aug.append(x_stretch)
        y_aug.append(label)
    
    return np.array(X_aug), np.array(y_aug)


def train_model(model, train_loader, val_loader, epochs=80, lr=0.005, device='cpu'):
    """Train the model with validation."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
    
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output, _ = model(x)
            loss = criterion(output, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        
        model.eval()
        val_loss = 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                output, _ = model(x)
                val_loss += criterion(output, y).item()
                preds = output.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        scheduler.step(val_loss)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_bilstm_attention.pth')
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%}")
    
    model.load_state_dict(torch.load('best_bilstm_attention.pth'))
    return history, best_val_acc


def main():
    print("Dog Behavior Recognition - BiLSTM+Attention")
    print("-" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load training data
    print("\n[1] Loading training data...")
    train_df = load_data_from_folder('data')
    if train_df is None:
        return
    print(f"Total training records: {len(train_df)}")
    
    # Extract training sequences
    print("\n[2] Extracting training sequences...")
    X_train, y_train_raw = extract_sequences(train_df, window_size=30, stride=10)
    if X_train is None:
        return
    print(f"Training samples: {X_train.shape[0]}, Seq length: {X_train.shape[1]}, Features: {X_train.shape[2]}")
    
    # Load validation data
    print("\n[3] Loading validation data...")
    val_file = 'validation/data1.txt'
    if not os.path.exists(val_file):
        print(f"Error: Validation file not found: {val_file}")
        return
    val_df = load_single_file(val_file)
    print(f"Total validation records: {len(val_df)}")
    
    # Extract validation sequences
    print("\n[4] Extracting validation sequences...")
    X_val, y_val_raw = extract_sequences(val_df, window_size=30, stride=10)
    if X_val is None:
        return
    print(f"Validation samples: {X_val.shape[0]}")
    
    # Encode labels
    print("\n[5] Encoding labels...")
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_val = label_encoder.transform(y_val_raw)
    print(f"Training classes: {label_encoder.classes_}")
    print(f"Validation classes: {np.unique(y_val_raw)}")
    
    # Data augmentation
    print("\n[6] Augmenting training data...")
    X_train, y_train = augment_sequences(X_train, y_train)
    print(f"Augmented training samples: {X_train.shape[0]}")
    
    # Standardization
    print("\n[7] Standardizing data...")
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    print("Standardization complete")
    
    # DataLoaders
    train_dataset = SequenceDataset(X_train, y_train)
    val_dataset = SequenceDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Train model
    print("\n[8] Training BiLSTM+Attention...")
    model = BiLSTMAttention(
        input_size=6,
        hidden_size=64,
        num_layers=2,
        num_classes=len(label_encoder.classes_),
        dropout=0.3
    )
    print(model)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    history, best_val_acc = train_model(model, train_loader, val_loader, epochs=80, lr=0.005, device=device)
    
    # Evaluation
    print("\n[9] Evaluating...")
    model.eval()
    all_preds, all_attention = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            output, attn = model(x)
            preds = output.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_attention.append(attn.cpu().numpy())
    
    acc = accuracy_score(y_val, all_preds)
    print(f"\nValidation Accuracy: {acc:.2%}")
    
    # Classification report
    present_classes = np.unique(y_val)
    present_class_names = label_encoder.classes_[present_classes]
    print("\nClassification Report:")
    print(classification_report(y_val, all_preds, labels=present_classes, target_names=present_class_names, zero_division=0))
    
    # Confusion matrix
    print("\n[10] Plotting confusion matrix...")
    cm = confusion_matrix(y_val, all_preds, labels=present_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=present_class_names, yticklabels=present_class_names)
    plt.title(f'BiLSTM+Attention Confusion Matrix (Acc: {acc:.2%})', fontsize=14)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig('bilstm_attention_confusion_matrix.png', dpi=150)
    plt.show()
    
    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['train_loss'], label='Train Loss', color='blue')
    axes[0].plot(history['val_loss'], label='Val Loss', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('BiLSTM+Attention - Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history['val_acc'], label='Val Accuracy', color='green')
    axes[1].axhline(y=acc, color='red', linestyle='--', label=f'Best: {acc:.2%}')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('BiLSTM+Attention - Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('bilstm_attention_training_history.png', dpi=150)
    plt.show()
    
    # Save encoder
    joblib.dump(label_encoder, 'bilstm_label_encoder.pkl')
    print("\nModels saved: best_bilstm_attention.pth, bilstm_label_encoder.pkl")


if __name__ == "__main__":
    main()