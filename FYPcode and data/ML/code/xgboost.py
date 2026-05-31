import pandas as pd
import numpy as np
import os
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

def load_data_from_folder(data_folder):
    all_data = []
    files = [f for f in os.listdir(data_folder) if f.endswith('.txt')]
    
    if len(files) == 0:
        print(f"❌ 在文件夹 '{data_folder}' 中没有找到 .txt 文件！")
        return None
    
    print(f"找到 {len(files)} 个数据文件：")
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
            columns = ['时间(s)', '加速度X(g)', '加速度Y(g)', '加速度Z(g)',
                       '陀螺仪X(°/s)', '陀螺仪Y(°/s)', '陀螺仪Z(°/s)', '温度(℃)',
                       '算法判定', '人工标签']
            df = pd.DataFrame(parsed_rows, columns=columns)
            all_data.append(df)
            print(f"    读取 {len(df)} 条数据")
    
    if not all_data:
        return None
    return pd.concat(all_data, ignore_index=True)


def load_single_file(file_path):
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
    
    columns = ['时间(s)', '加速度X(g)', '加速度Y(g)', '加速度Z(g)',
               '陀螺仪X(°/s)', '陀螺仪Y(°/s)', '陀螺仪Z(°/s)', '温度(℃)',
               '算法判定', '人工标签']
    return pd.DataFrame(parsed_rows, columns=columns)


def extract_features(df, window_size=30, stride=10):
    features, labels = [], []
    data_cols = ['加速度X(g)', '加速度Y(g)', '加速度Z(g)',
                 '陀螺仪X(°/s)', '陀螺仪Y(°/s)', '陀螺仪Z(°/s)']
    
    for col in data_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=data_cols)
    
    if len(df) < window_size:
        return None, None
    
    data = df[data_cols].values.astype(np.float32)
    label_data = df['人工标签'].values
    
    for i in range(0, len(data) - window_size + 1, stride):
        window = data[i:i+window_size]
        window_labels = label_data[i:i+window_size]
        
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
        
        from scipy.stats import skew, kurtosis
        acc_skew = skew(acc_mag) if len(acc_mag) > 2 else 0
        acc_kurt = kurtosis(acc_mag) if len(acc_mag) > 3 else 0
        
        feature_vector = [acc_std, acc_peak, acc_mean, roll, gz_std, gyro_std, acc_skew, acc_kurt]
        features.append(feature_vector)
        labels.append(final_label)
    
    return np.array(features), np.array(labels)

def main():
    print("="*60)
    print("  犬类行为识别 - XGBoost 训练+验证")
    print("="*60)
    
    print("\n【第1步】加载训练数据...")
    train_df = load_data_from_folder('data')
    if train_df is None:
        return
    print(f"训练数据总量：{len(train_df)} 条")
    
    print("\n--------------------.")
    X_train, y_train_raw = extract_features(train_df, window_size=30, stride=10)
    if X_train is None:
        return
    print(f"训练样本：{X_train.shape[0]} 个，特征：{X_train.shape[1]} 个")
    
    print("\n-------------------")
    val_file = 'validation/data1.txt'
    if not os.path.exists(val_file):
        print(f"❌ 验证集文件不存在：{val_file}")
        return
    val_df = load_single_file(val_file)
    print(f"验证数据总量：{len(val_df)} 条")
    
    print("\n-------------------")
    X_val, y_val_raw = extract_features(val_df, window_size=30, stride=10)
    if X_val is None:
        return
    print(f"验证样本：{X_val.shape[0]} 个")
    
    print("\n-----------------------")
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_val = label_encoder.transform(y_val_raw)
    print(f"训练集类别：{label_encoder.classes_}")
    print(f"验证集实际类别：{np.unique(y_val_raw)}")
    
    print("\n-------------------------")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    
    
    print("\n------------------")
    
    model = XGBClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        objective='multi:softmax',
        num_class=len(label_encoder.classes_),
        random_state=42,
        eval_metric='mlogloss'
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False
    )
    
    print("DONE！")
    
  
    print("\n----------------------.")
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"\n验证集准确率：{acc:.2%}")
    
    present_classes = np.unique(y_val)
    present_class_names = label_encoder.classes_[present_classes]
    print("\n分类报告：")
    print(classification_report(y_val, y_pred, labels=present_classes, target_names=present_class_names, zero_division=0))
    
    print("\n---------------")
    cv_scores = cross_val_score(model, X_train, y_train, cv=min(3, len(np.unique(y_train))))
    print(f"交叉验证准确率：{cv_scores.mean():.2%} (+/- {cv_scores.std():.2%})")
    
    print("\n【第10步】绘制混淆矩阵...")
    cm = confusion_matrix(y_val, y_pred, labels=present_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu',
                xticklabels=present_class_names, yticklabels=present_class_names)
    plt.title(f'XGBoost混淆矩阵 (准确率: {acc:.2%})', fontsize=14)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.tight_layout()
    plt.savefig('xgboost_confusion_matrix.png', dpi=150)
    plt.show()
    
    print("\n【第11步】特征重要性...")
    importance = model.feature_importances_
    feature_names = ['acc_std', 'acc_peak', 'acc_mean', 'roll', 'gz_std', 'gyro_std', 'acc_skew', 'acc_kurt']
    
    plt.figure(figsize=(12, 6))
    sorted_idx = np.argsort(importance)[::-1]
    bars = plt.bar(range(len(importance)), importance[sorted_idx], color='teal')
    plt.xticks(range(len(importance)), [feature_names[i] for i in sorted_idx], rotation=45)
    plt.title('XGBoost - 特征重要性', fontsize=14)
    plt.xlabel('特征')
    plt.ylabel('重要性')
    plt.tight_layout()
    plt.savefig('xgboost_feature_importance.png', dpi=150)
    plt.show()
    
    print("\n特征重要性排名：")
    for i in sorted_idx:
        print(f"  {feature_names[i]}: {importance[i]:.4f}")
    
    joblib.dump(model, 'xgboost_model.pkl')
    joblib.dump(scaler, 'xgboost_scaler.pkl')
    joblib.dump(label_encoder, 'xgboost_label_encoder.pkl')
    print("\n模型已保存：xgboost_model.pkl")


if __name__ == "__main__":
    main()