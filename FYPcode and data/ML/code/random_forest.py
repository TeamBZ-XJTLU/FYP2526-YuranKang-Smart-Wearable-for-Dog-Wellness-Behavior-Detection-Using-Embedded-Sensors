import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier  # 随机森林
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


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

    combined_df = pd.concat(all_data, ignore_index=True)
    return combined_df


def load_single_file(file_path):
    """加载单个验证集文件"""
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
    df = pd.DataFrame(parsed_rows, columns=columns)
    return df


def extract_features(df, window_size=30, stride=10):
    """提取特征"""
    features = []
    labels = []

    data_cols = ['加速度X(g)', '加速度Y(g)', '加速度Z(g)',
                 '陀螺仪X(°/s)', '陀螺仪Y(°/s)', '陀螺仪Z(°/s)']

    for col in data_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=data_cols)

    if len(df) < window_size:
        print(f"警告：数据量({len(df)})小于窗口大小({window_size})")
        return None, None

    data = df[data_cols].values.astype(np.float32)
    label_data = df['人工标签'].values

    for i in range(0, len(data) - window_size + 1, stride):
        window = data[i:i + window_size]
        window_labels = label_data[i:i + window_size]

        unique, counts = np.unique(window_labels, return_counts=True)
        if len(unique) == 0:
            continue
        final_label = unique[np.argmax(counts)]

        ax = window[:, 0]
        ay = window[:, 1]
        az = window[:, 2]
        acc_mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)

        acc_std = np.std(acc_mag)
        acc_peak = np.max(acc_mag) - np.min(acc_mag)
        acc_mean = np.mean(acc_mag)

        ax_mean = np.mean(ax)
        ay_mean = np.mean(ay)
        az_mean = np.mean(az)
        roll = np.arctan2(ay_mean, np.sqrt(ax_mean ** 2 + az_mean ** 2)) * 180 / np.pi

        gx = window[:, 3]
        gy = window[:, 4]
        gz = window[:, 5]
        gyro_mag = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)

        gz_std = np.std(gz)
        gyro_std = np.std(gyro_mag)

        feature_vector = [acc_std, acc_peak, acc_mean, roll, gz_std, gyro_std]
        features.append(feature_vector)
        labels.append(final_label)

    return np.array(features), np.array(labels)


def main():
    print("=" * 60)
    print("  随机森林")
    print("=" * 60)


    print("------------------------------")
    train_df = load_data_from_folder('data')
    if train_df is None:
        return

    print(f"\n训练数据总量：{len(train_df)} 条")
    print("\n训练数据分布：")
    print(train_df['人工标签'].value_counts())


    print("\n-------------------------------------")
    X_train, y_train = extract_features(train_df, window_size=30, stride=10)
    if X_train is None:
        return
    print(f"训练样本：{X_train.shape[0]} 个，特征：{X_train.shape[1]} 个")
    print(f"标签类别：{np.unique(y_train)}")


    print("\n-------------------------------")


    model = RandomForestClassifier(
        n_estimators=100,  # 100棵树
        max_depth=5,  # 每棵树深度5
        min_samples_split=5,  # 至少5个样本才分裂
        min_samples_leaf=3,  # 叶子至少3个样本
        random_state=42,
        n_jobs=-1  # 使用所有CPU核心加速
    )

    model.fit(X_train, y_train)
    print("训练完成！")


    print("\n------------------------------")
    cv_scores = cross_val_score(model, X_train, y_train, cv=min(3, len(np.unique(y_train))))
    print(f"交叉验证准确率：{cv_scores.mean():.2%} (+/- {cv_scores.std():.2%})")

  
    print("\n---------------------")
    val_file = 'validation/data1.txt'
    if not os.path.exists(val_file):
        print(f"❌ 验证集文件不存在：{val_file}")
        print("请把 data1.txt 放到 validation 文件夹里")
        return

    val_df = load_single_file(val_file)
    print(f"验证数据总量：{len(val_df)} 条")
    print("\n验证数据分布：")
    print(val_df['人工标签'].value_counts())

    print("\n【----------------------------")
    X_val, y_val = extract_features(val_df, window_size=30, stride=10)
    if X_val is None:
        return
    print(f"验证样本：{X_val.shape[0]} 个")


    print("\n----------------------")
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"\n验证集准确率：{acc:.2%}")
    print("\n分类报告：")
    print(classification_report(y_val, y_pred, zero_division=0))

 
    print("\n【------------------")
    cm = confusion_matrix(y_val, y_pred, labels=model.classes_)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title(f'随机森林混淆矩阵 - 验证集 (准确率: {acc:.2%})', fontsize=14)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.tight_layout()
    plt.savefig('random_forest_confusion_matrix.png', dpi=150)
    plt.show()

   
    print("\n----------------------")
    importance = model.feature_importances_
    feature_names = ['acc_std', 'acc_peak', 'acc_mean', 'roll', 'gz_std', 'gyro_std']

    plt.figure(figsize=(10, 6))
    bars = plt.bar(feature_names, importance, color='lightgreen')
    plt.title('随机森林 - 特征重要性', fontsize=14)
    plt.xlabel('特征')
    plt.ylabel('重要性')
    for bar, imp in zip(bars, importance):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{imp:.3f}', ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    plt.savefig('random_forest_feature_importance.png', dpi=150)
    plt.show()

    print("\n特征重要性排名：")
    for i in np.argsort(importance)[::-1]:
        print(f"  {feature_names[i]}: {importance[i]:.4f}")

   
    print("\n--------------------")
    joblib.dump(model, 'random_forest_model.pkl')
    print("模型已保存：random_forest_model.pkl")

  


if __name__ == "__main__":
    main()