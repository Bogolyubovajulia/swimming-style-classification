import numpy as np
import pandas as pd
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from collections import Counter
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

tf.get_logger().setLevel('ERROR')

X_list = []
y_list = []
user_list = []

files = glob.glob("data/processed_30hz_relabeled/*/*.csv")
print(f"Found {len(files)} files")

window_size = 180
step = 45

for file in files:
    try:
        df = pd.read_csv(file)
        user = int(file.split(os.sep)[-2])
        
        if len(df) < window_size:
            continue
        
        acc = df[['ACC_0', 'ACC_1', 'ACC_2']].values
        gyr = df[['GYRO_0', 'GYRO_1', 'GYRO_2']].values
        data = np.concatenate([acc, gyr], axis=1)
        
        labels = df['label'].values.copy()
        labels[(labels == 0) | (labels == 5)] = 0
        labels[(labels >= 1) & (labels <= 4)] = labels[(labels >= 1) & (labels <= 4)]
        labels = labels.astype(int)
        
        for start in range(0, len(data) - window_size + 1, step):
            window = data[start:start + window_size]
            window_labels = labels[start:start + window_size]
            unique, counts = np.unique(window_labels, return_counts=True)
            valid_labels = [l for l in unique if l in [0,1,2,3,4]]
            if len(valid_labels) > 0:
                valid_counts = [counts[np.where(unique == l)[0][0]] for l in valid_labels]
                max_idx = np.argmax(valid_counts)
                if valid_counts[max_idx] / window_size >= 0.7:
                    X_list.append(window)
                    y_list.append(valid_labels[max_idx])
                    user_list.append(user)
    except Exception as e:
        continue

X = np.array(X_list)
y = np.array(y_list)
users = np.array(user_list)

print(f"Loaded {len(X)} windows")
print(f"Input shape: {X.shape}")
print(f"Classes distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

class_names = ['Transition', 'Freestyle', 'Breaststroke', 'Backstroke', 'Butterfly']

def create_cnn(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(64, 3, activation='relu', padding='same'),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        layers.Conv1D(128, 3, activation='relu', padding='same'),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        layers.Conv1D(256, 3, activation='relu', padding='same'),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(5, activation='softmax')
    ])
    return model

unique_users = np.unique(users)
all_true = []
all_pred = []
user_f1_scores = []

for i, test_user in enumerate(unique_users):
    print(f"Fold {i+1}/{len(unique_users)} - Testing on user {test_user}")
    
    train_idx = users != test_user
    test_idx = users == test_user
    
    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]
    
    scaler = StandardScaler()
    orig_shape = X_train.shape
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    X_train = scaler.fit_transform(X_train_flat).reshape(orig_shape)
    X_test = scaler.transform(X_test_flat).reshape(X_test.shape)
    
    class_counts = np.bincount(y_train.astype(int))
    class_weights = {i: max(class_counts) / count for i, count in enumerate(class_counts) if count > 0}
    
    model = create_cnn((X.shape[1], X.shape[2]))
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    model.fit(X_train, y_train, validation_split=0.2, epochs=30, batch_size=64, class_weight=class_weights, callbacks=[early_stop], verbose=0)
    
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    
    all_true.extend(y_test)
    all_pred.extend(y_pred)
    user_f1_scores.append(f1_score(y_test, y_pred, average='macro'))

accuracy = accuracy_score(all_true, all_pred)
macro_f1 = f1_score(all_true, all_pred, average='macro')
print(f"Overall Accuracy: {accuracy:.4f}")
print(f"Macro F1-Score: {macro_f1:.4f}")
print(f"Average User F1-Score: {np.mean(user_f1_scores):.4f} (+- {np.std(user_f1_scores):.4f})")

baseline = max(np.bincount(all_true)) / len(all_true)
print(f"Baseline (majority class): {baseline:.4f}")
print(f"Improvement: {(accuracy - baseline)*100:.1f}%")

print(classification_report(all_true, all_pred, target_names=class_names))

cm = confusion_matrix(all_true, all_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - CNN')
plt.tight_layout()
plt.savefig('confusion_matrix_cnn.png')

plt.figure(figsize=(10, 6))
plt.boxplot(user_f1_scores)
plt.scatter([1]*len(user_f1_scores), user_f1_scores, alpha=0.5, c='red', s=50)
plt.axhline(y=np.mean(user_f1_scores), color='g', linestyle='--', label=f'Mean: {np.mean(user_f1_scores):.3f}')
plt.ylabel('Macro F1-Score')
plt.title('F1-Score Distribution Across Users (LOSO)')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('f1_distribution.png')

with open('results_summary.txt', 'w', encoding='utf-8') as f:
    f.write("Swimming Style Classification - CNN Results\n")
    f.write(f"Samples: {len(X)} windows\n")
    f.write(f"Folds: {len(unique_users)}\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Macro F1: {macro_f1:.4f}\n")
    f.write(f"Baseline: {baseline:.4f}\n")
    f.write(f"Improvement: {(accuracy - baseline)*100:.1f}%\n")