# -*- coding: utf-8 -*-
from tensorflow.keras import layers, models, callbacks, backend as K
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import datetime
import pandas as pd
import random
from sklearn.metrics import confusion_matrix
import seaborn as sns

plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 字符纠错映射表
CONFUSION_MAP = {
    '0': ['O', 'Q'],
    'O': ['0', 'Q'],
    'Q': ['0', 'O'],
    '1': ['I', 'L'],
    'I': ['1', 'L'],
    'L': ['1', 'I'],
    '6': ['9'],
    '9': ['6'],
    'B': ['8'],
    '8': ['B']
}

# 省份简称集合
PROVINCE_CODES = {"京", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
                  "苏", "浙", "皖", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
                  "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"}


def correct_prediction(chars, color):
    corrected = list(chars)
    length = 7 if color == "蓝" else 8

    if len(corrected) > length:
        corrected = corrected[:length]
    elif len(corrected) < length:
        corrected += [''] * (length - len(corrected))

    # 第一位省份简称校验
    if corrected[0] not in PROVINCE_CODES:
        for possible in CONFUSION_MAP.get(corrected[0], []):
            if possible in PROVINCE_CODES:
                corrected[0] = possible
                break

    # 第二位字母校验
    if len(corrected) > 1 and corrected[1]:
        if corrected[1] in ['0', '1', 'O', 'I']:
            for possible in CONFUSION_MAP.get(corrected[1], []):
                if possible in 'ABCDEFGHJKLMNPQRSTUVWXYZ':
                    corrected[1] = possible
                    break

    # 后几位纠错
    for i in range(2, length):
        if corrected[i] in CONFUSION_MAP:
            pass

    return ''.join(corrected)


def image_generator(file_paths, char_dict, color_dict, batch_size=4, augment=False):
    while True:
        batch_X = []
        batch_char_y = []
        batch_color_y = []
        random.shuffle(file_paths)

        for path in file_paths:
            try:
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
                if img is None:
                    print(f"警告：无法读取图片 {path}")
                    continue
                if img.shape != (80, 240, 3):
                    img = cv2.resize(img, (240, 80))
                img = img.astype('float32') / 255.0

                if augment:
                    # 随机旋转
                    angle = random.uniform(-5, 5)
                    h, w = img.shape[:2]
                    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
                    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

                    # 亮度/对比度调整
                    if random.random() > 0.5:
                        alpha = random.uniform(0.8, 1.2)
                        beta = random.uniform(-20, 20)
                        img = cv2.convertScaleAbs(img * 255.0, alpha=alpha, beta=beta) / 255.0

                    # 高斯噪声
                    if random.random() > 0.5:
                        noise = np.random.normal(0, random.uniform(0.01, 0.05), img.shape)
                        img = np.clip(img + noise, 0, 1)

                    # 轻微模糊
                    if random.random() > 0.3:
                        kernel_size = random.choice([3, 5])
                        img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)

                # 解析文件名
                filename = os.path.basename(path)
                if "_" not in filename:
                    print(f"警告：文件名 {filename} 缺少颜色前缀，跳过")
                    continue
                color_part, char_part = filename.split("_", 1)
                if color_part not in color_dict:
                    print(f"警告：颜色 {color_part} 不在颜色字典中，跳过")
                    continue

                # 处理字符标签（蓝牌7+1占位符，绿牌8位）
                if color_part == "蓝":
                    required_len = 7
                    placeholder = char_dict["_"]
                elif color_part == "绿":
                    required_len = 8
                    placeholder = None
                else:
                    continue

                if len(char_part) < required_len:
                    print(f"警告：{color_part}牌字符部分 {char_part} 长度不足{required_len}，跳过")
                    continue

                char_label = []
                valid = True
                for i, char in enumerate(char_part[:required_len]):
                    if char not in char_dict:
                        print(f"警告：{char_part} 第{i + 1}个字符 '{char}' 无效，跳过")
                        valid = False
                        break
                    char_label.append(char_dict[char])
                if not valid:
                    continue

                if color_part == "蓝":
                    char_label.append(placeholder)

                if len(char_label) != 8:
                    continue

                batch_X.append(img)
                batch_char_y.append(char_label)
                batch_color_y.append(color_dict[color_part])

                if len(batch_X) == batch_size:
                    yield np.array(batch_X), [np.array(batch_char_y)[:, i] for i in range(8)] + [
                        np.array(batch_color_y)]
                    batch_X = []
                    batch_char_y = []
                    batch_color_y = []
            except Exception as e:
                print(f"处理图片 {path} 时出错: {str(e)}")


# 核心修改：带掩码的损失函数（屏蔽占位符损失）
def masked_sparse_categorical_crossentropy(placeholder_value):
    def loss(y_true, y_pred):
        # 创建掩码：占位符位置为0，其他位置为1
        mask = K.cast(K.not_equal(y_true, placeholder_value), K.floatx())
        # 计算原始损失
        base_loss = K.sparse_categorical_crossentropy(y_true, y_pred)
        # 应用掩码（屏蔽占位符损失）
        return base_loss * mask

    return loss


def train(epochs, batch_size):
    # 字符字典（占位符"_"对应65）
    char_dict = {"京": 0, "沪": 1, "津": 2, "渝": 3, "冀": 4, "晋": 5, "蒙": 6, "辽": 7, "吉": 8, "黑": 9, "苏": 10,
                 "浙": 11, "皖": 12, "闽": 13, "赣": 14, "鲁": 15, "豫": 16, "鄂": 17, "湘": 18, "粤": 19, "桂": 20,
                 "琼": 21, "川": 22, "贵": 23, "云": 24, "藏": 25, "陕": 26, "甘": 27, "青": 28, "宁": 29, "新": 30,
                 "0": 31, "1": 32, "2": 33, "3": 34, "4": 35, "5": 36, "6": 37, "7": 38, "8": 39, "9": 40,
                 "A": 41, "B": 42, "C": 43, "D": 44, "E": 45, "F": 46, "G": 47, "H": 48, "J": 49, "K": 50,
                 "L": 51, "M": 52, "N": 53, "P": 54, "Q": 55, "R": 56, "S": 57, "T": 58, "U": 59, "V": 60,
                 "W": 61, "X": 62, "Y": 63, "Z": 64, "_": 65}

    color_dict = {"蓝": 0, "绿": 1}
    output_dir = "training_result"
    os.makedirs(output_dir, exist_ok=True)

    # 日志初始化
    log_file = os.path.join(output_dir, "training_log.txt")
    with open(log_file, "w") as f:
        f.write(f"训练开始时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"输出目录: {output_dir}\n")

    # 数据集路径
    path = r"E:\python test\yolo11\ccpd\new_ccpd"
    pic_paths = [os.path.join(path, name) for name in sorted(os.listdir(path)) if
                 name.lower().endswith(('.jpg', '.png'))]
    n = len(pic_paths)
    if n == 0:
        raise ValueError(f"数据集路径 {path} 中未找到图片文件")
    print(f"开始准备 {n} 张图片的生成器...")

    # 划分训练集和验证集
    train_paths, val_paths = train_test_split(pic_paths, test_size=0.2, random_state=42)

    # 创建数据生成器
    train_gen = image_generator(train_paths, char_dict, color_dict, batch_size, augment=True)
    val_gen = image_generator(val_paths, char_dict, color_dict, batch_size)

    # 计算迭代次数
    steps_per_epoch = len(train_paths) // batch_size
    validation_steps = len(val_paths) // batch_size

    # 模型定义
    Input = layers.Input((80, 240, 3))
    x = Input
    # 初始卷积块
    x = layers.Conv2D(filters=32, kernel_size=(3, 3), strides=1, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D(pool_size=(2, 2), padding='same', strides=2)(x)

    # 深度卷积块
    for i in range(4):
        filters = 64 * (2 ** i)
        x = layers.Conv2D(filters=filters, kernel_size=(3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters=filters, kernel_size=(3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool2D(pool_size=(2, 2), padding='same', strides=2)(x)
        x = layers.Dropout(0.3)(x)

    # 分类头
    x = layers.Flatten()(x)
    x = layers.Dense(1024, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    # 8个字符输出
    char_outputs = [layers.Dense(66, activation='softmax', name=f'c{i + 1}')(x) for i in range(8)]
    color_output = layers.Dense(1, activation='sigmoid', name='color')(x)

    model = models.Model(inputs=Input, outputs=char_outputs + [color_output])
    model.summary()
    with open(os.path.join(output_dir, "model_summary.txt"), "w") as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))

    # 核心修改：损失函数配置（第8位使用掩码损失）
    placeholder_value = char_dict["_"]  # 获取占位符的标签值（65）
    losses = {
        **{f'c{i + 1}': 'sparse_categorical_crossentropy' for i in range(7)},  # 前7位正常损失
        'c8': masked_sparse_categorical_crossentropy(placeholder_value),  # 第8位屏蔽占位符损失
        'color': 'binary_crossentropy'
    }
    metrics = {
        **{f'c{i + 1}': 'accuracy' for i in range(8)},
        'color': 'accuracy'
    }

    model.compile(
        optimizer='adam',
        loss=losses,
        metrics=metrics
    )

    # 训练回调
    callbacks_list = [
        callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, 'best_model.h5'),
            monitor='val_c1_accuracy',
            save_best_only=True,
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.CSVLogger(os.path.join(output_dir, 'training_log.csv')),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            verbose=1
        )
    ]

    # 开始训练
    print("开始训练模型...")
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        epochs=epochs,
        callbacks=callbacks_list,
        verbose=1
    )

    # 保存模型与结果分析
    model.save(os.path.join(output_dir, 'final_model.h5'))
    print(f"最终模型已保存到 {os.path.join(output_dir, 'final_model.h5')}")
    plot_training_history(history, output_dir)

    # 验证集分析
    val_samples = np.random.choice(val_paths, min(1000, len(val_paths)), replace=False)
    X_val, y_val, color_labels = [], [], []
    for path in val_samples:
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
            if img.shape != (80, 240, 3):
                img = cv2.resize(img, (240, 80))
            img = img.astype('float32') / 255.0
            filename = os.path.basename(path)
            if "_" in filename:
                color_part, char_part = filename.split("_", 1)
                color_labels.append(color_part)
                if color_part == "蓝" and len(char_part) >= 7:
                    valid_chars = [c for c in char_part[:7] if c in char_dict]
                    if len(valid_chars) == 7:
                        label = [char_dict[c] for c in valid_chars] + [char_dict["_"]]
                        X_val.append(img)
                        y_val.append(label)
                elif color_part == "绿" and len(char_part) >= 8:
                    valid_chars = [c for c in char_part[:8] if c in char_dict]
                    if len(valid_chars) == 8:
                        label = [char_dict[c] for c in valid_chars]
                        X_val.append(img)
                        y_val.append(label)
        except:
            continue
    X_val, y_val = np.array(X_val), np.array(y_val)
    analyze_training_results(history, output_dir, X_val, y_val, char_dict, val_samples, color_dict, color_labels)

    with open(log_file, "a") as f:
        f.write(f"训练结束时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("训练完成!\n")


def resume_training(pretrained_model_path, epochs_to_continue, batch_size):
    # 字符字典
    char_dict = {"京": 0, "沪": 1, "津": 2, "渝": 3, "冀": 4, "晋": 5, "蒙": 6, "辽": 7, "吉": 8, "黑": 9, "苏": 10,
                 "浙": 11, "皖": 12, "闽": 13, "赣": 14, "鲁": 15, "豫": 16, "鄂": 17, "湘": 18, "粤": 19, "桂": 20,
                 "琼": 21, "川": 22, "贵": 23, "云": 24, "藏": 25, "陕": 26, "甘": 27, "青": 28, "宁": 29, "新": 30,
                 "0": 31, "1": 32, "2": 33, "3": 34, "4": 35, "5": 36, "6": 37, "7": 38, "8": 39, "9": 40,
                 "A": 41, "B": 42, "C": 43, "D": 44, "E": 45, "F": 46, "G": 47, "H": 48, "J": 49, "K": 50,
                 "L": 51, "M": 52, "N": 53, "P": 54, "Q": 55, "R": 56, "S": 57, "T": 58, "U": 59, "V": 60,
                 "W": 61, "X": 62, "Y": 63, "Z": 64, "_": 65}

    color_dict = {"蓝": 0, "绿": 1}
    output_dir = "training_result"
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(pretrained_model_path):
        raise FileNotFoundError(f"模型文件 {pretrained_model_path} 不存在")

    # 加载模型时需要指定自定义损失函数
    placeholder_value = char_dict["_"]
    custom_objects = {
        'loss': masked_sparse_categorical_crossentropy(placeholder_value)
    }
    model = models.load_model(pretrained_model_path, custom_objects=custom_objects)
    print(f"已加载预训练模型: {pretrained_model_path}")

    # 数据集准备
    path = r"E:\python test\yolo11\ccpd\new_ccpd"
    pic_paths = [os.path.join(path, name) for name in sorted(os.listdir(path)) if
                 name.lower().endswith(('.jpg', '.png'))]
    if not pic_paths:
        raise ValueError(f"数据集路径 {path} 中未找到图片文件")

    train_paths, val_paths = train_test_split(pic_paths, test_size=0.2, random_state=42)
    train_gen = image_generator(train_paths, char_dict, color_dict, batch_size, augment=True)
    val_gen = image_generator(val_paths, char_dict, color_dict, batch_size)

    steps_per_epoch = len(train_paths) // batch_size
    validation_steps = len(val_paths) // batch_size

    # 训练回调
    callbacks_list = [
        callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, 'best_model.h5'),
            monitor='val_c1_accuracy',
            save_best_only=True,
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.CSVLogger(os.path.join(output_dir, 'training_log.csv'), append=True),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            verbose=1
        )
    ]

    # 继续训练
    print(f"开始继续训练，额外训练 {epochs_to_continue} 轮...")
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        epochs=epochs_to_continue,
        callbacks=callbacks_list,
        verbose=1
    )

    model.save(os.path.join(output_dir, 'final_model.h5'))
    print(f"继续训练后的模型已保存到 {os.path.join(output_dir, 'final_model.h5')}")
    plot_training_history(history, output_dir)

    # 追加日志
    with open(os.path.join(output_dir, "training_log.txt"), "a") as f:
        f.write(f"继续训练结束时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"额外训练轮次: {epochs_to_continue}\n")

    val_samples = np.random.choice(val_paths, min(1000, len(val_paths)), replace=False)
    X_val, y_val, color_labels = [], [], []
    for path in val_samples:
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
            if img.shape != (80, 240, 3):
                img = cv2.resize(img, (240, 80))
            img = img.astype('float32') / 255.0
            filename = os.path.basename(path)
            if "_" in filename:
                color_part, char_part = filename.split("_", 1)
                color_labels.append(color_part)
                if color_part == "蓝" and len(char_part) >= 7:
                    valid_chars = [c for c in char_part[:7] if c in char_dict]
                    if len(valid_chars) == 7:
                        label = [char_dict[c] for c in valid_chars] + [char_dict["_"]]
                        X_val.append(img)
                        y_val.append(label)
                elif color_part == "绿" and len(char_part) >= 8:
                    valid_chars = [c for c in char_part[:8] if c in char_dict]
                    if len(valid_chars) == 8:
                        label = [char_dict[c] for c in valid_chars]
                        X_val.append(img)
                        y_val.append(label)
        except:
            continue
    X_val, y_val = np.array(X_val), np.array(y_val)
    analyze_training_results(history, output_dir, X_val, y_val, char_dict, val_samples, color_dict, color_labels)


def plot_training_history(history, output_dir):
    plt.figure(figsize=(15, 15))
    # 总损失
    plt.subplot(3, 2, 1)
    plt.plot(history.history['loss'], label='训练损失')
    plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('模型损失')
    plt.ylabel('损失')
    plt.xlabel('周期')
    plt.legend()
    plt.grid(True)

    # 第一个字符准确率
    plt.subplot(3, 2, 2)
    plt.plot(history.history['c1_accuracy'], label='训练准确率')
    plt.plot(history.history['val_c1_accuracy'], label='验证准确率')
    plt.title('第一个字符准确率')
    plt.ylabel('准确率')
    plt.xlabel('周期')
    plt.legend()
    plt.grid(True)

    # 第八个字符准确率
    plt.subplot(3, 2, 3)
    plt.plot(history.history['c8_accuracy'], label='训练准确率')
    plt.plot(history.history['val_c8_accuracy'], label='验证准确率')
    plt.title('第八个字符准确率')
    plt.ylabel('准确率')
    plt.xlabel('周期')
    plt.legend()
    plt.grid(True)

    # 平均准确率
    train_acc = np.mean([history.history[f'c{i}_accuracy'] for i in range(1, 9)], axis=0)
    val_acc = np.mean([history.history[f'val_c{i}_accuracy'] for i in range(1, 9)], axis=0)
    plt.subplot(3, 2, 4)
    plt.plot(train_acc, label='训练准确率')
    plt.plot(val_acc, label='验证准确率')
    plt.title('平均字符准确率')
    plt.ylabel('准确率')
    plt.xlabel('周期')
    plt.legend()
    plt.grid(True)

    # 颜色分类准确率
    plt.subplot(3, 2, 5)
    plt.plot(history.history['color_accuracy'], label='训练准确率')
    plt.plot(history.history['val_color_accuracy'], label='验证准确率')
    plt.title('颜色分类准确率')
    plt.ylabel('准确率')
    plt.xlabel('周期')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, title, output_dir, index):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title(f'{title}混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'confusion_matrix_{index}.png'), dpi=150)
    plt.close()


def analyze_training_results(history, output_dir, X_val, y_val, char_dict, val_samples, color_dict, color_labels):
    reverse_char_dict = {v: k for k, v in char_dict.items()}
    reverse_color_dict = {v: k for k, v in color_dict.items()}

    # 保存训练指标
    metrics_file = os.path.join(output_dir, "training_metrics.txt")
    with open(metrics_file, "w") as f:
        best_val_char_acc = max(history.history['val_c1_accuracy'])
        best_char_epoch = np.argmax(history.history['val_c1_accuracy']) + 1
        f.write(f"最佳验证准确率 (第一个字符): {best_val_char_acc:.4f} (周期 {best_char_epoch})\n")

        f.write("\n每个字符的最终验证准确率:\n")
        for i in range(1, 9):
            acc = history.history[f'val_c{i}_accuracy'][-1]
            f.write(f"字符 {i}: {acc:.4f}\n")

        avg_char_acc = np.mean([history.history[f'val_c{i}_accuracy'][-1] for i in range(1, 9)])
        f.write(f"\n平均字符验证准确率: {avg_char_acc:.4f}\n")

        # 颜色指标
        best_val_color_acc = max(history.history['val_color_accuracy'])
        best_color_epoch = np.argmax(history.history['val_color_accuracy']) + 1
        f.write(f"\n最佳颜色验证准确率: {best_val_color_acc:.4f} (周期 {best_color_epoch})\n")
        f.write(f"最终颜色验证准确率: {history.history['val_color_accuracy'][-1]:.4f}\n")
        f.write(f"\n最终验证总损失: {history.history['val_loss'][-1]:.4f}\n")

    # 计算所有预测结果
    all_predictions = []
    all_true = []
    correct_before = 0
    correct_after = 0
    total = len(X_val)

    # 绘制预测样例
    plt.figure(figsize=(15, 12))
    sample_indices = np.random.choice(len(X_val), 8, replace=False) if len(X_val) > 8 else range(len(X_val))

    for idx in range(len(X_val)):
        img = X_val[idx]
        true_char_labels = y_val[idx]
        true_color = color_labels[idx] if idx < len(color_labels) else "未知"

        # 解析真实字符
        true_chars = ''.join([reverse_char_dict[label] for label in true_char_labels])
        if true_color == "蓝":
            true_chars = true_chars[:7]
        else:
            true_chars = true_chars[:8]

        # 模型预测
        predictions = history.model.predict(np.expand_dims(img, axis=0))
        char_predictions = predictions[:8]
        color_prediction = predictions[8]

        # 解析预测结果
        pred_char_labels = [np.argmax(pred[0]) for pred in char_predictions]
        pred_color_idx = 1 if color_prediction[0] > 0.5 else 0
        pred_color = reverse_color_dict[pred_color_idx]

        # 预测字符处理
        pred_chars_before = ''.join([reverse_char_dict[label] for label in pred_char_labels])
        if pred_color == "蓝":
            pred_chars_before = pred_chars_before[:7]
        else:
            pred_chars_before = pred_chars_before[:8]

        # 应用纠错机制
        pred_chars_after = correct_prediction(pred_chars_before, pred_color)

        # 记录是否正确
        if pred_chars_before == true_chars:
            correct_before += 1
        if pred_chars_after == true_chars:
            correct_after += 1

        # 收集混淆矩阵数据
        all_true.append(true_char_labels)
        all_predictions.append(pred_char_labels)

        # 绘制样例
        if idx in sample_indices:
            i = sample_indices.tolist().index(idx)
            plt.subplot(3, 4, i + 1)
            plt.imshow(img)
            plt.title(
                f"真实: {true_color} {true_chars}\n预测: {pred_color} {pred_chars_before}\n纠错后: {pred_chars_after}",
                fontsize=8
            )
            plt.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'prediction_examples.png'), dpi=150)
    plt.close()

    # 输出纠错效果
    with open(metrics_file, "a") as f:
        f.write(f"\n纠错机制效果:\n")
        f.write(f"纠错前准确率: {correct_before / total:.4f} ({correct_before}/{total})\n")
        f.write(f"纠错后准确率: {correct_after / total:.4f} ({correct_after}/{total})\n")
        f.write(f"提升幅度: {(correct_after - correct_before) / total:.4f}\n")

    # 生成混淆矩阵
    all_true = np.array(all_true)
    all_predictions = np.array(all_predictions)
    class_names = [k for k, v in sorted(char_dict.items(), key=lambda x: x[1])]

    for i in range(8):
        if i == 7:
            mask = [true_label[i] != char_dict["_"] for true_label in all_true]
            y_true = all_true[mask, i]
            y_pred = all_predictions[mask, i]
        else:
            y_true = all_true[:, i]
            y_pred = all_predictions[:, i]

        unique_labels = np.unique(np.concatenate([y_true, y_pred]))
        unique_names = [class_names[label] for label in unique_labels]

        plot_confusion_matrix(
            y_true, y_pred,
            unique_names,
            f'第{i + 1}个字符',
            output_dir,
            i + 1
        )

    # 保存Excel日志
    try:
        log_df = pd.read_csv(os.path.join(output_dir, 'training_log.csv'))
        log_df.to_excel(os.path.join(output_dir, 'training_log.xlsx'), index=False)
    except Exception as e:
        print(f"保存Excel日志时出错: {str(e)}，可通过 'pip install openpyxl' 解决")


if __name__ == '__main__':
    # train(epochs=20, batch_size=8)
    resume_training(
        pretrained_model_path="training_result/best_model.h5",
        epochs_to_continue=100,
        batch_size=8
    )