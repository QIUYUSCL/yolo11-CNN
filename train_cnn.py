# -*- coding: utf-8 -*-
from tensorflow.keras import layers, losses, models, callbacks
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import datetime
import pandas as pd
import random  # 用于打乱数据顺序

plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号


def image_generator(file_paths, char_dict, batch_size=4, augment=False):
    """动态加载图片生成器，支持数据增强和标签验证"""
    while True:
        batch_X = []
        batch_y = []
        random.shuffle(file_paths)  # 打乱数据顺序

        for path in file_paths:
            try:
                # 读取并预处理图片
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
                if img is None:
                    print(f"警告：无法读取图片 {path}")
                    continue
                if img.shape != (80, 240, 3):
                    img = cv2.resize(img, (240, 80))
                img = img.astype('float32') / 255.0  # 归一化到[0,1]

                # 数据增强（仅训练集使用）
                if augment:
                    # 随机水平翻转
                    if random.random() > 0.5:
                        img = cv2.flip(img, 1)
                    # 随机小角度旋转(-5°~5°)
                    angle = random.uniform(-5, 5)
                    h, w = img.shape[:2]
                    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
                    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

                # 解析并验证标签（前7个字符）
                filename = os.path.basename(path)
                if len(filename) < 7:
                    print(f"警告：文件名 {filename} 长度不足7个字符，跳过")
                    continue
                label = []
                valid = True
                for i, char in enumerate(filename[:7]):
                    if char not in char_dict:
                        print(f"警告：{filename} 第{i + 1}个字符 '{char}' 不在字符字典中，跳过")
                        valid = False
                        break
                    label.append(char_dict[char])
                if not valid or len(label) != 7:
                    continue

                batch_X.append(img)
                batch_y.append(label)

                # 批次满时返回数据
                if len(batch_X) == batch_size:
                    yield np.array(batch_X), [np.array(batch_y)[:, i] for i in range(7)]
                    batch_X = []
                    batch_y = []
            except Exception as e:
                print(f"处理图片 {path} 时出错: {str(e)}")


def train(epochs, batch_size):
    # 字符字典（包含所有可能出现的字符）
    char_dict = {"京": 0, "沪": 1, "津": 2, "渝": 3, "冀": 4, "晋": 5, "蒙": 6, "辽": 7, "吉": 8, "黑": 9, "苏": 10,
                 "浙": 11, "皖": 12, "闽": 13, "赣": 14, "鲁": 15, "豫": 16, "鄂": 17, "湘": 18, "粤": 19, "桂": 20,
                 "琼": 21, "川": 22, "贵": 23, "云": 24, "藏": 25, "陕": 26, "甘": 27, "青": 28, "宁": 29, "新": 30,
                 "0": 31, "1": 32, "2": 33, "3": 34, "4": 35, "5": 36, "6": 37, "7": 38, "8": 39, "9": 40,
                 "A": 41, "B": 42, "C": 43, "D": 44, "E": 45, "F": 46, "G": 47, "H": 48, "J": 49, "K": 50,
                 "L": 51, "M": 52, "N": 53, "P": 54, "Q": 55, "R": 56, "S": 57, "T": 58, "U": 59, "V": 60,
                 "W": 61, "X": 62, "Y": 63, "Z": 64}

    output_dir = "training_result"
    os.makedirs(output_dir, exist_ok=True)

    # 日志初始化
    log_file = os.path.join(output_dir, "training_log.txt")
    with open(log_file, "w") as f:
        f.write(f"训练开始时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"输出目录: {output_dir}\n")

    # 数据集路径与准备
    path = r"E:\python test\yolo11\ccpd\newccpd"
    pic_paths = [os.path.join(path, name) for name in sorted(os.listdir(path)) if
                 name.lower().endswith(('.jpg', '.png'))]
    n = len(pic_paths)
    if n == 0:
        raise ValueError(f"数据集路径 {path} 中未找到图片文件")
    print(f"开始准备 {n} 张图片的生成器...")

    # 划分训练集和验证集（8:2）
    train_paths, val_paths = train_test_split(pic_paths, test_size=0.2, random_state=42)

    # 创建数据生成器（训练集启用增强）
    train_gen = image_generator(train_paths, char_dict, batch_size, augment=True)
    val_gen = image_generator(val_paths, char_dict, batch_size)

    # 计算迭代次数
    steps_per_epoch = len(train_paths) // batch_size
    validation_steps = len(val_paths) // batch_size

    # 模型定义（增强特征提取能力）
    Input = layers.Input((80, 240, 3))
    x = Input
    # 初始卷积块
    x = layers.Conv2D(filters=32, kernel_size=(3, 3), strides=1, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)  # 批量归一化加速收敛
    x = layers.MaxPool2D(pool_size=(2, 2), padding='same', strides=2)(x)

    # 深度卷积块（4组，逐步增加滤波器数量）
    for i in range(4):  # 原3组，增加1组提升特征提取
        filters = 64 * (2 ** i)  # 滤波器数量：64, 128, 256, 512
        x = layers.Conv2D(filters=filters, kernel_size=(3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters=filters, kernel_size=(3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool2D(pool_size=(2, 2), padding='same', strides=2)(x)
        x = layers.Dropout(0.3)(x)  # 降低dropout防止欠拟合（原0.5）

    # 分类头
    x = layers.Flatten()(x)
    x = layers.Dense(1024, activation='relu')(x)  # 新增全连接层增强特征整合
    x = layers.Dropout(0.3)(x)
    # 修复：每个Dense层需调用(x)生成输出张量，而非仅定义层对象
    Output = [layers.Dense(65, activation='softmax', name=f'c{i + 1}')(x) for i in range(7)]  # 7个字符输出
    model = models.Model(inputs=Input, outputs=Output)
    model.summary()
    with open(os.path.join(output_dir, "model_summary.txt"), "w") as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))

    # 编译模型
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # 训练回调（调整早停耐心值）
    callbacks_list = [
        callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, 'best_model.h5'),
            monitor='val_c1_accuracy',
            save_best_only=True,
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,  # 原5，增加耐心值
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
    X_val, y_val = [], []
    for path in val_samples:
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
            if img.shape != (80, 240, 3):
                img = cv2.resize(img, (240, 80))
            img = img.astype('float32') / 255.0
            filename = os.path.basename(path)
            label = [char_dict[char] for char in filename[:7] if char in char_dict]
            if len(label) == 7:
                X_val.append(img)
                y_val.append(label)
        except:
            continue
    X_val, y_val = np.array(X_val), np.array(y_val)
    analyze_training_results(history, output_dir, X_val, y_val, char_dict)

    with open(log_file, "a") as f:
        f.write(f"训练结束时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("训练完成!\n")


def plot_training_history(history, output_dir):
    """绘制训练历史曲线（损失、准确率）"""
    plt.figure(figsize=(15, 10))
    # 总损失
    plt.subplot(2, 2, 1)
    plt.plot(history.history['loss'], label='训练损失')
    plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('模型损失')
    plt.ylabel('损失')
    plt.xlabel('周期')
    plt.legend()
    plt.grid(True)

    # 第一个字符准确率
    plt.subplot(2, 2, 2)
    plt.plot(history.history['c1_accuracy'], label='训练准确率')
    plt.plot(history.history['val_c1_accuracy'], label='验证准确率')
    plt.title('第一个字符准确率')
    plt.ylabel('准确率')
    plt.xlabel('周期')
    plt.legend()
    plt.grid(True)

    # 第七个字符准确率
    plt.subplot(2, 2, 3)
    plt.plot(history.history['c7_accuracy'], label='训练准确率')
    plt.plot(history.history['val_c7_accuracy'], label='验证准确率')
    plt.title('第七个字符准确率')
    plt.ylabel('准确率')
    plt.xlabel('周期')
    plt.legend()
    plt.grid(True)

    # 平均准确率
    train_acc = np.mean([history.history[f'c{i}_accuracy'] for i in range(1, 8)], axis=0)
    val_acc = np.mean([history.history[f'val_c{i}_accuracy'] for i in range(1, 8)], axis=0)
    plt.subplot(2, 2, 4)
    plt.plot(train_acc, label='训练准确率')
    plt.plot(val_acc, label='验证准确率')
    plt.title('平均字符准确率')
    plt.ylabel('准确率')
    plt.xlabel('周期')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=150)
    plt.close()


def analyze_training_results(history, output_dir, X_val, y_val, char_dict):
    """分析训练结果，生成预测样例和指标文件"""
    reverse_char_dict = {v: k for k, v in char_dict.items()}

    # 保存训练指标
    metrics_file = os.path.join(output_dir, "training_metrics.txt")
    with open(metrics_file, "w") as f:
        best_val_acc = max(history.history['val_c1_accuracy'])
        best_epoch = np.argmax(history.history['val_c1_accuracy']) + 1
        f.write(f"最佳验证准确率 (第一个字符): {best_val_acc:.4f} (周期 {best_epoch})\n")

        f.write("\n每个字符的最终验证准确率:\n")
        for i in range(1, 8):
            acc = history.history[f'val_c{i}_accuracy'][-1]
            f.write(f"字符 {i}: {acc:.4f}\n")

        avg_acc = np.mean([history.history[f'val_c{i}_accuracy'][-1] for i in range(1, 8)])
        f.write(f"\n平均验证准确率: {avg_acc:.4f}\n")
        f.write(f"最终验证损失: {history.history['val_loss'][-1]:.4f}\n")

    # 绘制预测样例
    plt.figure(figsize=(15, 10))
    sample_indices = np.random.choice(len(X_val), 10, replace=False) if len(X_val) > 10 else range(len(X_val))
    for i, idx in enumerate(sample_indices):
        img = X_val[idx]
        true_labels = y_val[idx]
        predictions = history.model.predict(np.expand_dims(img, axis=0))
        pred_labels = [np.argmax(pred[0]) for pred in predictions]
        true_chars = ''.join([reverse_char_dict[label] for label in true_labels])
        pred_chars = ''.join([reverse_char_dict[label] for label in pred_labels])

        plt.subplot(2, 5, i + 1)
        plt.imshow(img)
        plt.title(f"真实: {true_chars}\n预测: {pred_chars}", fontsize=10)
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'prediction_examples.png'), dpi=150)
    plt.close()

    # 尝试保存Excel日志（需安装openpyxl）
    try:
        log_df = pd.read_csv(os.path.join(output_dir, 'training_log.csv'))
        log_df.to_excel(os.path.join(output_dir, 'training_log.xlsx'), index=False)
    except Exception as e:
        print(f"保存Excel日志时出错: {str(e)}，可通过 'pip install openpyxl' 解决")


if __name__ == '__main__':
    # 训练参数（可根据GPU内存调整batch_size）
    train(epochs=40, batch_size=4)  # 批次大小从4增至8（若GPU内存不足可改回4）