import os
import shutil
import random
from tqdm import tqdm

random.seed(0)

def split_data(file_path, label_path, new_file_path, train_rate, val_rate, test_rate, max_samples=50000):
    # 读取文件列表并限制最大数量
    each_class_image = sorted(os.listdir(file_path))[:max_samples]
    each_class_label = sorted(os.listdir(label_path))[:max_samples]

    # 检查图像和标签数量是否一致
    if len(each_class_image) != len(each_class_label):
        raise ValueError("图像和标签数量不一致，请检查数据是否一一对应。")

    # 打包数据并打乱顺序
    data = list(zip(each_class_image, each_class_label))
    random.shuffle(data)
    each_class_image, each_class_label = zip(*data)

    total = len(each_class_image)
    train_count = int(train_rate * total)
    val_count = int(val_rate * total)

    train_images = each_class_image[:train_count]
    val_images = each_class_image[train_count:train_count + val_count]
    test_images = each_class_image[train_count + val_count:]

    train_labels = each_class_label[:train_count]
    val_labels = each_class_label[train_count:train_count + val_count]
    test_labels = each_class_label[train_count + val_count:]

    def copy_files(images, labels, subset):
        img_dst = os.path.join(new_file_path, subset, "images")
        label_dst = os.path.join(new_file_path, subset, "labels")
        os.makedirs(img_dst, exist_ok=True)
        os.makedirs(label_dst, exist_ok=True)

        print(f"正在复制 {subset} 数据：")
        for img_file, label_file in tqdm(zip(images, labels), total=len(images), ncols=80):
            shutil.copy(os.path.join(file_path, img_file), os.path.join(img_dst, img_file))
            shutil.copy(os.path.join(label_path, label_file), os.path.join(label_dst, label_file))

    copy_files(train_images, train_labels, "train")
    copy_files(val_images, val_labels, "val")
    copy_files(test_images, test_labels, "test")

    print(f"\n数据划分完成：共 {total} 个样本（训练 {len(train_images)}，验证 {len(val_images)}，测试 {len(test_images)}）")

if __name__ == '__main__':
    file_path = r"E:\python test\yolo11\ccpd\images"
    label_path = r"E:\python test\yolo11\ccpd\labels"
    new_file_path = r"E:\python test\yolo11\ccpd\ImageSets"
    split_data(file_path, label_path, new_file_path, train_rate=0.7, val_rate=0.2, test_rate=0.1, max_samples=50000)
