# -*- coding: utf-8 -*-
import shutil
import numpy as np
import cv2
import os

words_list = [
    "A", "B", "C", "D", "E",
    "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q",
    "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z", "0",
    "1", "2", "3", "4", "5",
    "6", "7", "8", "9"
]

con_list = [
    "皖", "沪", "津", "渝", "冀",
    "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣",
    "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云",
    "西", "陕", "甘", "青", "宁",
    "新"
]


def order_points(pts):
    rect = np.zeros((4, 2), dtype='float32')

    s = pts.sum(axis=1)  # 每行像素值进行相加；若axis=0，每列像素值相加
    rect[0] = pts[np.argmin(s)]  # top_left,返回s首个最小值索引，eg.[1,0,2,0],返回值为1
    rect[2] = pts[np.argmax(s)]  # bottom_left,返回s首个最大值索引，eg.[1,0,2,0],返回值为2

    # 分别计算左上角和右下角的离散差值
    diff = np.diff(pts, axis=1)  # 第i+1列减第i列
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # 计算新图片的宽度值，选取水平差值的最大值
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    # 计算新图片的高度值，选取垂直差值的最大值
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # 构建新图片的4个坐标点,左上角为原点
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


if __name__ == "__main__":
    global points
    total = []
    input_dir = r'E:\python test\yolo11\ccpd\ccpd'      # CCPD数据集路径，英文路径
    output_dir = r'E:\python test\yolo11\ccpd\newccpd'  # 保存路径，英文路径

    if os.path.exists(output_dir):
        for filename in os.listdir(output_dir):
            file_path = os.path.join(output_dir, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f'删除 {file_path} 失败. 原因: {e}')
    else:
        os.makedirs(output_dir, exist_ok=True)


    for item in os.listdir(os.path.join(input_dir)):
        img_path = os.path.join(input_dir, item)
        img = cv2.imread(img_path)


        # 解析文件名部分
        parts = item.split('-')
        if len(parts) < 7:
            print(f"文件名格式错误: {item}")
            continue

        _, _, bbox, points_str, label_str, _, _ = parts

        # 解析点坐标
        points = points_str.split('_')
        tmp = points
        points = []
        for p in tmp:
            coords = p.split('&')
            if len(coords) >= 2:
                try:
                    points.append([int(coords[0]), int(coords[1])])
                except ValueError:
                    print(f"坐标解析错误: {p} in {item}")
                    continue

        # 解析车牌标签
        label_parts = label_str.split('_')
        if len(label_parts) < 7:
            print(f"标签格式错误: {label_str} in {item}")
            continue

        try:
            con = con_list[int(label_parts[0])]
            words = [words_list[int(num)] for num in label_parts[1:7]]
            plate_number = con + ''.join(words)
        except (IndexError, ValueError) as e:
            print(f"车牌解析错误: {e} in {item}")
            continue

        line = item + '\t' + plate_number + '\n'
        total.append(line)

        # 还原像素位置
        if len(points) < 4:
            print(f"点坐标不足: {item}")
            continue

        points_np = np.array(points, dtype=np.float32)
        warped = four_point_transform(img, points_np)

        warped = cv2.resize(warped, (240, 80), interpolation=cv2.INTER_CUBIC)


        safe_plate_number = plate_number.encode('utf-8').decode('utf-8')
        save_path = os.path.join(output_dir, safe_plate_number + '.jpg')


        # 检查文件是否已存在，避免覆盖
        counter = 1
        while os.path.exists(save_path):
            save_path = os.path.join(output_dir, f"{safe_plate_number}_{counter}.jpg")
            counter += 1

        success, encoded_image = cv2.imencode('.jpg', warped)
        if success:
            with open(save_path, 'wb') as f:
                f.write(encoded_image.tobytes())
        else:
            print(f"图像编码失败: {save_path}")
