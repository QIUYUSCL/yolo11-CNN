# -*- coding: utf-8 -*-
import os
import sys
import tensorflow as tf
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QMainWindow, QFileDialog
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage, QPixmap

from ALPR_predict import cnn_predict

tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
from tensorflow import keras
from plate_align import refine_corners_with_contours, four_point_transform
from ultralytics import YOLO

sys.path.append('ui')
from ui.mainui import Ui_MainWindow


class VideoProcessingThread(QThread):
    """视频处理线程，异步读取和处理视频帧"""
    frame_processed = Signal(np.ndarray)  # 发送处理后的帧到UI

    def __init__(self, video_path, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.running = False
        self.parent = parent  # 主窗口引用
        self.cap = None  # 视频捕获对象（用于暂停后恢复）

    def run(self):
        self.running = True
        self.cap = cv2.VideoCapture(self.video_path)

        # 恢复暂停位置
        if hasattr(self.parent, 'video_position') and self.parent.video_position > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.parent.video_position)

        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break  # 视频结束

            # 保存当前帧位置
            self.parent.video_position = self.cap.get(cv2.CAP_PROP_POS_FRAMES)

            # 处理帧并发送到UI
            processed_frame = self.parent.process_single_frame(frame)
            self.frame_processed.emit(processed_frame)
            cv2.waitKey(30)  # 控制帧率 (~33 FPS)

        self.cap.release()
        self.running = False

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()


class LPRWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        # 模型初始化
        self.model = YOLO(model='best.pt')
        self.cnn = keras.models.load_model('training_results/best_model.h5')
        self.model.predict(np.zeros((48, 48, 3)))  # 模型预热
        cnn_predict(self.cnn, [np.zeros((80, 240, 3))])
        self.weight = 0.975

        # 视频状态变量
        self.video_paused = False  # 暂停标记
        self.video_position = 0  # 视频当前帧位置
        self.is_video = False
        self.video_thread = None
        self.source = None  # 当前文件路径

        self.yolo_init()

    def yolo_init(self):
        """初始化按钮事件绑定"""
        self.pushButton_UploadImg.clicked.connect(self.open_src_file)
        self.pushButton_DetectPlate.clicked.connect(self.toggle_video_processing)  # 视频暂停/继续
        self.pushButton_RecognizePlate.clicked.connect(self.carNumber_predict)
        self.pushButton_Clear.clicked.connect(self.stop)

    def toggle_video_processing(self):
        """切换视频处理状态（开始/暂停）"""
        if not self.is_video or not hasattr(self, 'source'):
            self.img_predict()  # 非视频文件走图像检测逻辑
            return

        if not self.video_thread or not self.video_thread.isRunning():
            # 启动/恢复视频处理
            self.video_paused = False
            self.pushButton_DetectPlate.setText("暂停处理")
            self.video_thread = VideoProcessingThread(self.source, self)
            self.video_thread.frame_processed.connect(
                lambda frame: self.show_image(frame, self.label_input, 'img')
            )
            self.video_thread.start()
        else:
            # 暂停视频处理
            self.video_paused = True
            self.pushButton_DetectPlate.setText("继续处理")
            self.video_thread.stop()

    def open_src_file(self):
        """打开文件对话框选择图片/视频"""
        name, _ = QFileDialog.getOpenFileName(
            self, '选择文件', 'test_images',
            "媒体文件(*.mp4 *.mkv *.avi *.flv *.jpg *.png)"
        )
        if name:
            self.source = name
            self.stop()  # 停止当前处理
            print(f'Loaded file：{os.path.basename(name)}')

            # 重置按钮文本
            self.pushButton_DetectPlate.setText("车牌定位")

            # 判断文件类型
            video_ext = ('.mp4', '.mkv', '.avi', '.flv')
            self.is_video = name.lower().endswith(video_ext)

            if self.is_video:
                self.label_input.setText("已加载视频，请点击「车牌定位」开始处理")
                self.video_position = 0  # 重置视频位置
            else:
                self.show_image(name, self.label_input, 'path')  # 显示图像

    @staticmethod
    def show_image(img, label, flag):
        """在QLabel上显示图像（支持路径或numpy数组）"""
        try:
            if flag == "path":
                img_src = cv2.imdecode(np.fromfile(img, dtype=np.uint8), -1)
            else:
                img_src = img  # 直接使用numpy数组

            ih, iw, _ = img_src.shape
            w = label.geometry().width()
            h = label.geometry().height()
            label.setFixedSize(w, h)

            # 等比例缩放
            if iw / w > ih / h:
                scal = w / iw
                nw, nh = w, int(scal * ih)
            else:
                scal = h / ih
                nw, nh = int(scal * iw), h

            img_src_ = cv2.resize(img_src, (nw, nh))
            frame = cv2.cvtColor(img_src_, cv2.COLOR_BGR2RGB)
            qimg = QImage(frame.data, frame.shape[1], frame.shape[0],
                          frame.shape[2] * frame.shape[1], QImage.Format_RGB888)
            label.setPixmap(QPixmap.fromImage(qimg))

        except Exception as e:
            print(repr(e))

    def process_single_frame(self, frame):
        """处理单帧视频画面"""
        try:
            # 车牌检测
            result = next(iter(self.model.predict(source=frame, show=False, save=False)))
            if len(result.boxes) == 0:
                return frame  # 未检测到车牌，返回原图

            # 边界框与矫正
            bbox = result.boxes.xyxy[0].tolist()
            x_min, y_min, x_max, y_max = bbox
            initial_corners = np.array([
                [x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]
            ], dtype="float32")

            refined_corners = refine_corners_with_contours(frame, initial_corners, result, self.weight)
            self.roi_img, self.warped_img = four_point_transform(frame, refined_corners)

            # 更新矫正后车牌显示
            self.show_image(self.roi_img, self.label_chepai, 'img')
            self.carNumber_predict()  # 识别字符

            return result.plot()  # 返回带边界框的帧

        except Exception as e:
            print(f"帧处理错误: {str(e)}")
            return frame

    def img_predict(self):
        """图像检测入口（仅处理图像文件）"""
        if not hasattr(self, 'source'):
            self.label_input.setText("请先上传图像或视频")
            return

        if not self.is_video:  # 仅处理图像
            try:
                image = cv2.imread(self.source)
                if image is None:
                    raise ValueError(f"无法读取图像: {self.source}")

                results = self.model.predict(source=image, show=False, save=False)
                result = next(iter(results))

                if len(result.boxes) == 0:
                    self.label_input.setText("未检测到车牌")
                    return

                # 边界框处理
                bbox = result.boxes.xyxy[0].tolist()
                x_min, y_min, x_max, y_max = bbox
                initial_corners = np.array([
                    [x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]
                ], dtype="float32")

                # 显示检测结果
                image_box = result.plot()
                self.show_image(image_box, self.label_input, 'img')

                # 矫正车牌
                refined_corners = refine_corners_with_contours(image, initial_corners, result, self.weight)
                self.roi_img, self.warped_img = four_point_transform(image, refined_corners)
                self.show_image(self.roi_img, self.label_chepai, 'img')

            except Exception as e:
                print(f"预测过程中发生错误: {e}")
                self.label_input.setText("图像检测失败，请重试")

    def carNumber_predict(self):
        """车牌字符识别"""
        if not hasattr(self, 'warped_img'):
            self.label_carNumber.setText("请先检测车牌")
            return

        lpr_results = cnn_predict(self.cnn, self.warped_img)
        if not lpr_results:
            self.label_carNumber.setText("未识别到车牌")
        else:
            plate_text = lpr_results[0][1]
            self.label_carNumber.setText(plate_text)

    def stop(self):
        """停止所有处理并清空界面"""
        # 停止视频线程
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            self.video_thread.wait()

        # 重置状态
        self.label_input.clear()
        self.label_chepai.clear()
        self.label_carNumber.clear()
        self.is_video = False
        self.video_paused = False
        self.pushButton_DetectPlate.setText("车牌定位")  # 重置按钮文本


if __name__ == "__main__":
    app = QApplication(sys.argv)
    Home = LPRWindow()
    Home.show()
    sys.exit(app.exec())