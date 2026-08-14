import sys
import cv2
import torch
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QComboBox, 
                             QSlider, QCheckBox, QFileDialog, QProgressBar, 
                             QTextEdit, QGroupBox, QFrame, QSplitter, 
                             QTabWidget, QStatusBar, QToolBar, QMessageBox)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QProcess, QSize
from PyQt5.QtGui import QImage, QPixmap, QFont, QIcon, QPalette, QColor
import os
from datetime import datetime
from pathlib import Path
import shutil


class VideoPlayThread(QThread):
    change_pixmap_signal = pyqtSignal(QImage)
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    finished_signal = pyqtSignal()
    fps_signal = pyqtSignal(float)

    def __init__(self):
        super().__init__()
        self._run_flag = False
        self.video_path = None
        self.frame_count = 0
        self.start_time = None

    def set_video(self, video_path):
        self.video_path = video_path

    def run(self):
        if not self.video_path or not os.path.exists(self.video_path):
            self.log_signal.emit("[错误] 请先选择有效的视频文件")
            return

        self._run_flag = True
        self.frame_count = 0
        self.start_time = datetime.now()
        
        cap = cv2.VideoCapture(self.video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        self.log_signal.emit(f"[信息] 正在播放视频: {os.path.basename(self.video_path)}")

        while self._run_flag and cap.isOpened():
            ret, frame = cap.read()
            if ret:
                self.frame_count += 1
                progress = int((self.frame_count / total_frames) * 100)
                self.progress_signal.emit(progress)

                if self.frame_count % 30 == 0:
                    elapsed = (datetime.now() - self.start_time).total_seconds()
                    if elapsed > 0:
                        current_fps = self.frame_count / elapsed
                        self.fps_signal.emit(current_fps)

                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.change_pixmap_signal.emit(qt_image)

                self.msleep(int(1000 / fps))
            else:
                break

        cap.release()
        self.finished_signal.emit()

    def stop(self):
        self._run_flag = False
        self.wait()


class ProfessionalDetectionGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.video_thread = VideoPlayThread()
        self.video_thread.change_pixmap_signal.connect(self.update_image)
        self.video_thread.log_signal.connect(self.add_log)
        self.video_thread.progress_signal.connect(self.update_progress)
        self.video_thread.finished_signal.connect(self.on_video_finished)
        self.video_thread.fps_signal.connect(self.update_fps)
        
        self.process = None
        self.output_video = None
        self.is_detecting = False
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("YOLOv5 + DeepSORT 智能目标检测系统")
        self.setGeometry(100, 100, 1500, 950)
        self.setMinimumSize(1200, 800)

        self.create_status_bar()
        self.create_central_widget()

    def create_status_bar(self):
        self.status_bar = QStatusBar()
        self.status_bar.setStyleSheet("""
            QStatusBar {
                background-color: #2c3e50;
                color: white;
                padding: 3px;
                font-size: 12px;
            }
        """)
        
        self.status_label = QLabel("就绪")
        self.fps_label = QLabel("FPS: --")
        self.fps_label.setStyleSheet("color: #2ecc71; margin-left: 20px;")
        
        self.status_bar.addWidget(self.status_label)
        self.status_bar.addPermanentWidget(self.fps_label)
        self.setStatusBar(self.status_bar)

    def create_central_widget(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        left_panel = self.create_left_panel()
        right_panel = self.create_right_panel()

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([400, 1100])

        main_layout.addWidget(splitter)

    def create_left_panel(self):
        panel = QFrame()
        panel.setStyleSheet("""
            QFrame {
                background-color: white;
                border-radius: 8px;
            }
        """)
        panel.setFrameShape(QFrame.StyledPanel)
        panel.setMaximumWidth(420)

        layout = QVBoxLayout(panel)
        layout.setSpacing(15)
        layout.setContentsMargins(15, 15, 15, 15)

        title_label = QLabel("🎯 控制面板")
        title_label.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        title_label.setStyleSheet("color: #2c3e50; padding: 5px;")
        layout.addWidget(title_label)

        file_group = self.create_file_group()
        model_group = self.create_model_group()
        params_group = self.create_params_group()
        control_group = self.create_control_group()

        layout.addWidget(file_group)
        layout.addWidget(model_group)
        layout.addWidget(params_group)
        layout.addWidget(control_group)
        layout.addStretch()

        return panel

    def create_file_group(self):
        group = QGroupBox("📁 文件选择")
        group.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        group.setStyleSheet("""
            QGroupBox {
                border: 2px solid #3498db;
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 10px;
                font-weight: bold;
                color: #2c3e50;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 8px 0 8px;
            }
        """)

        layout = QVBoxLayout()
        layout.setSpacing(10)

        self.video_label = QLabel("视频文件:")
        self.video_label.setStyleSheet("color: #34495e; font-weight: 500;")
        
        self.video_path_label = QLabel("未选择")
        self.video_path_label.setStyleSheet("""
            QLabel {
                color: #7f8c8d;
                background-color: #ecf0f1;
                padding: 8px;
                border-radius: 4px;
            }
        """)
        self.video_path_label.setWordWrap(True)

        self.select_video_btn = QPushButton("📂 选择视频文件")
        self.select_video_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #3498db, stop:1 #2980b9);
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2980b9, stop:1 #21618c);
            }
            QPushButton:pressed {
                background: #1a5276;
            }
        """)
        self.select_video_btn.clicked.connect(self.select_video)

        layout.addWidget(self.video_label)
        layout.addWidget(self.video_path_label)
        layout.addWidget(self.select_video_btn)
        group.setLayout(layout)

        return group

    def create_model_group(self):
        group = QGroupBox("🤖 模型选择")
        group.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        group.setStyleSheet("""
            QGroupBox {
                border: 2px solid #9b59b6;
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 10px;
                font-weight: bold;
                color: #2c3e50;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 8px 0 8px;
            }
        """)

        layout = QVBoxLayout()
        layout.setSpacing(10)

        self.model_combo = QComboBox()
        self.model_combo.addItems(["yolov5s.pt (快速)", "yolov5m.pt (平衡)", "yolov5l.pt (精确)", "yolov5x.pt (最精确)"])
        self.model_combo.setStyleSheet("""
            QComboBox {
                padding: 10px;
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                font-size: 13px;
                background-color: white;
            }
            QComboBox:hover {
                border-color: #9b59b6;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox::down-arrow {
                width: 20px;
                height: 20px;
            }
        """)

        layout.addWidget(self.model_combo)
        group.setLayout(layout)

        return group

    def create_params_group(self):
        group = QGroupBox("⚙️ 检测参数")
        group.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        group.setStyleSheet("""
            QGroupBox {
                border: 2px solid #f39c12;
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 10px;
                font-weight: bold;
                color: #2c3e50;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 8px 0 8px;
            }
        """)

        layout = QVBoxLayout()
        layout.setSpacing(12)

        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("置信度阈值:"))
        
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setMinimum(1)
        self.conf_slider.setMaximum(100)
        self.conf_slider.setValue(25)
        self.conf_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                height: 8px;
                background: #ecf0f1;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                width: 22px;
                height: 22px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #f39c12, stop:1 #e67e22);
                border-radius: 11px;
                margin: -7px 0;
            }
            QSlider::handle:horizontal:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #e67e22, stop:1 #d35400);
            }
        """)
        
        self.conf_label = QLabel("0.25")
        self.conf_label.setStyleSheet("""
            QLabel {
                background-color: #f39c12;
                color: white;
                padding: 5px 12px;
                border-radius: 4px;
                font-weight: bold;
                min-width: 40px;
            }
        """)
        self.conf_label.setAlignment(Qt.AlignCenter)
        
        self.conf_slider.valueChanged.connect(self.update_confidence)
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_label)

        self.show_bbox_cb = QCheckBox("🟩 显示边界框")
        self.show_bbox_cb.setChecked(True)
        self.show_bbox_cb.setStyleSheet("""
            QCheckBox {
                font-size: 13px;
                color: #2c3e50;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 20px;
                height: 20px;
                border: 2px solid #bdc3c7;
                border-radius: 4px;
                background-color: white;
            }
            QCheckBox::indicator:hover {
                border-color: #27ae60;
            }
            QCheckBox::indicator:checked {
                background-color: #27ae60;
                border-color: #27ae60;
            }
        """)

        self.show_label_cb = QCheckBox("🏷️ 显示标签")
        self.show_label_cb.setChecked(True)
        self.show_label_cb.setStyleSheet(self.show_bbox_cb.styleSheet())

        self.show_track_cb = QCheckBox("📍 显示跟踪轨迹")
        self.show_track_cb.setChecked(True)
        self.show_track_cb.setStyleSheet(self.show_bbox_cb.styleSheet())

        layout.addLayout(conf_layout)
        layout.addWidget(self.show_bbox_cb)
        layout.addWidget(self.show_label_cb)
        layout.addWidget(self.show_track_cb)
        group.setLayout(layout)

        return group

    def create_control_group(self):
        group = QGroupBox("🎮 操作控制")
        group.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        group.setStyleSheet("""
            QGroupBox {
                border: 2px solid #27ae60;
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 10px;
                font-weight: bold;
                color: #2c3e50;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 8px 0 8px;
            }
        """)

        layout = QVBoxLayout()
        layout.setSpacing(10)

        self.start_btn = QPushButton("▶️ 开始检测")
        self.start_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2ecc71, stop:1 #27ae60);
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #27ae60, stop:1 #1e8449);
            }
            QPushButton:pressed {
                background: #196f3d;
            }
            QPushButton:disabled {
                background: #bdc3c7;
            }
        """)
        self.start_btn.clicked.connect(self.start_detection)
        self.start_btn.setEnabled(False)

        self.view_btn = QPushButton("👁️ 查看结果")
        self.view_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #3498db, stop:1 #2980b9);
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2980b9, stop:1 #1f618d);
            }
            QPushButton:pressed {
                background: #1a5276;
            }
            QPushButton:disabled {
                background: #bdc3c7;
            }
        """)
        self.view_btn.clicked.connect(self.view_result)
        self.view_btn.setEnabled(False)

        self.preview_btn = QPushButton("🎬 预览原视频")
        self.preview_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #9b59b6, stop:1 #8e44ad);
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #8e44ad, stop:1 #6c3483);
            }
            QPushButton:pressed {
                background: #5b2c6f;
            }
            QPushButton:disabled {
                background: #bdc3c7;
            }
        """)
        self.preview_btn.clicked.connect(self.preview_video)
        self.preview_btn.setEnabled(False)

        self.stop_btn = QPushButton("⏹️ 停止")
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #e74c3c, stop:1 #c0392b);
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #c0392b, stop:1 #922b21);
            }
            QPushButton:pressed {
                background: #7b241c;
            }
            QPushButton:disabled {
                background: #bdc3c7;
            }
        """)
        self.stop_btn.clicked.connect(self.stop_all)
        self.stop_btn.setEnabled(False)

        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                text-align: center;
                height: 28px;
                font-size: 13px;
                font-weight: bold;
                color: #2c3e50;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #2ecc71, stop:1 #27ae60);
                border-radius: 4px;
            }
        """)
        self.progress_bar.setValue(0)

        layout.addWidget(self.start_btn)
        layout.addWidget(self.view_btn)
        layout.addWidget(self.preview_btn)
        layout.addWidget(self.stop_btn)
        layout.addWidget(self.progress_bar)
        group.setLayout(layout)

        return group

    def create_right_panel(self):
        panel = QFrame()
        panel.setStyleSheet("""
            QFrame {
                background-color: white;
                border-radius: 8px;
            }
        """)
        panel.setFrameShape(QFrame.StyledPanel)

        layout = QVBoxLayout(panel)
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)

        title_label = QLabel("📺 视频预览")
        title_label.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        title_label.setStyleSheet("color: #2c3e50; padding: 5px;")
        layout.addWidget(title_label)

        self.video_display = QLabel()
        self.video_display.setMinimumSize(800, 500)
        self.video_display.setAlignment(Qt.AlignCenter)
        self.video_display.setStyleSheet("""
            QLabel {
                background-color: #1a1a2e;
                border: 3px solid #16213e;
                border-radius: 8px;
            }
        """)
        self.video_display.setText("请选择视频文件")
        self.video_display.setFont(QFont("Microsoft YaHei", 14))
        self.video_display.setStyleSheet("""
            QLabel {
                background-color: #1a1a2e;
                border: 3px solid #16213e;
                border-radius: 8px;
                color: #e94560;
                font-size: 16px;
            }
        """)

        log_group = QGroupBox("📜 系统日志")
        log_group.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        log_group.setStyleSheet("""
            QGroupBox {
                border: 2px solid #34495e;
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 10px;
                font-weight: bold;
                color: #2c3e50;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 8px 0 8px;
            }
        """)

        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(180)
        self.log_text.setStyleSheet("""
            QTextEdit {
                background-color: #2c3e50;
                color: #ecf0f1;
                border: none;
                border-radius: 6px;
                padding: 10px;
                font-family: Consolas, Monaco, monospace;
                font-size: 12px;
            }
        """)
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)

        layout.addWidget(self.video_display, stretch=3)
        layout.addWidget(log_group, stretch=1)

        return panel

    def select_video(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "", 
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.flv *.wmv);;所有文件 (*.*)"
        )
        if file_path:
            self.video_path = file_path
            self.video_path_label.setText(os.path.basename(file_path))
            self.start_btn.setEnabled(True)
            self.preview_btn.setEnabled(True)
            self.view_btn.setEnabled(False)
            self.status_label.setText(f"已选择: {os.path.basename(file_path)}")
            self.add_log(f"[信息] 已选择视频文件: {file_path}")
            
            cap = cv2.VideoCapture(file_path)
            if cap.isOpened():
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                self.add_log(f"[信息] 视频信息: {width}x{height}, {fps}fps, {total_frames}帧")

    def update_confidence(self, value):
        confidence = value / 100.0
        self.conf_label.setText(f"{confidence:.2f}")

    def start_detection(self):
        if not hasattr(self, 'video_path'):
            QMessageBox.warning(self, "警告", "请先选择视频文件！")
            return

        self.is_detecting = True
        self.start_btn.setEnabled(False)
        self.view_btn.setEnabled(False)
        self.preview_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.select_video_btn.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.status_label.setText("正在检测...")

        model_map = {
            "yolov5s.pt (快速)": "yolov5s.pt",
            "yolov5m.pt (平衡)": "yolov5m.pt",
            "yolov5l.pt (精确)": "yolov5l.pt",
            "yolov5x.pt (最精确)": "yolov5x.pt"
        }
        model = model_map.get(self.model_combo.currentText(), "yolov5s.pt")
        conf = self.conf_slider.value() / 100.0

        self.add_log("[信息] ========================================")
        self.add_log("[信息] 🚀 开始YOLOv5检测...")
        self.add_log(f"[信息] 模型: {model}")
        self.add_log(f"[信息] 置信度: {conf}")

        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.on_ready_read)
        self.process.finished.connect(self.on_detection_finished)

        cmd = [
            sys.executable, "detect.py",
            "--weights", model,
            "--source", self.video_path,
            "--conf-thres", str(conf),
            "--exist-ok"
        ]

        self.process.start(cmd[0], cmd[1:])

    def on_ready_read(self):
        output = self.process.readAllStandardOutput().data().decode('utf-8', errors='ignore')
        for line in output.strip().split('\n'):
            if line.strip():
                self.add_log(f"[YOLO] {line.strip()}")

    def on_detection_finished(self, exit_code):
        self.is_detecting = False
        self.add_log(f"[信息] 检测完成，退出码: {exit_code}")
        
        runs_dir = Path(__file__).parent / "runs" / "detect"
        if runs_dir.exists():
            exp_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith('exp')], 
                            key=lambda x: os.path.getmtime(x), reverse=True)
            if exp_dirs:
                latest_exp = exp_dirs[0]
                video_name = os.path.basename(self.video_path)
                output_path = latest_exp / video_name
                if output_path.exists():
                    self.output_video = str(output_path)
                    self.view_btn.setEnabled(True)
                    self.add_log(f"[信息] ✅ 检测结果已保存")
                    self.add_log(f"[信息] 点击'查看结果'播放检测后的视频!")
                    self.status_label.setText("检测完成！")
                else:
                    self.add_log(f"[警告] 未找到输出视频文件")
                    self.status_label.setText("检测完成，但未找到输出")

        self.start_btn.setEnabled(True)
        self.preview_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.select_video_btn.setEnabled(True)
        self.model_combo.setEnabled(True)

    def view_result(self):
        if self.output_video and os.path.exists(self.output_video):
            self.video_thread.set_video(self.output_video)
            self.video_thread.start()
            self.start_btn.setEnabled(False)
            self.view_btn.setEnabled(False)
            self.preview_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.status_label.setText("正在播放检测结果...")
            self.add_log("[信息] 🎬 正在播放检测结果...")

    def preview_video(self):
        if hasattr(self, 'video_path'):
            self.video_thread.set_video(self.video_path)
            self.video_thread.start()
            self.start_btn.setEnabled(False)
            self.view_btn.setEnabled(False)
            self.preview_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.status_label.setText("正在预览原视频...")
            self.add_log("[信息] 🎬 正在预览原视频...")

    def stop_all(self):
        if self.video_thread.isRunning():
            self.video_thread.stop()
        if self.process and self.process.state() == QProcess.Running:
            self.process.kill()
        self.on_video_finished()

    def on_video_finished(self):
        self.start_btn.setEnabled(True)
        self.preview_btn.setEnabled(True)
        if self.output_video:
            self.view_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("播放完成")
        self.add_log("[信息] 播放完成")

    def update_image(self, qt_image):
        scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
            self.video_display.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_display.setPixmap(scaled_pixmap)

    def add_log(self, message):
        timestamp = datetime.now().strftime("[%H:%M:%S]")
        self.log_text.append(f"{timestamp} {message}")
        sb = self.log_text.verticalScrollBar()
        sb.setValue(sb.maximum())

    def update_progress(self, value):
        self.progress_bar.setValue(value)

    def update_fps(self, fps):
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def closeEvent(self, event):
        if self.video_thread.isRunning():
            self.video_thread.stop()
        if self.process and self.process.state() == QProcess.Running:
            self.process.kill()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = ProfessionalDetectionGUI()
    window.show()
    sys.exit(app.exec_())
