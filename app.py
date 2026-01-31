from ultralytics import YOLO
import sys
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QSlider, QMessageBox
)



def cv_to_qpixmap(img_bgr: np.ndarray) -> QPixmap:
    """Convert OpenCV BGR image to QPixmap for PyQt."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = img_rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)


class YoloDesktopUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Desktop UI (PyQt6)")
        self.resize(1100, 700)

        # Load YOLO model (downloads weights if not present)
        self.model = YOLO("yolov8n.pt")  # change to yolov8s.pt for better accuracy

        self.image_path: Path | None = None
        self.image_bgr: np.ndarray | None = None
        self.result_bgr: np.ndarray | None = None

        # UI components
        self.image_label = QLabel("Load an image to start")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid #999; background: #111; color: #ddd;")
        self.image_label.setMinimumSize(800, 500)

        self.btn_load = QPushButton("Load Image")
        self.btn_run = QPushButton("Run Detection")
        self.btn_export = QPushButton("Export result.jpg")

        self.btn_run.setEnabled(False)
        self.btn_export.setEnabled(False)

        # Confidence slider
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setMinimum(5)
        self.conf_slider.setMaximum(95)
        self.conf_slider.setValue(25)  # 0.25 default
        self.conf_slider.setTickInterval(5)

        self.conf_label = QLabel("Confidence: 0.25")

        # Layouts
        top_buttons = QHBoxLayout()
        top_buttons.addWidget(self.btn_load)
        top_buttons.addWidget(self.btn_run)
        top_buttons.addWidget(self.btn_export)

        conf_layout = QHBoxLayout()
        conf_layout.addWidget(self.conf_label)
        conf_layout.addWidget(self.conf_slider)

        root = QVBoxLayout()
        root.addLayout(top_buttons)
        root.addLayout(conf_layout)
        root.addWidget(self.image_label, stretch=1)

        self.setLayout(root)

        # Events
        self.btn_load.clicked.connect(self.load_image)
        self.btn_run.clicked.connect(self.run_detection)
        self.btn_export.clicked.connect(self.export_result)
        self.conf_slider.valueChanged.connect(self.on_conf_change)

    def on_conf_change(self, val: int):
        self.conf_label.setText(f"Confidence: {val/100:.2f}")

    def show_message(self, title: str, text: str):
        QMessageBox.information(self, title, text)

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select an image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if not file_path:
            return

        img = cv2.imread(file_path)
        if img is None:
            self.show_message("Error", "Failed to load image.")
            return

        self.image_path = Path(file_path)
        self.image_bgr = img
        self.result_bgr = None

        self.display_image(img)

        self.btn_run.setEnabled(True)
        self.btn_export.setEnabled(False)

    def display_image(self, img_bgr: np.ndarray):
        pix = cv_to_qpixmap(img_bgr)
        pix = pix.scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.image_label.setPixmap(pix)

    def run_detection(self):
        if self.image_bgr is None:
            return

        conf = self.conf_slider.value() / 100.0

        # YOLO inference
        results = self.model.predict(self.image_bgr, conf=conf, verbose=False)
        r = results[0]

        # Render boxes on image
        annotated = r.plot()  # returns BGR image with boxes
        self.result_bgr = annotated

        self.display_image(annotated)
        self.btn_export.setEnabled(True)

    def export_result(self):
        if self.result_bgr is None:
            return

        out_path = Path.cwd() / "result.jpg"
        cv2.imwrite(str(out_path), self.result_bgr)
        self.show_message("Saved", f"Exported: {out_path}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = YoloDesktopUI()
    w.show()
    sys.exit(app.exec())
