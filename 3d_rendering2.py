from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout 
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPainter, QPen
import sys

class Main3DWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setGeometry(100, 100, 500, 500)

        self.camera_pos = (0, 0, 0) #x, y, z
        self.point_pos = [1, 1, 2]
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)


app = QApplication(sys.argv)
widget = Main3DWidget()
widget.show()
sys.exit(app.exec())