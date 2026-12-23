from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QSystemTrayIcon


class ScanNotifier:
    def __init__(self, parent=None):
        icon_path = Path(__file__).resolve().parents[1] / "icon.jpg"
        self.__tray_icon = QSystemTrayIcon(QIcon(str(icon_path)), parent)

    def show(self, message):
        self.__tray_icon.setVisible(True)
        self.__tray_icon.showMessage(
            "Information attack detector",
            message,
            QSystemTrayIcon.Information,
            5000,
        )
