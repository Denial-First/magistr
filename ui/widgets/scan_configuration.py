from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)


class ScanConfigurationWidget(QWidget):
    configuration_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.language_selector = QComboBox()
        self.language_selector.addItems(["----", "English"])

        self.network_selector = QComboBox()
        self.network_selector.addItems(["----", "Telegram"])

        self.chat_id_field = QLineEdit()
        self.chat_id_field.setMaxLength(20)

        self.__build_ui()
        self.__connect_signals()
        self.__update_network_configuration(self.network_selector.currentIndex())

    def __build_ui(self):
        layout = QVBoxLayout(self)

        configuration_group = QGroupBox("Configuration")
        configuration_form = QFormLayout(configuration_group)
        configuration_form.addRow("Language:", self.language_selector)
        configuration_form.addRow("Social Network:", self.network_selector)

        self.network_configuration_group = QGroupBox(
            "Social Network Configuration"
        )
        network_form = QFormLayout(self.network_configuration_group)
        network_form.addRow("Chat ID:", self.chat_id_field)

        layout.addWidget(configuration_group)
        layout.addWidget(self.network_configuration_group)

    def __connect_signals(self):
        self.language_selector.currentIndexChanged.connect(
            self.configuration_changed
        )
        self.network_selector.currentIndexChanged.connect(
            self.__update_network_configuration
        )
        self.network_selector.currentIndexChanged.connect(
            self.configuration_changed
        )
        self.chat_id_field.textChanged.connect(self.configuration_changed)

    def __update_network_configuration(self, network_index):
        self.network_configuration_group.setVisible(network_index == 1)

    @property
    def selected_language(self):
        return self.language_selector.currentText()

    @property
    def chat_id(self):
        try:
            return int(self.chat_id_field.text().strip())
        except ValueError:
            return None

    @property
    def can_start_scan(self):
        return (
            self.language_selector.currentIndex() > 0
            and self.network_selector.currentIndex() == 1
            and self.chat_id is not None
        )

    def set_controls_enabled(self, enabled):
        self.language_selector.setEnabled(enabled)
        self.network_selector.setEnabled(enabled)
        self.chat_id_field.setEnabled(enabled)
