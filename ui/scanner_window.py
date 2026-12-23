import asyncio
import logging
import os
import sys

from dotenv import load_dotenv
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
import qasync

from detection.messages import TelegramAttackDetector
from message_collection.telegram import TelegramBotHandler
from ui.notifications import ScanNotifier
from ui.widgets.scan_configuration import ScanConfigurationWidget


LOGGER = logging.getLogger(__name__)
POLL_INTERVAL_MS = 60_000
MIN_MESSAGES_PER_BATCH = 5


class ScannerApplication(QMainWindow):
    def __init__(self, bot_token=None):
        super().__init__()
        load_dotenv()

        self.__bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN")
        self.__scan_active = False
        self.__scanner = None
        self.__detector = None
        self.__start_task = None
        self.__messages = []

        self.__build_ui()
        self.__connect_signals()
        self.__update_start_button()

    def __build_ui(self):
        self.setWindowTitle("Information attack detector")
        self.setMinimumSize(450, 320)

        central_widget = QWidget(self)
        layout = QVBoxLayout(central_widget)
        self.configuration = ScanConfigurationWidget()
        self.status_label = QLabel("Ready")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        button_layout = QHBoxLayout()
        self.start_button = QPushButton("Start Scanning")
        self.start_button.setMinimumHeight(40)
        self.start_button.setEnabled(False)
        self.stop_button = QPushButton("Stop Scanning")
        self.stop_button.setMinimumHeight(40)
        self.stop_button.setEnabled(False)
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)

        layout.addWidget(self.configuration)
        layout.addSpacing(15)
        layout.addWidget(self.status_label)
        layout.addSpacing(20)
        layout.addLayout(button_layout)
        self.setCentralWidget(central_widget)

        self.__notifier = ScanNotifier(self)
        self.__poll_timer = QTimer(self)
        self.__poll_timer.setInterval(POLL_INTERVAL_MS)
        self.__poll_timer.timeout.connect(self.__process_incoming_messages)

    def __connect_signals(self):
        self.configuration.configuration_changed.connect(
            self.__update_start_button
        )
        self.start_button.clicked.connect(self.__start_scan)
        self.stop_button.clicked.connect(self.__stop_scan)

    def __update_start_button(self):
        self.start_button.setEnabled(
            not self.__scan_active and self.configuration.can_start_scan
        )

    def __start_scan(self):
        if not self.configuration.can_start_scan:
            self.status_label.setText("Invalid scan configuration")
            return
        if not self.__bot_token:
            self.status_label.setText("Telegram bot token is not configured")
            return

        self.__scan_active = True
        self.__set_controls_enabled(False)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_label.setText("Scanning")
        self.__start_task = asyncio.create_task(self.__start_scanner())

    async def __start_scanner(self):
        self.__scanner = TelegramBotHandler(
            self.__bot_token,
            self.configuration.chat_id,
            self.__messages,
        )
        try:
            error = await self.__scanner.start()
            if error:
                await self.__finish_scan(error)
                return

            participants = await self.__scanner.get_participants()
            if not self.__scan_active:
                return

            self.__detector = TelegramAttackDetector(
                self.configuration.selected_language,
                participants,
            )
            self.__poll_timer.start()
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Failed to start Telegram scanning")
            if self.__scan_active:
                await self.__finish_scan("Failed to start scanning")
        finally:
            if self.__start_task is asyncio.current_task():
                self.__start_task = None

    def __stop_scan(self):
        if not self.__scan_active:
            return

        self.__scan_active = False
        self.__poll_timer.stop()
        self.stop_button.setEnabled(False)
        self.__set_controls_enabled(True)
        self.__update_start_button()

        start_task = self.__start_task
        if start_task is not None and not start_task.done():
            start_task.cancel()
        asyncio.create_task(self.__finish_scan("Scanning stopped", start_task))

    async def __finish_scan(self, status, pending_task=None):
        self.__poll_timer.stop()
        if pending_task is not None and pending_task is not asyncio.current_task():
            await asyncio.gather(pending_task, return_exceptions=True)

        scanner = self.__scanner
        self.__scanner = None
        self.__detector = None
        self.__messages.clear()
        if scanner is not None:
            await scanner.stop()

        self.__scan_active = False
        self.__set_controls_enabled(True)
        self.stop_button.setEnabled(False)
        self.status_label.setText(status)
        self.__update_start_button()

    def __set_controls_enabled(self, enabled):
        self.configuration.set_controls_enabled(enabled)

    def __process_incoming_messages(self):
        if (
            not self.__scan_active
            or len(self.__messages) < MIN_MESSAGES_PER_BATCH
        ):
            return

        messages_to_check = self.__messages.copy()
        self.__messages.clear()
        asyncio.create_task(self.__analyze_messages(messages_to_check))

    async def __analyze_messages(self, messages):
        if self.__scanner is None or self.__detector is None:
            return

        try:
            participants = await self.__scanner.get_participants()
            result = self.__detector.analyze_messages(participants, messages)
            if result and self.__scan_active:
                self.__notifier.show(result)
        except Exception:
            LOGGER.exception("Failed to analyze incoming messages")
            if self.__scan_active:
                self.status_label.setText("Failed to analyze incoming messages")


def main():
    logging.basicConfig(level=logging.INFO)
    app = QApplication(sys.argv)
    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)

    app.setStyle("Fusion")
    app.setApplicationName("Information attack detector")
    window = ScannerApplication()
    window.show()
    with loop:
        loop.run_forever()


if __name__ == "__main__":
    main()
