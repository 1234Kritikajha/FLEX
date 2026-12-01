"""Optional PyQt6 dashboard for the FLEX AI live trainer.

The dashboard owns presentation only.  It receives immutable frame/state
snapshots from the trainer and invokes the callbacks supplied by the trainer.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

try:
    from PyQt6.QtCore import Qt, pyqtSignal, pyqtSlot
    from PyQt6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
    from PyQt6.QtWidgets import (
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPushButton,
        QStackedWidget,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )
except ImportError:  # Importing this module must not break the OpenCV fallback.
    PYQT_AVAILABLE = False
else:
    PYQT_AVAILABLE = True


if PYQT_AVAILABLE:
    COLORS = {
        "background": "#0b0e11",
        "panel": "#12161c",
        "border": "#1e242d",
        "green": "#58d628",
        "muted": "#8b949e",
        "red": "#e5484d",
        "amber": "#f2a93b",
        "text": "#f5f7fa",
    }

    def _button(text, callback=None, danger=False, checkable=False):
        button = QPushButton(text)
        button.setCheckable(checkable)
        if callback:
            button.clicked.connect(callback)
        color = COLORS["red"] if danger else COLORS["green"]
        button.setStyleSheet(
            "QPushButton {"
            f"background: {'#301619' if danger else '#17251a'}; color: {color}; "
            f"border: 1px solid {color}; border-radius: 8px; padding: 8px 12px; font-weight: 700;"
            "} QPushButton:hover { background: #26392a; }"
        )
        return button


    class ProgressRing(QWidget):
        """Compact custom-painted rep progress indicator."""
        def __init__(self):
            super().__init__()
            self.value = 0
            self.total = 1
            self.setMinimumSize(128, 128)

        def set_progress(self, value, total):
            self.value = max(0, value)
            self.total = max(1, total)
            self.update()

        def paintEvent(self, event):
            side = min(self.width(), self.height()) - 14
            rect = self.rect().adjusted(7, 7, -7, -7)
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(COLORS["border"]), 10))
            painter.drawArc(rect, 0, 360 * 16)
            painter.setPen(QPen(QColor(COLORS["green"]), 10, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(rect, 90 * 16, -int(360 * 16 * min(self.value / self.total, 1.0)))
            painter.setPen(QColor(COLORS["text"]))
            painter.setFont(QFont("Arial", max(18, side // 6), QFont.Weight.Bold))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{self.value:02d} / {self.total:02d}")


    class FlexAIDashboard(QMainWindow):
        """Dark-mode dashboard with thread-safe state publishing hooks.

        callbacks may contain: end_session, toggle_voice, toggle_pause,
        select_exercise, reset, toggle_mic, and shortcut.
        """
        state_published = pyqtSignal(object)

        def __init__(self, session_dir, callbacks=None, parent=None):
            super().__init__(parent)
            self.session_dir = Path(session_dir)
            self.callbacks = callbacks or {}
            self._state = {}
            self.setWindowTitle("FLEX AI TRAINER")
            self.resize(1440, 900)
            self.setStyleSheet(
                f"QMainWindow, QWidget {{ background: {COLORS['background']}; color: {COLORS['text']}; }}"
                f"QFrame {{ background: {COLORS['panel']}; border: 1px solid {COLORS['border']}; border-radius: 12px; }}"
                "QLabel { background: transparent; }"
                f"QTableWidget {{ background: {COLORS['panel']}; gridline-color: {COLORS['border']}; border: 0; }}"
                f"QHeaderView::section {{ background: {COLORS['panel']}; color: {COLORS['muted']}; border: 0; padding: 8px; }}"
            )
            self._build_ui()
            self.state_published.connect(self._apply_state)
            self._show_view(0)
            for key in ("Q", "R", "A", "1", "2", "3"):
                shortcut = QShortcut(QKeySequence(key), self)
                shortcut.activated.connect(lambda key=key: self._call("shortcut", key.lower()))

        def _call(self, name, *args):
            callback = self.callbacks.get(name)
            if callback:
                callback(*args)

        def _nav_button(self, title, index):
            button = QPushButton(title)
            button.setStyleSheet(
                f"QPushButton {{ text-align: left; padding: 11px 14px; color: {COLORS['muted']}; border: 0; border-radius: 10px; }}"
                f"QPushButton:hover {{ color: {COLORS['green']}; background: #17251a; }}"
            )
            button.clicked.connect(lambda: self._show_view(index))
            return button

        def _build_ui(self):
            root = QWidget()
            root_layout = QHBoxLayout(root)
            root_layout.setContentsMargins(0, 0, 0, 0)
            root_layout.setSpacing(0)
            root_layout.addWidget(self._build_sidebar())

            content = QWidget()
            content_layout = QVBoxLayout(content)
            content_layout.setContentsMargins(22, 16, 22, 20)
            content_layout.setSpacing(14)
            content_layout.addWidget(self._build_header())
            self.pages = QStackedWidget()
            self.pages.addWidget(self._build_live_view())
            self.pages.addWidget(self._build_history_view())
            self.pages.addWidget(self._build_exercises_view())
            self.pages.addWidget(self._build_settings_view())
            content_layout.addWidget(self.pages, 1)
            root_layout.addWidget(content, 1)
            self.setCentralWidget(root)

        def _build_sidebar(self):
            panel = QFrame()
            panel.setFixedWidth(220)
            layout = QVBoxLayout(panel)
            layout.setContentsMargins(18, 25, 18, 22)
            brand = QLabel("⚡  FLEX AI\nTRAINER")
            brand.setStyleSheet(f"color: {COLORS['green']}; font-size: 19px; font-weight: 800;")
            layout.addWidget(brand)
            layout.addSpacing(30)
            self.nav_buttons = []
            for index, title in enumerate(("Live Trainer", "Session History", "Exercises", "Settings")):
                button = self._nav_button(title, index)
                self.nav_buttons.append(button)
                layout.addWidget(button)
            layout.addStretch(1)
            footer = QLabel("Train Smart.\nGet Stronger.")
            footer.setStyleSheet(f"color: {COLORS['muted']}; font-style: italic;")
            layout.addWidget(footer)
            return panel

        def _build_header(self):
            header = QFrame()
            layout = QHBoxLayout(header)
            title = QLabel("FLEX AI TRAINER")
            title.setStyleSheet("font-size: 23px; font-weight: 800;")
            self.camera_pill = QLabel("● CAMERA CONNECTED")
            self.ai_pill = QLabel("● AI READY")
            for pill in (self.camera_pill, self.ai_pill):
                pill.setStyleSheet(f"color: {COLORS['green']}; background: #17251a; padding: 7px 10px; border-radius: 10px;")
            layout.addWidget(title)
            layout.addStretch(1)
            layout.addWidget(self.camera_pill)
            layout.addWidget(self.ai_pill)
            return header

        def _build_live_view(self):
            page = QWidget()
            layout = QHBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            video_card = QFrame()
            video_layout = QVBoxLayout(video_card)
            self.pose_pill = QLabel("POSE TRACKING ACTIVE")
            self.pose_pill.setStyleSheet(f"color: {COLORS['green']}; font-weight: 700;")
            self.video_label = QLabel("Waiting for camera frame…")
            self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.video_label.setMinimumSize(720, 500)
            self.video_label.setStyleSheet(f"background: #050607; color: {COLORS['muted']}; border-radius: 8px;")
            controls = QHBoxLayout()
            self.yolo_pill = QLabel("YOLO POSE")
            self.cnn_pill = QLabel("CNN CLASSIFIER")
            self.voice_button = _button("VOICE COACH ON", lambda: self._call("toggle_voice"))
            self.pause_button = _button("PAUSE", lambda: self._call("toggle_pause"))
            controls.addWidget(self.yolo_pill)
            controls.addWidget(self.cnn_pill)
            controls.addStretch(1)
            controls.addWidget(self.voice_button)
            controls.addWidget(self.pause_button)
            controls.addWidget(_button("END SESSION", lambda: self._call("end_session"), danger=True))
            video_layout.addWidget(self.pose_pill)
            video_layout.addWidget(self.video_label, 1)
            video_layout.addLayout(controls)
            layout.addWidget(video_card, 1)
            layout.addWidget(self._build_telemetry())
            return page

        def _build_telemetry(self):
            panel = QFrame()
            panel.setFixedWidth(320)
            layout = QVBoxLayout(panel)
            self.exercise_title = QLabel("SQUAT")
            self.exercise_title.setStyleSheet("font-size: 25px; font-weight: 800;")
            self.verification = QLabel("✓ EXERCISE VERIFIED")
            self.verification.setStyleSheet(f"color: {COLORS['green']}; font-weight: 700;")
            self.progress_ring = ProgressRing()
            self.set_label = QLabel("SET 1 / 3")
            self.timer_label = QLabel("◷ 00:00")
            self.feedback_label = QLabel("Ready")
            self.feedback_label.setWordWrap(True)
            self.feedback_label.setStyleSheet(f"border: 1px solid {COLORS['green']}; border-radius: 9px; padding: 12px; color: {COLORS['text']};")
            self.voice_label = QLabel("Voice: waiting")
            self.voice_label.setWordWrap(True)
            self.voice_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")
            layout.addWidget(self.exercise_title)
            layout.addWidget(self.verification)
            layout.addWidget(self.progress_ring, alignment=Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(self.set_label)
            layout.addWidget(self.timer_label)
            layout.addSpacing(14)
            layout.addWidget(self.feedback_label)
            layout.addWidget(self.voice_label)
            layout.addStretch(1)
            return panel

        def _build_history_view(self):
            page = QWidget()
            layout = QVBoxLayout(page)
            header = QHBoxLayout()
            header.addWidget(QLabel("SESSION HISTORY"))
            header.addStretch(1)
            header.addWidget(_button("REFRESH", self.refresh_history))
            layout.addLayout(header)
            self.history_table = QTableWidget(0, 4)
            self.history_table.setHorizontalHeaderLabels(("Saved", "Exercises", "Reps / Sets", "Duration"))
            self.history_table.horizontalHeader().setStretchLastSection(True)
            layout.addWidget(self.history_table)
            return page

        def _build_exercises_view(self):
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.addWidget(QLabel("EXERCISES"))
            self.exercise_grid = QGridLayout()
            layout.addLayout(self.exercise_grid)
            layout.addStretch(1)
            return page

        def _build_settings_view(self):
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.addWidget(QLabel("SETTINGS"))
            self.runtime_settings = QLabel("Loading runtime parameters…")
            self.runtime_settings.setStyleSheet(f"color: {COLORS['muted']}; line-height: 1.6;")
            self.settings_voice = _button("VOICE COACH", lambda: self._call("toggle_voice"))
            self.settings_mic = _button("MICROPHONE COMMANDS", lambda: self._call("toggle_mic"))
            layout.addWidget(self.runtime_settings)
            layout.addWidget(self.settings_voice)
            layout.addWidget(self.settings_mic)
            layout.addWidget(_button("RESET COUNTERS", lambda: self._call("reset")))
            layout.addStretch(1)
            return page

        def _show_view(self, index):
            self.pages.setCurrentIndex(index)
            for button_index, button in enumerate(self.nav_buttons):
                active = button_index == index
                button.setStyleSheet(
                    f"QPushButton {{ text-align: left; padding: 11px 14px; border: 0; border-radius: 10px; "
                    f"color: {COLORS['green'] if active else COLORS['muted']}; "
                    f"background: {'#17251a' if active else 'transparent'}; }}"
                    f"QPushButton:hover {{ color: {COLORS['green']}; background: #17251a; }}"
                )
            if index == 1:
                self.refresh_history()
            if index == 2:
                self._refresh_exercise_cards()

        def _refresh_exercise_cards(self):
            while self.exercise_grid.count():
                child = self.exercise_grid.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()
            labels = [("AUTO MODE", None)] + [
                (name.replace("_", " ").upper(), name)
                for name in self._state.get("exercises", ())
            ]
            for index, (label, exercise) in enumerate(labels):
                button = _button(label, lambda _, exercise=exercise: self._select_exercise(exercise))
                self.exercise_grid.addWidget(button, index // 2, index % 2)

        def _select_exercise(self, exercise):
            self._call("select_exercise", exercise)
            self._show_view(0)

        def refresh_history(self):
            records = []
            for path in sorted(self.session_dir.glob("cnn_session_*.json"), reverse=True):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                    exercises = record.get("exercises", {record.get("exercise", "unknown"): record})
                    exercise_names = ", ".join(name.replace("_", " ") for name in exercises)
                    reps_sets = ", ".join(
                        f"{name}: {item.get('completed_reps_current_set', 0)}r/{item.get('completed_sets', 0)}s"
                        for name, item in exercises.items()
                    )
                    duration = max((item.get("active_seconds", item.get("duration_seconds", 0)) for item in exercises.values()), default=0)
                    records.append((record.get("saved_at", path.stem), exercise_names, reps_sets, f"{int(duration) // 60:02d}:{int(duration) % 60:02d}"))
                except (OSError, ValueError, TypeError):
                    continue
            self.history_table.setRowCount(len(records))
            for row, values in enumerate(records):
                for column, value in enumerate(values):
                    self.history_table.setItem(row, column, QTableWidgetItem(str(value)))

        def publish_state(self, state):
            """Thread-safe state/update hook used by the trainer loop."""
            self.state_published.emit(state)

        @pyqtSlot(object)
        def _apply_state(self, state):
            self._state = state
            tracker = state.get("tracker", {})
            self.exercise_title.setText(str(state.get("active_exercise", "squat")).replace("_", " ").upper())
            mode = state.get("mode", "auto")
            gate_pass = state.get("gate_pass", False)
            paused = state.get("paused", False)
            self.verification.setText("✓ VOICE LOCKED" if mode == "voice_locked" else ("✓ EXERCISE VERIFIED" if gate_pass else "○ VERIFYING EXERCISE"))
            self.pose_pill.setText("PAUSED" if paused else ("POSE TRACKING ACTIVE" if gate_pass else "DETECTING MOVEMENT"))
            self.progress_ring.set_progress(tracker.get("reps", 0), tracker.get("target_reps", 1))
            self.set_label.setText(f"SET {tracker.get('sets', 0) + 1} / {tracker.get('target_sets', 1)}")
            elapsed = int(tracker.get("active_seconds", 0))
            self.timer_label.setText(f"◷ {elapsed // 60:02d}:{elapsed % 60:02d}")
            self.feedback_label.setText(tracker.get("feedback", "Ready"))
            heard, reply = state.get("heard", ""), state.get("reply", "")
            self.voice_label.setText(f"Voice: {heard or '—'} → {reply or '—'}")
            prediction = state.get("prediction", {})
            self.cnn_pill.setText(f"CNN CLASSIFIER  {prediction.get('label', '—')} {prediction.get('confidence', 0):.0%}")
            self.yolo_pill.setText("YOLO POSE  ACTIVE" if state.get("pose_available", False) else "YOLO POSE  WAITING")
            self.voice_button.setText("VOICE COACH ON" if state.get("voice_enabled", False) else "VOICE COACH OFF")
            self.settings_voice.setText("VOICE COACH: ON" if state.get("voice_enabled", False) else "VOICE COACH: OFF")
            self.settings_mic.setText("MICROPHONE COMMANDS: ON" if state.get("mic_enabled", False) else "MICROPHONE COMMANDS: OFF")
            self.pause_button.setText("RESUME" if paused else "PAUSE")
            self.camera_pill.setText("● CAMERA CONNECTED" if state.get("camera_active", False) else "● CAMERA RECONNECTING")
            camera_color = COLORS["green"] if state.get("camera_active", False) else COLORS["amber"]
            self.camera_pill.setStyleSheet(f"color: {camera_color}; background: #17251a; padding: 7px 10px; border-radius: 10px;")
            params = state.get("parameters", {})
            self.runtime_settings.setText(
                "\n".join(f"{name.upper()}: {value}" for name, value in params.items())
            )
            frame = state.get("frame")
            if frame is not None:
                rgb = frame[:, :, ::-1].copy()
                height, width, _ = rgb.shape
                image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
                pixmap = QPixmap.fromImage(image).scaled(
                    self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                self.video_label.setPixmap(pixmap)

        def closeEvent(self, event):
            self._call("end_session")
            event.accept()


else:
    class FlexAIDashboard:  # pragma: no cover - diagnostic placeholder when PyQt6 is absent.
        def __init__(self, *args, **kwargs):
            raise ImportError("PyQt6 is required for FlexAIDashboard")
