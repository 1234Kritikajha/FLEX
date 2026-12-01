"""FLEX AI TRAINER — Auto-Pose CNN + YOLO26 + Conversational Voice Coach (EN + Hinglish)."""
import argparse
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from dotenv import load_dotenv
from ultralytics import YOLO

from src.exercise_classifier import ExerciseClassifier

load_dotenv()
ROOT = Path(__file__).resolve().parent
POSE_MODEL = ROOT / os.getenv("MODEL_PATH", "models/yolo26n-pose.pt")
CNN_MODEL = ROOT / "models" / "exercise_cnn.pth"
DATA_DIR = ROOT / "data" / "sessions"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# COCO 17 keypoint indices
LS, RS = 5, 6       # Shoulders
LE, RE = 7, 8       # Elbows
LW, RW = 9, 10      # Wrists
LH, RH = 11, 12     # Hips
LK, RK = 13, 14     # Knees
LA, RA = 15, 16     # Ankles


def calc_angle(a, b, c):
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    ba, bc = a - b, c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-6:
        return None
    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def route_voice_intent(text, current_exercise, tracker, available_exercises):
    """Return a hardware-free voice-routing decision for an utterance."""
    normalized_text = re.sub(r"\s+", " ", re.sub(r"[\W_]+", " ", str(text).lower())).strip()
    decision = {
        "mode": None,
        "active_exercise": None,
        "reset_requested": False,
        "reply": None,
    }

    def matches(*phrases):
        return any(
            re.search(rf"\b{re.escape(phrase)}\b", normalized_text)
            for phrase in phrases
        )

    if not normalized_text:
        return decision
    if matches("reset", "start over", "zero", "shuru se"):
        decision["reset_requested"] = True
        decision["reply"] = "Counters reset. Ready when you are."
    elif matches("auto", "automatic"):
        decision["mode"] = "auto"
        decision["reply"] = "Switched to auto detection mode."
    elif matches("bicep curl", "bicep", "biceps", "curl"):
        if "bicep_curl" in available_exercises:
            decision["mode"] = "voice_locked"
            decision["active_exercise"] = "bicep_curl"
            decision["reply"] = "Got it, bicep curl active. Counting your reps."
        else:
            decision["reply"] = "Bicep curl is not in the trained model classes."
    elif matches("pushup", "push up", "pushups", "push ups"):
        if "pushup" in available_exercises:
            decision["mode"] = "voice_locked"
            decision["active_exercise"] = "pushup"
            decision["reply"] = "Got it, pushup active. Counting your reps."
        else:
            decision["reply"] = "Pushup is not in the trained model classes."
    elif matches("squat", "squats"):
        if "squat" in available_exercises:
            decision["mode"] = "voice_locked"
            decision["active_exercise"] = "squat"
            decision["reply"] = "Got it, squat active. Counting your reps."
        else:
            decision["reply"] = "Squat is not in the trained model classes."
    elif matches(
        "wrong", "form", "galat", "kaisa", "how am i doing", "status",
        "rep", "reps", "count", "kitne rep",
    ):
        ex_label = current_exercise.replace("_", " ")
        progress = (
            f"You have {tracker.reps} reps in the current set, "
            f"{tracker.sets} completed sets, and "
            f"{tracker.invalid_reps} invalid reps."
        )
        if not tracker.form_ok or "visible" in tracker.feedback.lower() or "lean" in tracker.feedback.lower():
            decision["reply"] = f"For {ex_label}, {tracker.feedback}. {progress}"
        else:
            decision["reply"] = f"Your {ex_label} form looks good. {progress}"
    elif matches("sad", "tired", "down", "exhausted", "low", "stressed", "udas", "thak"):
        decision["reply"] = "I hear you. Even a short, steady set can clear your head. Go at your own pace."
    elif matches("response", "hello", "hi", "hey", "flex", "sun", "suno"):
        decision["reply"] = (
            f"I'm listening. Active exercise is {current_exercise.replace('_', ' ')}, "
            f"with {tracker.reps} reps done."
        )
    return decision


class VoiceCoach:
    """Non-blocking TTS (pyttsx3 with macOS 'say' fallback)."""
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.q = queue.Queue(maxsize=12)
        if enabled:
            threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        engine = None
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 185)
        except Exception as exc:
            print("pyttsx3 init warning (falling back to macOS say):", exc)

        while True:
            msg = self.q.get()
            if msg is None:
                break
            try:
                if engine is not None:
                    engine.say(msg)
                    engine.runAndWait()
                else:
                    subprocess.run(["say", str(msg)], check=False)
            except Exception:
                subprocess.run(["say", str(msg)], check=False)

    def say(self, message, priority=False):
        if not self.enabled or not message:
            return
        if priority:
            while not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
        try:
            self.q.put_nowait(message)
        except queue.Full:
            pass


class VoiceCommandListener:
    """Background listener using native macOS mic sample rate + SpeechRecognition."""
    def __init__(self, on_utterance, enabled=True):
        self.on_utterance = on_utterance
        self.enabled = enabled
        self.stop_event = threading.Event()
        self.last_heard = ""
        self.last_reply = ""
        self.status = "listening" if enabled else "off"
        if enabled:
            threading.Thread(target=self._listen_loop, daemon=True).start()

    @staticmethod
    def _record_wav_bytes(seconds=3.0):
        import sounddevice as sd
        dev_info = sd.query_devices(kind="input")
        native_sr = int(dev_info.get("default_samplerate", 44100))
        audio = sd.rec(int(seconds * native_sr), samplerate=native_sr, channels=1, dtype="int16")
        sd.wait()

        target_sr = 16000
        if native_sr != target_sr and len(audio) > 0:
            x_old = np.linspace(0, 1, len(audio), endpoint=False)
            new_len = int(len(audio) * target_sr / native_sr)
            x_new = np.linspace(0, 1, new_len, endpoint=False)
            resampled = np.interp(x_new, x_old, audio[:, 0]).astype(np.int16)
        else:
            resampled = audio[:, 0]

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(target_sr)
            wf.writeframes(resampled.tobytes())
        return buf.getvalue()

    def _listen_loop(self):
        try:
            import speech_recognition as sr
            recognizer = sr.Recognizer()
            _ = self._record_wav_bytes(seconds=0.5)
        except Exception as exc:
            print("Mic voice commands disabled:", exc)
            self.status = "mic unavailable"
            self.enabled = False
            return

        while not self.stop_event.is_set():
            try:
                wav_bytes = self._record_wav_bytes(seconds=3.0)
                audio_data = sr.AudioData(wav_bytes[44:], 16000, 2)
                text = recognizer.recognize_google(audio_data).strip()
                if text:
                    self.last_heard = text.lower()
                    print(f"[Voice Heard]: {self.last_heard}")
                    self.on_utterance(self.last_heard)
            except Exception:
                time.sleep(0.1)


class ExerciseTracker:
    """Multi-exercise biomechanics & rep counter FSM (squat, bicep_curl, pushup)."""
    def __init__(self, exercise_name, reps_per_set=12, target_sets=3):
        self.exercise = exercise_name
        self.target_reps = reps_per_set
        self.target_sets = target_sets
        self.reps = 0
        self.sets = 0
        self.invalid_reps = 0
        self.state = "WAITING"
        self.peak_reached = False
        self.form_ok = True
        self.feedback = f"Ready for {exercise_name.replace('_', ' ')}"
        self.started = time.time()
        self.active_seconds = 0.0
        self.last_rep_at = 0.0

    def reset(self):
        self.reps = 0
        self.sets = 0
        self.invalid_reps = 0
        self.state = "WAITING"
        self.peak_reached = False
        self.form_ok = True
        self.feedback = f"Reset {self.exercise.replace('_', ' ')}"

    def block(self, message):
        self.feedback = message
        self.state = "WAITING"
        self.peak_reached = False

    def update_from_keypoints(self, pts, confs):
        def vis(idx, min_conf=0.35):
            return pts[idx] if confs[idx] >= min_conf else None

        if self.exercise == "squat":
            left = [vis(i) for i in (LS, LH, LK, LA)]
            right = [vis(i) for i in (RS, RH, RK, RA)]
            if not (all(p is not None for p in left) or all(p is not None for p in right)):
                self.form_ok = False
                self.block("Keep full body visible for squat")
                return None, None
            shoulder, hip, knee, ankle = left if all(p is not None for p in left) else right
            primary_angle = calc_angle(hip, knee, ankle)
            vertical = np.array([shoulder[0], shoulder[1] + 100])
            torso_angle = calc_angle(vertical, shoulder, hip)
            return self._step_squat(primary_angle, torso_angle), primary_angle

        if self.exercise == "bicep_curl":
            left = [vis(i) for i in (LS, LE, LW)]
            right = [vis(i) for i in (RS, RE, RW)]
            if not (all(p is not None for p in left) or all(p is not None for p in right)):
                self.form_ok = False
                self.block("Show shoulder, elbow, and wrist clearly")
                return None, None
            shoulder, elbow, wrist = left if all(p is not None for p in left) else right
            elbow_angle = calc_angle(shoulder, elbow, wrist)
            return self._step_bicep_curl(elbow_angle), elbow_angle

        if self.exercise == "pushup":
            left = [vis(i) for i in (LS, LE, LW)]
            right = [vis(i) for i in (RS, RE, RW)]
            if not (all(p is not None for p in left) or all(p is not None for p in right)):
                self.form_ok = False
                self.block("Show upper body in pushup position")
                return None, None
            shoulder, elbow, wrist = left if all(p is not None for p in left) else right
            elbow_angle = calc_angle(shoulder, elbow, wrist)
            return self._step_pushup(elbow_angle), elbow_angle

        return None, None

    def _complete_rep(self):
        if time.time() - self.last_rep_at < 0.7:
            return None
        self.reps += 1
        self.last_rep_at = time.time()
        self.form_ok = True
        if self.reps >= self.target_reps:
            self.sets += 1
            self.reps = 0
            self.feedback = f"Set {self.sets} completed! Rest."
            return "set"
        self.feedback = f"Rep {self.reps} counted!"
        return "rep"

    def _step_squat(self, knee_angle, torso_angle):
        if knee_angle is None:
            return None
        event = None
        if knee_angle > 155:
            incomplete_rep = self.state == "DESCENDING" and not self.peak_reached
            if incomplete_rep:
                self.invalid_reps += 1
                self.form_ok = False
                self.feedback = "Incomplete squat depth; rep not counted"
            if self.state in ("BOTTOM", "RISING") and self.peak_reached:
                event = self._complete_rep()
                self.peak_reached = False
            self.state = "STANDING"
            if not incomplete_rep and event is None:
                self.form_ok = True
                self.feedback = "Squat: Standing ready"
        elif knee_angle >= 105:
            if self.state in ("STANDING", "DESCENDING"):
                self.state = "DESCENDING"
                self.feedback = "Squat: Control descent"
        else:
            self.state = "BOTTOM"
            self.peak_reached = True
            if torso_angle is not None and torso_angle > 38:
                self.form_ok = False
                self.feedback = "Lean less forward with torso"
            else:
                self.form_ok = True
                self.feedback = "Good squat depth! Push up"
        if self.state == "BOTTOM" and knee_angle > 110:
            self.state = "RISING"
        return event

    def _step_bicep_curl(self, elbow_angle):
        if elbow_angle is None:
            return None
        event = None
        if elbow_angle > 145:
            incomplete_rep = self.state == "CURLING" and not self.peak_reached
            if incomplete_rep:
                self.invalid_reps += 1
                self.form_ok = False
                self.feedback = "Incomplete curl range; rep not counted"
            if self.state in ("PEAK", "LOWERING") and self.peak_reached:
                event = self._complete_rep()
                self.peak_reached = False
            self.state = "EXTENDED"
            if not incomplete_rep and event is None:
                self.form_ok = True
                self.feedback = "Curl: Arm extended, curl up"
        elif elbow_angle >= 60:
            if self.state in ("EXTENDED", "CURLING"):
                self.state = "CURLING"
                self.feedback = "Curl: Keep curling up"
            elif self.state in ("PEAK", "LOWERING"):
                self.state = "LOWERING"
                self.feedback = "Curl: Lower smoothly"
        else:
            self.state = "PEAK"
            self.peak_reached = True
            self.form_ok = True
            self.feedback = "Good peak contraction! Lower slowly"
        return event

    def _step_pushup(self, elbow_angle):
        if elbow_angle is None:
            return None
        event = None
        if elbow_angle > 150:
            incomplete_rep = self.state == "DESCENDING" and not self.peak_reached
            if incomplete_rep:
                self.invalid_reps += 1
                self.form_ok = False
                self.feedback = "Incomplete pushup depth; rep not counted"
            if self.state in ("BOTTOM", "PUSHING") and self.peak_reached:
                event = self._complete_rep()
                self.peak_reached = False
            self.state = "PLANK"
            if not incomplete_rep and event is None:
                self.form_ok = True
                self.feedback = "Pushup: Top plank ready"
        elif elbow_angle >= 95:
            if self.state in ("PLANK", "DESCENDING"):
                self.state = "DESCENDING"
                self.feedback = "Pushup: Lower chest steadily"
        else:
            self.state = "BOTTOM"
            self.peak_reached = True
            self.form_ok = True
            self.feedback = "Good pushup depth! Push up"
        if self.state == "BOTTOM" and elbow_angle > 100:
            self.state = "PUSHING"
        return event

    def report(self):
        return {
            "exercise": self.exercise,
            "completed_reps_current_set": self.reps,
            "completed_sets": self.sets,
            "target_reps_per_set": self.target_reps,
            "target_sets": self.target_sets,
            "invalid_reps": self.invalid_reps,
            "duration_seconds": round(time.time() - self.started),
            "active_seconds": round(self.active_seconds),
        }


def main():
    trackers = {}
    active_ex = None
    mic_listener = None
    camera = None
    last_active_update = None

    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", default="auto", help="auto | squat | bicep_curl | pushup")
    parser.add_argument("--confidence", type=float, default=0.65)
    parser.add_argument("--stability", type=float, default=0.55)
    parser.add_argument("--camera", type=int, default=int(os.getenv("CAMERA_INDEX", "0")))
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument("--sets", type=int, default=3)
    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument("--no-mic", action="store_true")
    parser.add_argument("--no-ui", action="store_true", help="Use the existing OpenCV window instead of the PyQt6 dashboard")
    args = parser.parse_args()

    if not 0.0 <= args.confidence <= 1.0:
        raise ValueError("--confidence must be between 0.0 and 1.0 inclusive.")
    if not 0.0 <= args.stability <= 1.0:
        raise ValueError("--stability must be between 0.0 and 1.0 inclusive.")
    if args.reps < 1:
        raise ValueError("--reps must be at least 1.")
    if args.sets < 1:
        raise ValueError("--sets must be at least 1.")
    if args.camera < 0:
        raise ValueError("--camera must be non-negative.")

    if not POSE_MODEL.is_file():
        raise FileNotFoundError(f"YOLO pose model missing: {POSE_MODEL}")
    if not CNN_MODEL.is_file():
        raise FileNotFoundError(f"CNN model missing: {CNN_MODEL}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Inference device:", device)

    pose_model = YOLO(str(POSE_MODEL))
    classifier = ExerciseClassifier(CNN_MODEL, device=device)
    valid_classes = [ExerciseClassifier.normalize_label(c) for c in classifier.classes]

    initial_ex = ExerciseClassifier.normalize_label(args.exercise)
    if initial_ex != "auto" and initial_ex not in valid_classes:
        raise ValueError(f"Unknown exercise '{initial_ex}'. Available: {valid_classes}")

    active_ex = "squat" if initial_ex == "auto" else initial_ex
    state_lock = threading.Lock()
    control_state = {
        "mode": "auto" if initial_ex == "auto" else "voice_locked",
        "active_exercise": active_ex,
        "pending_voice_msg": None,
        "reset_requested": False,
    }

    trackers = {ex: ExerciseTracker(ex, args.reps, args.sets) for ex in valid_classes}
    voice = VoiceCoach(enabled=not args.no_voice)
    runtime_state = {
        "paused": False,
        "shutdown_requested": False,
        "mic_enabled": not args.no_mic,
    }

    def reset_active_tracker():
        with state_lock:
            current_exercise = control_state["active_exercise"]
            trackers[current_exercise].reset()
        classifier.reset_history()

    def select_exercise(exercise):
        with state_lock:
            if exercise is None:
                control_state["mode"] = "auto"
            elif exercise in trackers:
                control_state["mode"] = "voice_locked"
                control_state["active_exercise"] = exercise

    def handle_shortcut(key):
        if key == "q":
            runtime_state["shutdown_requested"] = True
        elif key == "r":
            reset_active_tracker()
        elif key == "a":
            select_exercise(None)
            voice.say("Auto mode enabled", priority=True)
        elif key == "1" and "squat" in trackers:
            select_exercise("squat")
            voice.say("Switched to squat", priority=True)
        elif key == "2" and "bicep_curl" in trackers:
            select_exercise("bicep_curl")
            voice.say("Switched to bicep curl", priority=True)
        elif key == "3" and "pushup" in trackers:
            select_exercise("pushup")
            voice.say("Switched to pushup", priority=True)

    def guarded_handle_utterance(text):
        if runtime_state["mic_enabled"]:
            handle_utterance(text)

    def handle_utterance(text):
        with state_lock:
            cur_ex = control_state["active_exercise"]
            cur_tracker = trackers[cur_ex]
            decision = route_voice_intent(text, cur_ex, cur_tracker, trackers)

            if decision["reset_requested"]:
                control_state["reset_requested"] = True
            if decision["mode"] is not None:
                control_state["mode"] = decision["mode"]
            if decision["active_exercise"] is not None:
                control_state["active_exercise"] = decision["active_exercise"]
            reply = decision["reply"]

            if reply:
                mic_listener.last_reply = reply
                control_state["pending_voice_msg"] = reply
                print(f"[Flex Reply]: {reply}")

    mic_listener = VoiceCommandListener(guarded_handle_utterance, enabled=not args.no_mic)

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}. Check macOS camera permission.")

    for _ in range(15):
        ok, _ = camera.read()
        if ok:
            break
        time.sleep(0.05)

    dashboard = None
    qt_app = None
    if not args.no_ui:
        try:
            from PyQt6.QtWidgets import QApplication
            from src.ui_dashboard import FlexAIDashboard

            qt_app = QApplication.instance() or QApplication(sys.argv)
            dashboard = FlexAIDashboard(
                DATA_DIR,
                callbacks={
                    "end_session": lambda: runtime_state.__setitem__("shutdown_requested", True),
                    "toggle_voice": lambda: setattr(voice, "enabled", not voice.enabled),
                    "toggle_pause": lambda: runtime_state.__setitem__("paused", not runtime_state["paused"]),
                    "select_exercise": select_exercise,
                    "reset": reset_active_tracker,
                    "toggle_mic": lambda: runtime_state.__setitem__("mic_enabled", not runtime_state["mic_enabled"]),
                    "shortcut": handle_shortcut,
                },
            )
            dashboard.show()
        except Exception as exc:
            print(f"PyQt6 dashboard unavailable; using OpenCV window: {exc}")

    last_auto_switch = 0.0
    last_active_update = time.monotonic()
    failed_reads = 0
    voice.say("Flex AI Trainer ready.")
    print("Mode:", control_state["mode"], "| Speak naturally in English or Hinglish")
    print("Keys: Q = Save & Quit | R = Reset | A = Auto Mode | 1=Squat 2=Bicep Curl 3=Pushup")

    try:
        while True:
            if runtime_state["shutdown_requested"]:
                break
            ok, frame = camera.read()
            if not ok or frame is None:
                failed_reads += 1
                if failed_reads <= 10:
                    time.sleep(0.03)
                    continue
                print("Camera frame unavailable after retries.")
                break
            failed_reads = 0

            frame = cv2.flip(frame, 1)
            prediction = classifier.predict(frame)
            stable_label = ExerciseClassifier.normalize_label(prediction["stable_label"])

            with state_lock:
                if control_state["pending_voice_msg"]:
                    voice.say(control_state["pending_voice_msg"], priority=True)
                    control_state["pending_voice_msg"] = None
                if control_state["reset_requested"]:
                    trackers[control_state["active_exercise"]].reset()
                    control_state["reset_requested"] = False

                mode = control_state["mode"]
                active_ex = control_state["active_exercise"]

                if (
                    mode == "auto"
                    and stable_label in trackers
                    and stable_label != active_ex
                    and prediction["stable_confidence"] >= args.confidence
                    and prediction["stability"] >= args.stability
                    and (time.time() - last_auto_switch) > 2.5
                ):
                    control_state["active_exercise"] = stable_label
                    active_ex = stable_label
                    last_auto_switch = time.time()
                    voice.say(f"Switched to {active_ex.replace('_', ' ')}", priority=True)

            tracker = trackers[active_ex]
            now = time.monotonic()
            tracker.active_seconds += max(0.0, now - last_active_update)
            last_active_update = now

            if mode == "voice_locked":
                gate_pass = True
            else:
                gate_pass = (
                    stable_label == active_ex
                    and prediction["stable_confidence"] >= args.confidence
                    and prediction["stability"] >= args.stability
                )

            pose_results = pose_model.predict(
                frame, conf=0.40, imgsz=640, device=device, verbose=False
            )
            display = pose_results[0].plot()
            joint_angle = None

            if gate_pass and not runtime_state["paused"]:
                kp = pose_results[0].keypoints
                if kp is not None and len(kp) > 0 and kp.conf is not None:
                    pts = kp.xy[0].cpu().numpy()
                    confs = kp.conf[0].cpu().numpy()
                    event, joint_angle = tracker.update_from_keypoints(pts, confs)
                    if event == "rep":
                        voice.say(str(tracker.reps), priority=True)
                    elif event == "set":
                        voice.say(f"Set {tracker.sets} complete! Great job.", priority=True)
                else:
                    tracker.block("Pose not detected clearly")
            elif not runtime_state["paused"]:
                tracker.block(f"Detecting movement... (CNN sees {stable_label})")

            lines = [
                f"FLEX AI | Mode: {mode.upper()} | Active: {active_ex.upper()}",
                f"CNN: {prediction['label']} ({prediction['confidence']:.0%}) | Stable: {stable_label} ({prediction['stable_confidence']:.0%})",
                f"State: {tracker.state} | Angle: {joint_angle:.1f}" if joint_angle is not None else f"State: {tracker.state} | Angle: --",
                f"Reps: {tracker.reps}/{tracker.target_reps}   Sets: {tracker.sets}/{tracker.target_sets}",
                f"Feedback: {tracker.feedback[:65]}",
                f"Heard: '{mic_listener.last_heard[:32]}' -> {mic_listener.last_reply[:38]}" if mic_listener.last_heard else f"Voice ({mic_listener.status}): Speak exercise, form check, or auto",
            ]
            for idx, line in enumerate(lines):
                color = (0, 255, 0) if idx in (0, 3) else (255, 255, 255)
                cv2.putText(display, line, (20, 35 + idx * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

            if dashboard is not None:
                dashboard.publish_state({
                    "frame": display,
                    "tracker": {
                        "reps": tracker.reps,
                        "sets": tracker.sets,
                        "target_reps": tracker.target_reps,
                        "target_sets": tracker.target_sets,
                        "active_seconds": tracker.active_seconds,
                        "feedback": tracker.feedback,
                    },
                    "active_exercise": active_ex,
                    "mode": mode,
                    "gate_pass": gate_pass,
                    "paused": runtime_state["paused"],
                    "pose_available": pose_results[0].keypoints is not None,
                    "prediction": prediction,
                    "voice_enabled": voice.enabled,
                    "mic_enabled": runtime_state["mic_enabled"],
                    "camera_active": True,
                    "heard": mic_listener.last_heard,
                    "reply": mic_listener.last_reply,
                    "exercises": tuple(trackers),
                    "parameters": {
                        "confidence": args.confidence,
                        "stability": args.stability,
                        "reps": args.reps,
                        "sets": args.sets,
                        "device": device,
                        "camera": args.camera,
                    },
                })
                qt_app.processEvents()
            else:
                cv2.imshow("FLEX AI TRAINER - Pose + Voice", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("r"), ord("a"), ord("1"), ord("2"), ord("3")):
                    handle_shortcut(chr(key))

    finally:
        active_tracker = trackers.get(active_ex)
        if active_tracker is not None and last_active_update is not None:
            active_tracker.active_seconds += max(0.0, time.monotonic() - last_active_update)
        if mic_listener is not None:
            mic_listener.stop_event.set()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        summary = {
            "saved_at": datetime.now().isoformat(),
            "exercises": {
                ex: t.report()
                for ex, t in trackers.items()
                if t.sets > 0 or t.reps > 0 or t.invalid_reps > 0 or ex == active_ex
            },
        }
        output = DATA_DIR / f"cnn_session_{datetime.now():%Y%m%d_%H%M%S}.json"
        output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("Saved session:", output)


if __name__ == "__main__":
    main()
