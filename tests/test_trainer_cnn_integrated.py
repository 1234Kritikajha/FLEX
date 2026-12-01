"""Hardware-free unit tests for the trainer's core logic."""
import math
import sys
import types

import pytest


if "ultralytics" not in sys.modules:
    ultralytics_stub = types.ModuleType("ultralytics")
    ultralytics_stub.YOLO = object
    sys.modules["ultralytics"] = ultralytics_stub

# The tests exercise geometry, state machines, and routing only; no model is needed.
classifier_stub = types.ModuleType("src.exercise_classifier")


class _ExerciseClassifierStub:
    pass


classifier_stub.ExerciseClassifier = _ExerciseClassifierStub
sys.modules["src.exercise_classifier"] = classifier_stub

from trainer_cnn_integrated import ExerciseTracker, calc_angle, route_voice_intent


def test_calc_angle_handles_right_straight_and_zero_length_segments():
    assert calc_angle((1, 0), (0, 0), (0, 1)) == pytest.approx(90.0)
    assert calc_angle((-1, 0), (0, 0), (1, 0)) == pytest.approx(180.0)

    angle = calc_angle((0, 0), (0, 0), (1, 0))
    assert angle is None
    assert angle is None or not math.isnan(angle)


def _complete_rep(tracker):
    if tracker.exercise == "squat":
        tracker._step_squat(160, 20)
        tracker._step_squat(140, 20)
        tracker._step_squat(100, 20)
        tracker._step_squat(120, 20)
        return tracker._step_squat(160, 20)
    if tracker.exercise == "bicep_curl":
        tracker._step_bicep_curl(160)
        tracker._step_bicep_curl(100)
        tracker._step_bicep_curl(50)
        tracker._step_bicep_curl(100)
        return tracker._step_bicep_curl(160)
    tracker._step_pushup(160)
    tracker._step_pushup(120)
    tracker._step_pushup(90)
    tracker._step_pushup(120)
    return tracker._step_pushup(160)


def _incomplete_rep(tracker):
    if tracker.exercise == "squat":
        tracker._step_squat(160, 20)
        return tracker._step_squat(140, 20) or tracker._step_squat(160, 20)
    if tracker.exercise == "bicep_curl":
        tracker._step_bicep_curl(160)
        return tracker._step_bicep_curl(100) or tracker._step_bicep_curl(160)
    tracker._step_pushup(160)
    return tracker._step_pushup(120) or tracker._step_pushup(160)


@pytest.mark.parametrize("exercise", ["squat", "bicep_curl", "pushup"])
def test_exercise_tracker_counts_full_reps_and_completes_sets(exercise):
    tracker = ExerciseTracker(exercise, reps_per_set=2, target_sets=1)

    assert _complete_rep(tracker) == "rep"
    assert tracker.reps == 1
    tracker.last_rep_at = 0  # Bypass debounce; these are unit-test state transitions.
    assert _complete_rep(tracker) == "set"
    assert tracker.reps == 0
    assert tracker.sets == 1


@pytest.mark.parametrize("exercise", ["squat", "bicep_curl", "pushup"])
def test_exercise_tracker_records_incomplete_rom_as_invalid(exercise):
    tracker = ExerciseTracker(exercise)

    assert _incomplete_rep(tracker) is None
    assert tracker.invalid_reps == 1
    assert tracker.form_ok is False
    assert "incomplete" in tracker.feedback.lower()


def test_voice_routing_handles_english_and_hinglish_intents():
    tracker = ExerciseTracker("squat")
    tracker.reps = 4
    tracker.sets = 1
    tracker.invalid_reps = 2
    available = {"squat", "bicep_curl", "pushup"}

    switch = route_voice_intent("Please switch to PUSH-UP!", "squat", tracker, available)
    assert switch["mode"] == "voice_locked"
    assert switch["active_exercise"] == "pushup"

    reset = route_voice_intent("shuru se", "squat", tracker, available)
    assert reset["reset_requested"] is True

    auto = route_voice_intent("automatic mode", "squat", tracker, available)
    assert auto["mode"] == "auto"

    status = route_voice_intent("kitne rep aur form kaisa hai?", "squat", tracker, available)
    assert "4 reps" in status["reply"]
    assert "1 completed sets" in status["reply"]
    assert "2 invalid reps" in status["reply"]

    mood = route_voice_intent("aaj thak gaya hoon", "squat", tracker, available)
    assert "own pace" in mood["reply"].lower()


def test_voice_routing_uses_word_boundaries_for_short_intents():
    tracker = ExerciseTracker("squat")
    decision = route_voice_intent("this automaticity is unrelated", "squat", tracker, {"squat"})

    assert decision["reply"] is None
