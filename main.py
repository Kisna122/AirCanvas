"""Camera-based gesture drawing board built with OpenCV and MediaPipe Tasks."""

from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarkerResult,
)


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path.home() / ".cache" / "handgature" / "hand_landmarker.task"
WINDOW_NAME = "Handgature - Digital Board"
PANEL_WIDTH = 186
DWELL_SELECT_SECONDS = 0.55
MENU_ITEMS = [
    ("RED", "Red"),
    ("GREEN", "Green"),
    ("BLUE", "Blue"),
    ("YELLOW", "Yellow"),
    ("WHITE", "White"),
    ("ERASER", "Erase"),
    ("RAINBOW", "Rainbow"),
    ("SMALLER", "Brush -"),
    ("BIGGER", "Brush +"),
    ("UNDO", "Undo"),
    ("CLEAR", "Clear"),
    ("SAVE", "Save"),
    ("CLOSE", "Close"),
]

COLORS: list[tuple[str, tuple[int, int, int]]] = [
    ("RED", (50, 55, 245)),
    ("GREEN", (40, 220, 60)),
    ("BLUE", (245, 70, 45)),
    ("YELLOW", (40, 225, 255)),
    ("WHITE", (245, 245, 245)),
]
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def ensure_hand_model(model_path: Path) -> Path:
    """Fetch the official hand landmark model once when it is not cached."""
    if model_path.is_file():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = model_path.with_suffix(".download")
    print("Downloading the MediaPipe hand model (first run only)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary_path)
        temporary_path.replace(model_path)
    except (OSError, urllib.error.URLError) as error:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download the hand tracking model. Check your internet "
            "connection and try again."
        ) from error
    print(f"Hand model cached at {model_path}")
    return model_path


class HandgatureBoard:
    """Render a webcam feed, gesture dock, and hand-controlled ink."""

    def __init__(self, camera_index: int = 0, model_path: Path = MODEL_PATH) -> None:
        self.camera_index = camera_index
        self.model_path = model_path
        self.capture: cv2.VideoCapture | None = None
        self.detector: HandLandmarker | None = None
        self.drawing_layer: np.ndarray | None = None
        self.current_color = COLORS[-1][1]
        self.current_color_name = COLORS[-1][0]
        self.brush_size = 5
        self.eraser_enabled = False
        self.rainbow_enabled = False
        self.rainbow_hue = 0
        self.previous_point: tuple[int, int] | None = None
        self.smoothed_point: tuple[int, int] | None = None
        self.drawing_active = False
        self.menu_open = False
        self.confirm_clear = False
        self.menu_hitboxes: list[tuple[tuple[int, int, int, int], str]] = []
        self.confirm_hitboxes: list[tuple[tuple[int, int, int, int], str]] = []
        self.open_palm_since: float | None = None
        self.open_palm_latched = False
        self.menu_cursor: tuple[int, int] | None = None
        self.fist_latched = False
        self.hovered_action: str | None = None
        self.hover_started_at = 0.0
        self.hover_progress = 0.0
        self.stroke_history: list[np.ndarray] = []
        self.max_history = 12
        self.save_requested = False
        self.running = True
        self.last_timestamp_ms = 0

    def _create_detector(self) -> HandLandmarker:
        model_path = ensure_hand_model(self.model_path)
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return HandLandmarker.create_from_options(options)

    def _apply_action(self, action: str) -> None:
        if action == "ERASER":
            self.eraser_enabled = True
            self.rainbow_enabled = False
        elif action == "RAINBOW":
            self.rainbow_enabled = not self.rainbow_enabled
            self.eraser_enabled = False
        elif action == "SMALLER":
            self.brush_size = max(1, self.brush_size - 1)
        elif action == "BIGGER":
            self.brush_size = min(40, self.brush_size + 1)
        elif action == "UNDO":
            self._undo()
        elif action == "CLEAR":
            self.confirm_clear = True
            self.menu_open = False
            self.previous_point = None
        elif action == "SAVE":
            self.save_requested = True
            self.menu_open = False
        elif action == "CLOSE":
            self.menu_open = False
        else:
            for name, color in COLORS:
                if action == name:
                    self.current_color_name = name
                    self.current_color = color
                    self.eraser_enabled = False
                    self.rainbow_enabled = False
                    break

    def _remember_drawing(self) -> None:
        if self.drawing_layer is not None:
            self.stroke_history.append(self.drawing_layer.copy())
            if len(self.stroke_history) > self.max_history:
                self.stroke_history.pop(0)

    def _undo(self) -> None:
        if not self.stroke_history or self.drawing_layer is None:
            return
        self.drawing_layer = self.stroke_history.pop()
        self.previous_point = None
        self.smoothed_point = None
        print("Undid the last stroke or board change.")

    def _clear_board(self) -> None:
        if self.drawing_layer is not None:
            self._remember_drawing()
            self.drawing_layer.fill(0)
        self.previous_point = None
        self.smoothed_point = None
        self.confirm_clear = False
        print("Board cleared.")

    @staticmethod
    def _draw_panel(
        frame: np.ndarray,
        top_left: tuple[int, int],
        bottom_right: tuple[int, int],
        color: tuple[int, int, int],
    ) -> None:
        border = tuple(min(255, channel + 22) for channel in color)
        cv2.rectangle(frame, top_left, bottom_right, color, -1)
        cv2.rectangle(frame, top_left, bottom_right, border, 1)

    def _draw_interface(self, frame: np.ndarray, tracking: bool) -> None:
        height, width = frame.shape[:2]
        overlay = frame.copy()
        self._draw_panel(overlay, (16, 16), (width - 16, 66), (24, 27, 31))
        self._draw_panel(overlay, (16, 82), (PANEL_WIDTH, height - 74), (24, 27, 31))
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)

        cv2.circle(frame, (39, 41), 10, (195, 219, 122), -1, cv2.LINE_AA)
        cv2.circle(frame, (39, 41), 4, (24, 27, 31), -1, cv2.LINE_AA)
        cv2.putText(frame, "GESTURE STUDIO", (58, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 246, 239), 2, cv2.LINE_AA)

        active_tool = "ERASER" if self.eraser_enabled else "RAINBOW" if self.rainbow_enabled else self.current_color_name
        state = "HAND CONNECTED" if tracking else "SHOW YOUR HAND"
        state_color = (120, 220, 170) if tracking else (156, 165, 171)
        badge_left = max(225, width - 200)
        self._draw_panel(frame, (badge_left, 27), (badge_left + 169, 55), (38, 43, 46))
        cv2.circle(frame, (badge_left + 14, 41), 4, state_color, -1, cv2.LINE_AA)
        cv2.putText(frame, state, (badge_left + 26, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (222, 226, 218), 1, cv2.LINE_AA)

        cv2.putText(frame, "YOUR BOARD", (31, 119), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (149, 161, 162), 1, cv2.LINE_AA)
        cv2.putText(frame, "Air canvas", (31, 153), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (241, 241, 232), 2, cv2.LINE_AA)
        cv2.line(frame, (31, 171), (PANEL_WIDTH - 15, 171), (59, 64, 66), 1, cv2.LINE_AA)

        color = (150, 152, 149) if self.eraser_enabled else (115, 220, 190) if self.rainbow_enabled else self.current_color
        cv2.circle(frame, (43, 201), 8, color, -1, cv2.LINE_AA)
        cv2.putText(frame, f"{active_tool}  /  {self.brush_size}px", (60, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (234, 237, 228), 1, cv2.LINE_AA)
        cv2.putText(frame, "GESTURES", (31, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (149, 161, 162), 1, cv2.LINE_AA)

        hints = [
            ("ONE FINGER", "draw a stroke"),
            ("OPEN PALM", "open / close dock"),
            ("TWO FINGERS", "point and hold to select"),
            ("FIST", "increase brush size"),
        ]
        y = 281
        for gesture, description in hints:
            cv2.putText(frame, gesture, (31, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (194, 215, 167), 1, cv2.LINE_AA)
            cv2.putText(frame, description, (31, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (175, 181, 176), 1, cv2.LINE_AA)
            y += 55

        cv2.putText(frame, "KEYBOARD BACKUP", (31, height - 135), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (149, 161, 162), 1, cv2.LINE_AA)
        cv2.putText(frame, "1-5 color   E erase   R rainbow", (31, height - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (204, 207, 199), 1, cv2.LINE_AA)
        cv2.putText(frame, "C clear   Z undo   S save   Q quit", (31, height - 91), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (204, 207, 199), 1, cv2.LINE_AA)

        self.menu_hitboxes.clear()
        self.confirm_hitboxes.clear()
        if self.menu_open:
            self._draw_gesture_menu(frame)
        elif self.confirm_clear:
            self._draw_clear_confirmation(frame)

        if self.menu_cursor is not None:
            cv2.circle(frame, self.menu_cursor, 13, (215, 239, 159), 2, cv2.LINE_AA)
            cv2.circle(frame, self.menu_cursor, 4, (215, 239, 159), -1, cv2.LINE_AA)

    def _draw_gesture_menu(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        left, right = 18, width - 18
        top, bottom = 82, min(262, height - 14)
        overlay = frame.copy()
        self._draw_panel(overlay, (left, top), (right, bottom), (23, 27, 29))
        cv2.addWeighted(overlay, 0.96, frame, 0.04, 0, frame)
        cv2.putText(frame, "GESTURE DOCK", (left + 18, top + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (195, 219, 122), 1, cv2.LINE_AA)
        cv2.putText(frame, "One finger to select  ·  Open palm to close", (left + 155, top + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (187, 194, 190), 1, cv2.LINE_AA)

        available_width = right - left - 24
        columns = 7
        gap = 7
        cell_width = (available_width - (columns - 1) * gap) // columns
        cell_height = 54
        for index, (action, label) in enumerate(MENU_ITEMS):
            row, column = divmod(index, columns)
            x1 = left + 12 + column * (cell_width + gap)
            y1 = top + 43 + row * (cell_height + 8)
            rect = (x1, y1, x1 + cell_width, y1 + cell_height)
            active = (
                action == self.current_color_name and not self.eraser_enabled and not self.rainbow_enabled
                or action == "ERASER" and self.eraser_enabled
                or action == "RAINBOW" and self.rainbow_enabled
            )
            hovered = self.menu_cursor is not None and x1 <= self.menu_cursor[0] <= rect[2] and y1 <= self.menu_cursor[1] <= rect[3]
            fill = (54, 60, 55) if hovered else (43, 48, 48) if active else (33, 38, 39)
            self._draw_panel(frame, (x1, y1), (rect[2], rect[3]), fill)
            if self.hovered_action == action:
                progress_width = int((rect[2] - rect[0] - 8) * self.hover_progress)
                cv2.rectangle(frame, (x1 + 4, rect[3] - 5), (x1 + 4 + progress_width, rect[3] - 3), (195, 219, 122), -1)
            if action in {name for name, _ in COLORS}:
                swatch = next(color for name, color in COLORS if name == action)
                cv2.circle(frame, (x1 + 16, y1 + 27), 7, swatch, -1, cv2.LINE_AA)
                text_x = x1 + 29
            else:
                text_x = x1 + 10
            text_color = (225, 232, 214) if active or hovered else (224, 226, 220)
            cv2.putText(frame, label, (text_x, y1 + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.39, text_color, 1, cv2.LINE_AA)
            self.menu_hitboxes.append((rect, action))

    def _draw_clear_confirmation(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        box_width, box_height = min(430, width - 36), 165
        left = (width - box_width) // 2
        top = (height - box_height) // 2
        overlay = frame.copy()
        self._draw_panel(overlay, (left, top), (left + box_width, top + box_height), (25, 29, 31))
        cv2.addWeighted(overlay, 0.97, frame, 0.03, 0, frame)
        cv2.putText(frame, "CLEAR THE BOARD?", (left + 22, top + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (247, 232, 217), 2, cv2.LINE_AA)
        cv2.putText(frame, "Point with two fingers and hold to select.", (left + 22, top + 67), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 195, 190), 1, cv2.LINE_AA)
        confirm = (left + 20, top + 92, left + box_width // 2 - 7, top + 143)
        cancel = (left + box_width // 2 + 7, top + 92, left + box_width - 20, top + 143)
        for rect, label, action, fill in (
            (confirm, "HOLD TO CLEAR", "CONFIRM", (92, 63, 54)),
            (cancel, "CANCEL", "CANCEL", (48, 57, 55)),
        ):
            hovered = self.menu_cursor is not None and rect[0] <= self.menu_cursor[0] <= rect[2] and rect[1] <= self.menu_cursor[1] <= rect[3]
            selected_fill = (118, 79, 62) if action == "CONFIRM" else (64, 77, 70)
            self._draw_panel(frame, (rect[0], rect[1]), (rect[2], rect[3]), selected_fill if hovered else fill)
            if self.hovered_action == action:
                progress_width = int((rect[2] - rect[0] - 8) * self.hover_progress)
                cv2.rectangle(frame, (rect[0] + 4, rect[3] - 5), (rect[0] + 4 + progress_width, rect[3] - 3), (195, 219, 122), -1)
            cv2.putText(frame, label, (rect[0] + 12, rect[1] + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (239, 240, 230), 1, cv2.LINE_AA)
            self.confirm_hitboxes.append((rect, action))

    def _draw_hand(self, frame: np.ndarray, landmarks: list[object]) -> tuple[int, int]:
        height, width = frame.shape[:2]
        points = [
            (int(point.x * width), int(point.y * height))
            for point in landmarks
        ]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (245, 245, 242), 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 4, (45, 55, 245), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 4, (248, 248, 245), 1, cv2.LINE_AA)
        return points[8]

    def _draw_stroke(self, point: tuple[int, int]) -> None:
        if self.drawing_layer is None:
            return
        stroke_color = (0, 0, 0, 0) if self.eraser_enabled else (*self.current_color, 255)
        thickness = max(8, self.brush_size * 4) if self.eraser_enabled else self.brush_size
        if self.previous_point is None:
            self._remember_drawing()
            cv2.circle(
                self.drawing_layer,
                point,
                max(1, thickness // 2),
                stroke_color,
                -1,
                cv2.LINE_AA,
            )
        else:
            cv2.line(
                self.drawing_layer,
                self.previous_point,
                point,
                stroke_color,
                thickness,
                cv2.LINE_AA,
            )
        self.previous_point = point

    def _composite_ink(self, frame: np.ndarray) -> np.ndarray:
        if self.drawing_layer is None:
            return frame
        alpha = self.drawing_layer[:, :, 3:4].astype(np.float32) / 255.0
        blended = (
            frame.astype(np.float32) * (1.0 - alpha)
            + self.drawing_layer[:, :, :3].astype(np.float32) * alpha
        )
        return np.clip(blended, 0, 255).astype(np.uint8)

    def _draw_footer(self, frame: np.ndarray, tracking: bool) -> None:
        height, width = frame.shape[:2]
        top = height - 44
        overlay = frame.copy()
        self._draw_panel(overlay, (PANEL_WIDTH + 20, top), (width - 18, height - 12), (24, 27, 31))
        cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)
        hint = "Point with one finger and move to draw" if tracking else "Bring one hand into view"
        if self.menu_open:
            hint = "Point with two fingers and hold briefly to select"
        elif self.confirm_clear:
            hint = "Point with two fingers at CLEAR or CANCEL"
        elif self.drawing_active:
            hint = "Drawing  ·  lift your index finger to stop"
        cv2.putText(
            frame,
            hint,
            (PANEL_WIDTH + 39, height - 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (222, 226, 218),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _is_open_palm(landmarks: list[object]) -> bool:
        extended = sum(
            landmarks[tip].y < landmarks[pip].y
            for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
        )
        thumb_span = float(
            np.hypot(
                landmarks[4].x - landmarks[5].x,
                landmarks[4].y - landmarks[5].y,
            )
        )
        return extended >= 3 and thumb_span > 0.09

    @staticmethod
    def _is_pointing(landmarks: list[object]) -> bool:
        index_extended = landmarks[8].y < landmarks[6].y
        other_fingers_folded = all(
            landmarks[tip].y > landmarks[pip].y
            for tip, pip in ((12, 10), (16, 14), (20, 18))
        )
        return index_extended and other_fingers_folded

    @staticmethod
    def _is_two_finger_select(landmarks: list[object]) -> bool:
        index_and_middle_extended = all(
            landmarks[tip].y < landmarks[pip].y
            for tip, pip in ((8, 6), (12, 10))
        )
        other_fingers_folded = all(
            landmarks[tip].y > landmarks[pip].y
            for tip, pip in ((16, 14), (20, 18))
        )
        return index_and_middle_extended and other_fingers_folded

    @staticmethod
    def _is_fist(landmarks: list[object]) -> bool:
        folded_fingers = sum(
            landmarks[tip].y > landmarks[pip].y
            for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
        )
        return folded_fingers == 4

    def _select_dock_item(self, point: tuple[int, int]) -> None:
        for (left, top, right, bottom), action in self.menu_hitboxes:
            if left <= point[0] <= right and top <= point[1] <= bottom:
                self._apply_action(action)
                self.menu_open = False
                return

    def _select_confirmation(self, point: tuple[int, int]) -> None:
        for (left, top, right, bottom), action in self.confirm_hitboxes:
            if left <= point[0] <= right and top <= point[1] <= bottom:
                if action == "CONFIRM":
                    self._clear_board()
                else:
                    self.confirm_clear = False
                return

    def _update_hover_selection(
        self,
        point: tuple[int, int],
        hitboxes: list[tuple[tuple[int, int, int, int], str]],
    ) -> None:
        action = next(
            (
                action
                for (left, top, right, bottom), action in hitboxes
                if left <= point[0] <= right and top <= point[1] <= bottom
            ),
            None,
        )
        now = time.monotonic()
        if action != self.hovered_action:
            self.hovered_action = action
            self.hover_started_at = now
            self.hover_progress = 0.0
            return
        if action is None:
            self.hover_progress = 0.0
            return

        self.hover_progress = min(
            1.0,
            (now - self.hover_started_at) / DWELL_SELECT_SECONDS,
        )
        if self.hover_progress >= 1.0:
            if self.menu_open:
                self._select_dock_item(point)
            elif self.confirm_clear:
                self._select_confirmation(point)
            self.hovered_action = None
            self.hover_progress = 0.0

    def _handle_hand(self, result: HandLandmarkerResult, frame: np.ndarray) -> None:
        self.drawing_active = False
        if not result.hand_landmarks:
            self.previous_point = None
            self.smoothed_point = None
            self.open_palm_since = None
            self.open_palm_latched = False
            self.fist_latched = False
            self.menu_cursor = None
            self.hovered_action = None
            self.hover_progress = 0.0
            return

        landmarks = result.hand_landmarks[0]
        height, width = frame.shape[:2]
        tip = self._draw_hand(frame, landmarks)
        open_palm = self._is_open_palm(landmarks)
        pointing = self._is_pointing(landmarks)
        two_finger_select = self._is_two_finger_select(landmarks)
        fist = self._is_fist(landmarks)
        index = landmarks[8]
        cursor = (int(index.x * width), int(index.y * height))
        self.menu_cursor = cursor if self.menu_open or self.confirm_clear else None

        if open_palm:
            if self.open_palm_since is None:
                self.open_palm_since = time.monotonic()
            elif not self.open_palm_latched and time.monotonic() - self.open_palm_since >= 0.65:
                self.menu_open = not self.menu_open
                self.confirm_clear = False
                self.open_palm_latched = True
                self.previous_point = None
                self.smoothed_point = None
                self.hovered_action = None
                self.hover_progress = 0.0
                self.menu_cursor = cursor if self.menu_open else None
            self.previous_point = None
            self.smoothed_point = None
            self.fist_latched = False
            return
        else:
            self.open_palm_since = None
            self.open_palm_latched = False

        if fist:
            if not self.fist_latched:
                self.brush_size = min(40, self.brush_size + 1)
                self.fist_latched = True
            self.previous_point = None
            self.smoothed_point = None
            self.drawing_active = False
            return
        self.fist_latched = False

        if self.menu_open:
            self.previous_point = None
            if not two_finger_select:
                self.hovered_action = None
                self.hover_progress = 0.0
            else:
                self._update_hover_selection(cursor, self.menu_hitboxes)
            return
        if self.confirm_clear:
            self.previous_point = None
            if not two_finger_select:
                self.hovered_action = None
                self.hover_progress = 0.0
            else:
                self._update_hover_selection(cursor, self.confirm_hitboxes)
            return

        if self.rainbow_enabled:
            self.rainbow_hue = (self.rainbow_hue + 3) % 180
            hsv_color = np.uint8([[[self.rainbow_hue, 235, 255]]])
            bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0, 0]
            self.current_color = tuple(int(value) for value in bgr_color)

        if pointing:
            self.drawing_active = True
            if self.smoothed_point is None:
                self.smoothed_point = tip
            else:
                self.smoothed_point = (
                    int(self.smoothed_point[0] * 0.35 + tip[0] * 0.65),
                    int(self.smoothed_point[1] * 0.35 + tip[1] * 0.65),
                )
            self._draw_stroke(self.smoothed_point)
        else:
            self.previous_point = None
            self.smoothed_point = None

        label = "DRAWING" if self.drawing_active else "ONE FINGER TO DRAW"
        label_y = max(133, min(height - 70, tip[1] - 18))
        cv2.putText(
            frame,
            label,
            (max(8, min(width - 180, tip[0] + 14)), label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (70, 235, 250),
            2,
            cv2.LINE_AA,
        )

    def _save_board(self, frame: np.ndarray) -> None:
        output = frame.copy()
        filename = f"handgature-{time.strftime('%Y%m%d-%H%M%S')}.png"
        if cv2.imwrite(filename, output):
            print(f"Saved board to {Path(filename).resolve()}")
        else:
            print("Could not save the board image.")

    def _handle_key(self, key: int) -> None:
        if key in (ord("q"), 27):
            self.running = False
        elif key == ord("c"):
            self._clear_board()
        elif key == ord("s"):
            self.save_requested = True
        elif key == ord("z"):
            self._undo()
        elif key == ord("e"):
            self.eraser_enabled = not self.eraser_enabled
            self.rainbow_enabled = False
        elif key == ord("r"):
            self.rainbow_enabled = not self.rainbow_enabled
            self.eraser_enabled = False
        elif key in (ord("+"), ord("="), ord("]")):
            self.brush_size = min(40, self.brush_size + 1)
        elif key in (ord("-"), ord("_"), ord("[")):
            self.brush_size = max(1, self.brush_size - 1)
        elif ord("1") <= key <= ord("5"):
            self._apply_action(COLORS[key - ord("1")][0])

    def run(self) -> None:
        self.capture = cv2.VideoCapture(self.camera_index)
        if not self.capture.isOpened():
            raise RuntimeError(
                f"Could not open camera {self.camera_index}. Check the camera "
                "connection or try --camera 1."
            )
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        try:
            self.detector = self._create_detector()
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            print("Handgature is running. One finger draws; two fingers select; a fist increases brush size.")
            print("Hold an open palm briefly to open or close the gesture dock.")
            print("Keys: 1-5 colors | E eraser | R rainbow | +/- brush | C clear | Z undo | S save | Q quit")

            while self.running:
                success, frame = self.capture.read()
                if not success:
                    raise RuntimeError("Camera stopped returning frames.")
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                if self.drawing_layer is None or self.drawing_layer.shape[:2] != (height, width):
                    self.drawing_layer = np.zeros((height, width, 4), dtype=np.uint8)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = max(self.last_timestamp_ms + 1, int(time.monotonic() * 1000))
                self.last_timestamp_ms = timestamp_ms
                result = self.detector.detect_for_video(image, timestamp_ms)

                self._handle_hand(result, frame)
                frame = self._composite_ink(frame)
                self._draw_footer(frame, tracking=bool(result.hand_landmarks))
                self._draw_interface(frame, tracking=bool(result.hand_landmarks))
                if self.save_requested:
                    self._save_board(frame)
                    self.save_requested = False
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key != 0xFF:
                    self._handle_key(key)
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            if self.detector is not None:
                self.detector.close()
            if self.capture is not None:
                self.capture.release()
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw in the air with a webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0).")
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help=f"MediaPipe hand model path (default: {MODEL_PATH}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    HandgatureBoard(camera_index=args.camera, model_path=args.model).run()


if __name__ == "__main__":
    main()
