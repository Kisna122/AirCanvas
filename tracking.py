import time
import urllib.request
import urllib.error
from pathlib import Path
import cv2

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path.home() / ".cache" / "handgature" / "hand_landmarker.task"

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


class Tracker:
    def __init__(self, camera):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        self.mp = mp
        self.cap = cv2.VideoCapture(camera)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError('Camera unavailable')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            self.detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ensure_hand_model(MODEL_PATH))), running_mode=vision.RunningMode.VIDEO, num_hands=1, min_hand_detection_confidence=.55, min_hand_presence_confidence=.5, min_tracking_confidence=.5))
        except Exception:
            self.cap.release(); raise
        self.last = -1
    def read(self):
        ok, frame = self.cap.read()
        if not ok: return None, None
        frame = cv2.flip(frame,1)
        h,w = frame.shape[:2]
        inference = cv2.resize(frame,(640,max(1,round(h*640/w))),interpolation=cv2.INTER_AREA) if w>640 else frame
        rgb = cv2.cvtColor(inference,cv2.COLOR_BGR2RGB)
        ts = max(self.last+1,int(time.monotonic()*1000)); self.last=ts
        result = self.detector.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=rgb),ts)
        return frame, result.hand_landmarks[0] if result.hand_landmarks else None
    def close(self):
        self.cap.release()
        self.detector.close()
