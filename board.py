"""Canvas operations, independent of webcam and GUI."""
from pathlib import Path
import cv2
import numpy as np

class Board:
    def __init__(self, width=1060, height=660, history_limit=24):
        self.ink = np.zeros((height, width, 4), np.uint8)
        self.undo_stack = []
        self.redo_stack = []
        self.limit = history_limit
        self.before = None

    def begin(self):
        if self.before is None:
            self.before = self.ink.copy()

    def end(self):
        if self.before is not None and not np.array_equal(self.before, self.ink):
            self.undo_stack.append(self.before)
            self.undo_stack = self.undo_stack[-self.limit:]
            self.redo_stack.clear()
        self.before = None

    def undo(self):
        self.end()
        if self.undo_stack:
            self.redo_stack.append(self.ink.copy())
            self.ink = self.undo_stack.pop()

    def redo(self):
        self.end()
        if self.redo_stack:
            self.undo_stack.append(self.ink.copy())
            self.ink = self.redo_stack.pop()

    def clear(self):
        self.begin(); self.ink.fill(0); self.end()

    def paint(self, a, b, color, size, tool='Pen', target=None):
        layer = self.ink if target is None else target
        rgba = (0,0,0,0) if tool == 'Eraser' else (*color,255)
        if tool == 'Rectangle':
            cv2.rectangle(layer, a, b, rgba, size)
        elif tool == 'Circle':
            center = ((a[0]+b[0])//2, (a[1]+b[1])//2)
            axes = (abs(a[0]-b[0])//2, abs(a[1]-b[1])//2)
            cv2.ellipse(layer, center, axes, 0, 0, 360, rgba, size)
        else:
            cv2.line(layer, a, b, rgba, size)
            if tool != 'Line':
                cv2.circle(layer, b, max(1,size//2), rgba, -1)

    def render(self, background, layer=None):
        layer = self.ink if layer is None else layer
        result = background.copy()
        cv2.copyTo(layer[:,:,:3], layer[:,:,3], result)
        return result

    def export(self, path, dark=False):
        bg = np.full(self.ink.shape[:2]+(3,), 20 if dark else 255, np.uint8)
        if not cv2.imwrite(str(path), self.render(bg)):
            raise OSError('PNG export failed')

    def save(self, path):
        np.savez_compressed(path, ink=self.ink)

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            ink = data['ink']
            if ink.shape == (660,1060,4) and self.ink.shape == (660,1202,4) and ink.dtype == np.uint8:
                padded=np.zeros_like(self.ink); padded[:,:1060]=ink; ink=padded
            if ink.shape != self.ink.shape or ink.dtype != np.uint8:
                raise ValueError('Incompatible board dimensions or format')
            self.begin(); self.ink = ink.copy(); self.end()
