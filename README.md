# AirCanvas — Gesture-controlled digital whiteboard

AirCanvas upgrades the original Handgature project using the same Python, OpenCV and MediaPipe Tasks stack. Draw with a webcam or a mouse. All image processing is local; only the hand-landmark model is downloaded on first use. The application does not transmit camera frames.

## Setup (Windows)

Use the Python environment that ran the original Handgature project, or create a fresh virtual environment with a Python version supported by MediaPipe.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

For an existing environment, install the requirements and run `python main.py`. The model is cached in the original `.cache/handgature` directory. An Internet connection is needed for the first model download. Allow camera access in Windows. Select another camera with `python main.py --camera 1`.

Try drawing without a webcam using `python main.py --no-camera`. Camera initialization failures also fall back to mouse-only mode.

## Gesture controls

| Pose | Action |
| --- | --- |
| Index extended; other three fingers folded | Draw with selected tool |
| Index and middle extended | Move pointer; hold over a button for 1.1 s to select |
| Index, middle and ring extended; little finger folded | Temporary quick eraser; previous tool/color retained |
| Four non-thumb fingers extended | Hold briefly to toggle the side toolbar |
| Four non-thumb fingers folded | Pause |

Thumb position is not used by this version. Joint angles are used rather than vertical fingertip positions. A short stability delay suppresses transient gestures. Keep the hand inside the camera view. Move the fingertip into the logical canvas area to draw, or into a toolbar button to select. Camera mode displays the corresponding cropped part of the webcam feed so drawing aligns with the pointer. Switching poses ends the current stroke; for shapes, move with the drawing gesture and switch to select or pause to commit. If tracking is lost, unfinished shapes are cancelled.

## Tools

- Camera, whiteboard and blackboard modes (camera mode needs working tracking).
- Pen, independent eraser size, rainbow pen, line, rectangle and circle.
- Mouse click/drag drawing and clickable tool buttons. Mouse interaction temporarily takes precedence over gestures.
- 24 undo snapshots; redo; clear confirmation.
- Adjustable joint-angle threshold, hand skeleton toggle, camera preview toggle and FPS/status indicator.
- Window scales to fit the primary screen on systems with Tkinter; drawing uses a fixed logical canvas.

PNG export contains only the artwork on a white background in Whiteboard mode or dark background in the other modes, never the webcam or UI. Existing ink retains its color across mode switches; use a contrasting board background when exporting. Save Board writes a reusable `output/board.npz`; Load Board restores its ink. Saving again overwrites that board file. PNG exports are timestamped in `output/`.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| P / E | Pen / persistent eraser |
| 1–6 | Black, white, red, blue, green, yellow |
| R | Rainbow |
| + / - | Brush thickness |
| Z / Y | Undo / redo |
| M | Cycle board mode |
| C | Clear confirmation |
| S | Export PNG |
| B / L | Save / load reusable board |
| V / H / T | Preview / skeleton / toolbar toggle |
| Q / Esc | Quit; cancels clear confirmation if open |

## Files

- `main.py`: interface, gestures-to-actions and mouse interaction
- `board.py`: drawing, erasing, history, clean export and persistence
- `gestures.py`: joint-angle classifier and pose stability
- `tracking.py`: camera and MediaPipe model integration
- `test_aircanvas.py`: offline regression tests

Run `python -m unittest -v` for the offline tests (OpenCV and NumPy required; MediaPipe is not required for these tests).

## Release status

First upgraded local preview (v2.0). Nine offline tests passed, including synthetic rotated finger poses, temporary erasing, drawing history, shapes, save/load, clean export, clear confirmation and canvas boundaries. Python syntax compilation passed. Real webcam tracking, GUI interaction on Windows and MediaPipe compatibility were not tested in the build environment. Test these on your own computer before replacing the published project. The original model download routine and model cache path are retained; the drawing/UI implementation has been reorganized into separate modules. No original camera snapshots are included for privacy.

## v2.1 interface polish

Grouped tools, separate colour swatches, dedicated tracking settings (G), and a sidebar camera preview that no longer blocks drawing. Camera capture requests 640×480 and inference width is capped at 640 pixels. Binary ink masks use native OpenCV compositing. Actual camera FPS depends on hardware and has not been measured on Windows. Board dimensions are unchanged.

## v2.2 selection polish

The pointer is rendered above all UI layers, including toolbar and confirmation dialog. Gesture selection requires a continuous 1.1-second hold on one control. Moving away or losing the selection pose resets the timer. A button highlight and cursor progress ring show the hold progress; a held button activates once until the pointer leaves or the gesture changes. Mouse clicks remain immediate. Webcam verification remains pending.

## v2.3 window resizing

The desktop window is now resizable and uses the full client area when maximized. HighGUI scales the original logical image and maps mouse clicks back to image coordinates, so the app no longer applies an extra mouse scale. The layout and canvas scale together; unusual window aspect ratios may stretch the display, but saved boards and PNG exports retain their original dimensions. Actual Windows maximize behavior and webcam interaction still require a local check.

## v3.0 welcome and presentation mode

The animated startup screen introduces AirCanvas, then prompts “Say HI using your hand to start”. Hold an open palm for 0.8 seconds; release it before the next toolbar gesture. Enter, Space or the Start drawing button provide a manual fallback. Hold an open palm to collapse or reopen the tools; release it between activations. Tab, T and the side button also toggle the sidebar. The camera preview stays visible when the tools are collapsed unless explicitly disabled in settings. Its position moves to the bottom right; drawing is blocked over the preview. The board expands proportionally when collapsed. Existing artwork and history remain unchanged. New boards export at 1202 × 660; legacy 1060 × 660 boards are accepted and padded on load. The visual welcome animation is rendered locally. No voice or audio input is used. Real webcam and Windows GUI testing remain necessary.
