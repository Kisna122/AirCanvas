<h1 align="center">AirCanvas</h1>
<p align="center"><strong>Draw in the air. Create on the canvas.</strong></p>
<p align="center">A gesture-controlled digital whiteboard built with Python and computer vision.</p>

![Version](https://img.shields.io/badge/version-3.0-blue)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand_Tracking-0097A7)

## Overview

AirCanvas turns a webcam into a touchless drawing interface. Draw, erase, select tools and switch canvas modes using hand gestures. Designed for sketches, educational diagrams and interactive presentations, it also supports mouse and keyboard input.

## Features

- Animated welcome screen with palm-gesture startup.
- Camera, whiteboard and blackboard modes with shared drawing history.
- Pen, rainbow brush, line, rectangle, circle and adjustable eraser.
- Quick three-finger eraser that preserves the selected drawing tool.
- Collapsible sidebar with independent camera preview.
- Visible selection cursor, progress ring and 1.1-second dwell to prevent accidental selections.
- Undo, redo, clear confirmation, PNG export and reusable board save/load.
- Resizable window, tracking status, FPS indicator and adjustable gesture settings.

## Gesture controls

| Gesture | Action |
| --- | --- |
| Index finger | Draw |
| Index + middle | Move cursor or hold over a tool for 1.1 seconds |
| Index + middle + ring | Temporary quick eraser |
| Open palm | Start the app; then toggle the sidebar |
| Closed fist | Pause drawing |

Hold an open palm for 0.8 seconds on the welcome screen. Release it before the next palm gesture. Thumb position is not used for classification.

## Getting started

Clone the repository:

```bash
git clone https://github.com/Kisna122/hand-gesture-control.git
cd hand-gesture-control
pip install -r requirements.txt
python main.py
```

Use a Python version supported by MediaPipe. On first launch, the hand-landmark model is downloaded and cached locally. Allow webcam access.

To select an alternate webcam (including a phone configured as a webcam):

```bash
python main.py --camera 1
```

For mouse-only operation:

```bash
python main.py --no-camera
```

Enter, Space or the Start drawing button also starts the application.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| P / E | Pen / eraser |
| 1–6 | Select colour |
| R | Rainbow brush |
| + / - | Brush size |
| Z / Y | Undo / redo |
| M | Switch canvas mode |
| C | Clear confirmation |
| S | Export PNG |
| B / L | Save / load board |
| V / H | Camera preview / skeleton |
| G | Settings |
| T / Tab | Toggle sidebar |
| Q / Esc | Quit |

## Project structure

```text
main.py             Application interface and interaction
board.py            Drawing, history, export and persistence
gestures.py         Joint-angle classification and stability
tracking.py         Webcam and MediaPipe integration
test_aircanvas.py   Offline regression tests
requirements.txt    Python dependencies
```

## How it works

Webcam frames are processed locally using MediaPipe hand landmarks. Finger joint angles classify gestures, a stability filter reduces accidental changes, and OpenCV renders the drawing and interface. NumPy stores the drawing layer and history. Camera frames are not transmitted by the application.

PNG exports contain artwork only, not camera frames or interface elements. Existing ink retains its colour when changing modes. Save Board writes a reusable `output/board.npz`; saving again overwrites that file.

## Testing and limitations

```bash
python -m unittest -v
```

The repository includes 16 offline regression tests covering gesture classification, erasing, history, shapes, selection timing, welcome interaction and sidebar collapse. The v3.0 build reported all 16 passing. Actual webcam performance depends on lighting, hardware and camera configuration. Unusual window aspect ratios may stretch the displayed interface without changing exported artwork dimensions.

## Author

**Krishna Suresh Waghmare** · [GitHub](https://github.com/Kisna122) · [LinkedIn](https://www.linkedin.com/in/krishna-suresh-waghmare-a53202287/)

Built as a computer vision learning project, evolving from the original Handgature drawing board.
