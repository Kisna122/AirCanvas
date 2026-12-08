<h1 align="center">AirCanvas</h1>
<p align="center"><strong>Draw in the air. Create on the canvas.</strong></p>
<p align="center">A gesture-controlled digital whiteboard built with Python and computer vision.</p>

![Version](https://img.shields.io/badge/version-3.0-blue)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand_Tracking-0097A7)

## Overview

AirCanvas turns a webcam into a touchless drawing interface. Draw, erase, select tools and switch canvas modes using hand gestures. Designed for sketches, educational diagrams and interactive presentations, it also supports mouse and keyboard input.

## Screenshots & demo

*Screenshots and a recorded demonstration will be added after capture. The gallery slots below are reserved for real application screenshots.*

| Welcome screen | Camera mode |
| :---: | :---: |
| Screenshot coming soon | Screenshot coming soon |
| **Whiteboard mode** | **Blackboard mode** |
| Screenshot coming soon | Screenshot coming soon |
| **Collapsed sidebar** | **Completed drawing** |
| Screenshot coming soon | Screenshot coming soon |

<!-- Replace the corresponding placeholders with:
![Welcome screen](screenshots/welcome.png)
![Camera mode](screenshots/camera-mode.png)
![Whiteboard](screenshots/whiteboard.png)
![Blackboard](screenshots/blackboard.png)
![Collapsed sidebar](screenshots/sidebar-closed.png)
![Completed drawing](screenshots/drawing-demo.png)
-->

**Demo video:** Coming soon.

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

### Requirements

- Python with a compatible MediaPipe build
- Webcam (optional for mouse-only mode)
- Internet connection for dependency installation and the initial model download

### 1. Download the source

Clone the repository (or download ZIP from the green **Code** button and extract it):

```bash
git clone https://github.com/Kisna122/hand-gesture-control.git
cd hand-gesture-control
```

### 2. Create an environment and install dependencies

Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Linux/macOS (where compatible MediaPipe and OpenCV GUI builds are available):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

### 3. Launch and start drawing

On first camera-enabled launch, the official hand-landmark model is downloaded and cached locally. Allow webcam access, then hold an open palm on the welcome screen.

The commands below assume your virtual environment is active. On Windows you can instead replace `python` with `.\.venv\Scripts\python.exe`.

### Alternate camera and mouse-only mode

To select an alternate webcam (including a phone configured as a webcam):

```bash
python main.py --camera 1
```

For mouse-only operation:

```bash
python main.py --no-camera
```

Enter, Space or the Start drawing button also starts the application.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| Camera unavailable | Allow camera access, close other camera apps, or try `--camera 1` / `--camera 2`. |
| Phone camera not detected | First connect it through a webcam application or OS webcam feature, then select its camera index. |
| Model download fails | Check your internet connection and relaunch. |
| MediaPipe installation fails | Check that your Python version, OS and architecture have a compatible package build. |
| Hand detection is inconsistent | Improve front lighting, keep the hand in view and adjust gesture settings. |
| Black ink disappears on blackboard | Switch to whiteboard or choose a contrasting colour for new strokes. |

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

## License

No open-source license has been selected yet. Public visibility does not itself grant permission to reuse or redistribute the source. Third-party dependencies and the downloaded hand-landmark model remain subject to their respective terms.

## Author

**Krishna Suresh Waghmare** · [GitHub](https://github.com/Kisna122) · [LinkedIn](https://www.linkedin.com/in/krishna-suresh-waghmare-a53202287/)

Built as a computer vision learning project, evolving from the original Handgature drawing board.
