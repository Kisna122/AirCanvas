# Hand Gesture Drawing Board

A Python desktop application that uses a webcam, OpenCV and MediaPipe hand landmarks to draw in the air and interact with a digital drawing board.


## Visual demonstration

Recommended captures: air drawing in progress and the gesture-controlled tool dock. Use a neutral background and avoid publishing identifiable people or private information. Actual webcam captures are not yet included.

## Features

- Real-time single-hand landmark tracking and mirrored camera view.
- Index-finger air drawing with a separate drawing layer.
- Gesture-controlled tool dock with dwell selection.
- Five ink colors, rainbow ink, eraser and adjustable brush size.
- Undo, clear confirmation and PNG snapshot saving.
- Keyboard controls as a fallback.

## Technologies

Python, OpenCV, MediaPipe Tasks, NumPy.

## Getting started (Windows)

A webcam and internet access on the first run are required.

```powershell
git clone https://github.com/Kisna122/hand-gesture-control.git
cd hand-gesture-control
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

If PowerShell blocks activation, run `.\.venv\Scripts\python.exe main.py` after installing the dependencies using that interpreter. The first launch downloads the official MediaPipe hand landmark model to your local user cache. Try `python main.py --camera 1` if the default camera does not open.

## Controls

| Action | Gesture or key |
| --- | --- |
| Draw | Point with one index finger and move |
| Open or close tool dock | Hold an open palm briefly |
| Choose tool | Hold two fingers over a tile for about half a second |
| Increase brush size | Make a fist, then relax to repeat |
| Clear | Select Clear and then Confirm |
| Colors | 1–5 |
| Eraser / Rainbow | E / R |
| Brush size | + / - |
| Clear / Undo / Save | C / Z / S |
| Quit | Q or Esc |

## How it works

The webcam frames are processed by MediaPipe's hand landmark detector. Finger configurations determine drawing and tool-selection actions. OpenCV renders the interface and composites a transparent drawing layer over the camera feed. NumPy stores the image layers and stroke history.

## Project structure

```text
hand-gesture-control/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Privacy and limitations

The camera feed is processed locally. Saved snapshots can contain the camera image and personal information; generated snapshots are ignored by Git. No webcam screenshots are included in this repository. Python syntax has been checked, but live webcam functionality has not been independently tested in this environment.

Project screenshots and a demo will be added separately.
