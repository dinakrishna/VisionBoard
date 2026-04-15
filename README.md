====================================================
VisionBoard
Multi-Mode Webcam Detection App
Hands | Face | Eyes | Pose | Emotion
====================================================

WHAT IS VISIONBOARD?

VisionBoard is a real-time computer vision app that runs on your laptop using a webcam.

It uses MediaPipe + OpenCV to detect:
- Hands
- Face mesh
- Eye tracking
- Body pose
- Basic emotions

Everything runs OFFLINE (no internet required).


----------------------------------------------------
DETECTION MODES
----------------------------------------------------

1 - Hand Detection
    21 landmarks, finger count, gesture detection

2 - Face Mesh
    468 landmarks, mouth open/close, head tilt

3 - Eye Tracking
    Iris tracking, gaze direction, blink detection

4 - Pose & Rep Counter
    Body tracking, elbow angle, rep counting

5 - Emotion Detection
    Happy / Surprised / Neutral

6 - All Modes
    Runs all models together (CPU heavy)


----------------------------------------------------
CONTROLS
----------------------------------------------------

Press keys INSIDE THE CAMERA WINDOW:

1 → Hand mode
2 → Face mesh
3 → Eye tracking
4 → Pose
5 → Emotion
6 → All modes
R → Reset reps
Q → Quit

NOTE:
Keyboard works ONLY when camera window is active.


----------------------------------------------------
REQUIREMENTS
----------------------------------------------------

- Windows 10/11 (64-bit)
- Webcam
- Python 3.10 or 3.11 (IMPORTANT)

NOTE:
Python 3.13 is NOT supported by MediaPipe.


----------------------------------------------------
SETUP (RECOMMENDED METHOD)
----------------------------------------------------

We use a virtual environment to avoid conflicts.

STEP 1 - Create environment

    py -3.11 -m venv venv_mp

STEP 2 - Activate

    venv_mp\Scripts\activate

STEP 3 - Install libraries

    pip install mediapipe==0.10.9 opencv-python numpy
    pip install protobuf==3.20.3

STEP 4 - Run

    python detector.py


----------------------------------------------------
IMPORTANT NOTE ABOUT ENVIRONMENT
----------------------------------------------------

DO NOT upload the venv_mp folder to GitHub.

Reason:
- It is very large
- It is system-specific
- Not portable

Instead, include a requirements file.


----------------------------------------------------
CREATE requirements.txt
----------------------------------------------------

Run this:

    pip freeze > requirements.txt

This file allows others to install dependencies easily.


----------------------------------------------------
HOW OTHERS CAN RUN THIS PROJECT
----------------------------------------------------

STEP 1 - Clone repo

STEP 2 - Create environment

    py -3.11 -m venv venv_mp

STEP 3 - Activate

    venv_mp\Scripts\activate

STEP 4 - Install dependencies

    pip install -r requirements.txt

STEP 5 - Run

    python detector.py


----------------------------------------------------
TROUBLESHOOTING
----------------------------------------------------

1. Webcam not opening
   - Close Zoom / Teams
   - Change camera index:
     cap = cv2.VideoCapture(1)

2. Keys not working
   - Click on camera window

3. MediaPipe error
   - Use Python 3.11
   - Reinstall mediapipe:
     pip uninstall mediapipe -y
     pip install mediapipe==0.10.9

4. Low FPS
   - Avoid Mode 6 on slow systems


----------------------------------------------------
HOW IT WORKS
----------------------------------------------------

Uses 3 MediaPipe models:

- Hands (21 landmarks)
- FaceMesh (468 landmarks + iris)
- Pose (33 landmarks)

Each frame:
- Capture webcam
- Process with model
- Draw overlays
- Display output

Runs fully offline.


----------------------------------------------------
BUILT WITH
----------------------------------------------------

Python + OpenCV + MediaPipe