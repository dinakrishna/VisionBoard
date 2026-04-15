"""
VisionBoard - Multi-Mode Webcam Detection App
=============================================
Press 1-6 to switch modes, Q to quit.
"""

import cv2
import mediapipe as mp
import numpy as np
import time

# ── MediaPipe solutions ──────────────────────────────────────────────────────
mp_hands    = mp.solutions.hands
mp_face     = mp.solutions.face_mesh
mp_pose     = mp.solutions.pose
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles

# ── Colours (BGR) ────────────────────────────────────────────────────────────
GREEN   = (0, 220, 80)
BLUE    = (220, 100, 20)
PURPLE  = (200, 60, 180)
AMBER   = (0, 165, 255)
CORAL   = (60, 80, 220)
TEAL    = (180, 200, 20)
WHITE   = (255, 255, 255)
BLACK   = (0, 0, 0)
GREY    = (120, 120, 120)

# ── Helpers ───────────────────────────────────────────────────────────────────
def label(frame, text, pos, color=WHITE, scale=0.65, thickness=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thickness + 2)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)

def box_label(frame, x1, y1, x2, y2, text, color):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.rectangle(frame, (x1, y1 - 22), (x1 + len(text) * 12, y1), color, -1)
    cv2.putText(frame, text, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLACK, 1)

def angle_between(a, b, c):
    """Angle at joint B given points A, B, C as (x,y) tuples."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))

def eye_aspect_ratio(landmarks, eye_ids, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_ids]
    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    hor = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (v1 + v2) / (2.0 * hor + 1e-6)

# Eye landmark IDs (MediaPipe FaceMesh)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS= [469, 470, 471, 472]

# ── Mode 1: Hand Detection ────────────────────────────────────────────────────
def mode_hands(frame, hands_model):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands_model.process(rgb)

    finger_tips = [4, 8, 12, 16, 20]
    finger_mcp  = [2, 6, 10, 14, 18]

    if result.multi_hand_landmarks:
        for idx, hand_lm in enumerate(result.multi_hand_landmarks):
            lm = hand_lm.landmark

            # Draw skeleton
            mp_drawing.draw_landmarks(
                frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=GREEN, thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=WHITE, thickness=1)
            )

            # Bounding box
            xs = [int(l.x * w) for l in lm]
            ys = [int(l.y * h) for l in lm]
            x1, y1, x2, y2 = min(xs)-10, min(ys)-10, max(xs)+10, max(ys)+10

            # Count raised fingers
            fingers_up = 0
            # Thumb (special: compare x)
            if lm[4].x < lm[3].x:
                fingers_up += 1
            for tip, mcp in zip(finger_tips[1:], finger_mcp[1:]):
                if lm[tip].y < lm[mcp].y:
                    fingers_up += 1

            # Gesture label
            gesture = "Unknown"
            if fingers_up == 0:
                gesture = "Fist"
            elif fingers_up == 1 and lm[8].y < lm[6].y:
                gesture = "Pointing"
            elif fingers_up == 2:
                gesture = "Peace"
            elif fingers_up == 5:
                gesture = "Open Hand"

            box_label(frame, x1, y1, x2, y2, f"Hand {idx+1}: {fingers_up} fingers  {gesture}", GREEN)

    label(frame, "Mode 1 - Hand Detection", (10, 30), GREEN)
    return frame

# ── Mode 2: Face Mesh ─────────────────────────────────────────────────────────
def mode_face(frame, face_model):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_model.process(rgb)

    if result.multi_face_landmarks:
        for face_lm in result.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                frame, face_lm,
                mp_face.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(color=BLUE, thickness=1)
            )
            lm = face_lm.landmark

            # Bounding box
            xs = [int(l.x * w) for l in lm]
            ys = [int(l.y * h) for l in lm]
            x1, y1, x2, y2 = min(xs)-10, min(ys)-10, max(xs)+10, max(ys)+10
            cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, 2)

            # Mouth open
            top_lip    = int(lm[13].y * h)
            bottom_lip = int(lm[14].y * h)
            mouth_open = (bottom_lip - top_lip) > 8

            # Head tilt (nose bridge)
            nose_top = lm[6]
            nose_bot = lm[4]
            dx = nose_bot.x - nose_top.x
            dy = nose_bot.y - nose_top.y
            tilt = np.degrees(np.arctan2(dx, dy))

            info = f"Mouth: {'Open' if mouth_open else 'Closed'}  Tilt: {tilt:.1f}deg"
            box_label(frame, x1, y1, x2, y2, info, BLUE)

    label(frame, "Mode 2 - Face Mesh", (10, 30), BLUE)
    return frame

# ── Mode 3: Eye Tracking ──────────────────────────────────────────────────────
def mode_eyes(frame, face_model, state):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_model.process(rgb)

    if "blinks" not in state:
        state["blinks"] = 0
        state["last_blink"] = time.time()
        state["eye_closed"] = False
        state["blink_times"] = []

    if result.multi_face_landmarks:
        for face_lm in result.multi_face_landmarks:
            lm = face_lm.landmark

            # EAR
            left_ear  = eye_aspect_ratio(lm, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
            avg_ear   = (left_ear + right_ear) / 2.0

            # Blink detection
            if avg_ear < 0.20:
                if not state["eye_closed"]:
                    state["eye_closed"] = True
                    state["blinks"] += 1
                    state["blink_times"].append(time.time())
            else:
                state["eye_closed"] = False

            # Blink rate (per minute, rolling 60s window)
            now = time.time()
            state["blink_times"] = [t for t in state["blink_times"] if now - t < 60]
            bpm = len(state["blink_times"])

            # Iris gaze direction
            try:
                iris_x = np.mean([lm[i].x for i in LEFT_IRIS])
                eye_left_x  = lm[LEFT_EYE[0]].x
                eye_right_x = lm[LEFT_EYE[3]].x
                ratio = (iris_x - eye_left_x) / (eye_right_x - eye_left_x + 1e-6)
                if ratio < 0.35:
                    gaze = "Looking Left"
                elif ratio > 0.65:
                    gaze = "Looking Right"
                else:
                    gaze = "Looking Center"
            except:
                gaze = "Unknown"

            # Draw iris circles
            for iris_ids in [LEFT_IRIS, RIGHT_IRIS]:
                pts = np.array([(int(lm[i].x * w), int(lm[i].y * h)) for i in iris_ids])
                cx, cy = pts.mean(axis=0).astype(int)
                cv2.circle(frame, (cx, cy), 8, PURPLE, 2)

            # Drowsy alert
            drowsy = bpm < 8 and len(state["blink_times"]) > 0
            status_color = CORAL if drowsy else PURPLE
            status = "DROWSY - WAKE UP!" if drowsy else gaze

            label(frame, f"EAR: {avg_ear:.2f}  Blinks/min: {bpm}  {status}", (10, 60), status_color)

    label(frame, "Mode 3 - Eye Tracking", (10, 30), PURPLE)
    return frame

# ── Mode 4: Pose / Body ───────────────────────────────────────────────────────
def mode_pose(frame, pose_model, state):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose_model.process(rgb)

    if "reps" not in state:
        state["reps"] = 0
        state["stage"] = None

    if result.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=AMBER, thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=WHITE, thickness=2)
        )
        lm = result.pose_landmarks.landmark

        def pt(idx): return (lm[idx].x * w, lm[idx].y * h)

        # Right arm curl angle
        r_shoulder = pt(mp_pose.PoseLandmark.RIGHT_SHOULDER)
        r_elbow    = pt(mp_pose.PoseLandmark.RIGHT_ELBOW)
        r_wrist    = pt(mp_pose.PoseLandmark.RIGHT_WRIST)
        arm_angle  = angle_between(r_shoulder, r_elbow, r_wrist)

        # Rep counter (bicep curl logic)
        if arm_angle > 155:
            state["stage"] = "down"
        if arm_angle < 40 and state["stage"] == "down":
            state["stage"] = "up"
            state["reps"] += 1

        # Shoulder alignment
        l_shoulder = pt(mp_pose.PoseLandmark.LEFT_SHOULDER)
        tilt_px    = abs(r_shoulder[1] - l_shoulder[1])
        posture    = "Good posture" if tilt_px < 20 else "Straighten shoulders"

        # Draw angle on elbow
        ex, ey = int(r_elbow[0]), int(r_elbow[1])
        label(frame, f"{arm_angle:.0f}deg", (ex - 30, ey - 10), AMBER, scale=0.55)

        # Info panel
        cv2.rectangle(frame, (0, h - 80), (260, h), BLACK, -1)
        label(frame, f"Reps: {state['reps']}  Stage: {state['stage'] or '-'}", (10, h - 50), AMBER)
        label(frame, posture, (10, h - 20), GREEN if "Good" in posture else CORAL, scale=0.55)

    label(frame, "Mode 4 - Pose & Rep Counter  (Press R to reset)", (10, 30), AMBER)
    return frame

# ── Mode 5: Emotion Detection ─────────────────────────────────────────────────
def mode_emotion(frame, face_model):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_model.process(rgb)

    if result.multi_face_landmarks:
        for face_lm in result.multi_face_landmarks:
            lm = face_lm.landmark

            # Smile: mouth corners vs lips centre
            left_corner   = lm[61]
            right_corner  = lm[291]
            upper_lip     = lm[13]
            corner_y_avg  = (left_corner.y + right_corner.y) / 2
            smile_score   = corner_y_avg - upper_lip.y

            # Eyebrow raise: brow vs eye
            l_brow = lm[105]
            l_eye  = lm[159]
            brow_raise = (l_eye.y - l_brow.y)

            # Classify
            if smile_score > 0.018:
                emotion, color = "Happy  :)", GREEN
            elif brow_raise > 0.055:
                emotion, color = "Surprised  :O", AMBER
            else:
                emotion, color = "Neutral  :|", GREY

            xs = [int(l.x * w) for l in lm]
            ys = [int(l.y * h) for l in lm]
            x1, y1, x2, y2 = min(xs)-12, min(ys)-12, max(xs)+12, max(ys)+12
            box_label(frame, x1, y1, x2, y2, emotion, color)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label(frame, "Mode 5 - Emotion Detection", (10, 30), CORAL)
    return frame

# ── Mode 6: All At Once ───────────────────────────────────────────────────────
def mode_all(frame, hands_model, face_model, pose_model):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    r_hands = hands_model.process(rgb)
    r_face  = face_model.process(rgb)
    r_pose  = pose_model.process(rgb)

    # Pose (amber)
    if r_pose.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, r_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=AMBER, thickness=2, circle_radius=3),
            mp_drawing.DrawingSpec(color=AMBER, thickness=1)
        )

    # Hands (green)
    if r_hands.multi_hand_landmarks:
        for hand_lm in r_hands.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=GREEN, thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=WHITE, thickness=1)
            )

    # Face (blue)
    if r_face.multi_face_landmarks:
        for face_lm in r_face.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                frame, face_lm, mp_face.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(color=BLUE, thickness=1)
            )
            # Iris (purple)
            for iris_ids in [LEFT_IRIS, RIGHT_IRIS]:
                pts = [(int(face_lm.landmark[i].x * w), int(face_lm.landmark[i].y * h)) for i in iris_ids]
                cx = int(np.mean([p[0] for p in pts]))
                cy = int(np.mean([p[1] for p in pts]))
                cv2.circle(frame, (cx, cy), 8, PURPLE, 2)

    # Legend
    cv2.rectangle(frame, (0, h - 100), (220, h), BLACK, -1)
    label(frame, "Pose",  (10, h - 75), AMBER,  scale=0.5)
    label(frame, "Hands", (10, h - 50), GREEN,  scale=0.5)
    label(frame, "Face",  (10, h - 25), BLUE,   scale=0.5)
    label(frame, "Iris",  (80, h - 75), PURPLE, scale=0.5)
    label(frame, "Mode 6 - All Detectors", (10, 30), WHITE)
    return frame

# ── Main Loop ─────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Make sure it is connected.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Init all models (refine_landmarks=True for iris)
    hands_model = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
    face_model  = mp_face.FaceMesh(refine_landmarks=True, min_detection_confidence=0.5)
    pose_model  = mp_pose.Pose(min_detection_confidence=0.5)

    mode          = 1
    mode_names    = {1: "Hand", 2: "Face Mesh", 3: "Eyes", 4: "Pose", 5: "Emotion", 6: "All"}
    eye_state     = {}
    pose_state    = {}
    fps_time      = time.time()
    fps           = 0

    print("\n  VisionBoard - Multi-Mode Detection")
    print("  ====================================")
    print("  1  Hand detection")
    print("  2  Face mesh")
    print("  3  Eye / iris tracking")
    print("  4  Pose & rep counter")
    print("  5  Emotion detection")
    print("  6  All at once")
    print("  R  Reset rep counter (mode 4)")
    print("  Q  Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # mirror

        # FPS
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / (now - fps_time + 1e-6))
        fps_time = now

        # Run selected mode
        if mode == 1:
            frame = mode_hands(frame, hands_model)
        elif mode == 2:
            frame = mode_face(frame, face_model)
        elif mode == 3:
            frame = mode_eyes(frame, face_model, eye_state)
        elif mode == 4:
            frame = mode_pose(frame, pose_model, pose_state)
        elif mode == 5:
            frame = mode_emotion(frame, face_model)
        elif mode == 6:
            frame = mode_all(frame, hands_model, face_model, pose_model)

        # HUD
        h = frame.shape[0]
        label(frame, f"FPS: {fps:.0f}", (frame.shape[1] - 90, 30), GREY, scale=0.55)
        label(frame, "1-6: mode  Q: quit", (10, h - 10), GREY, scale=0.45)

        cv2.imshow("VisionBoard", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6')]:
            mode = int(chr(key))
            eye_state  = {}    # reset stateful modes
            print(f"  Switched to mode {mode}: {mode_names[mode]}")
        elif key == ord('r') or key == ord('R'):
            pose_state = {}
            print("  Rep counter reset.")

    cap.release()
    cv2.destroyAllWindows()
    hands_model.close()
    face_model.close()
    pose_model.close()

if __name__ == "__main__":
    main()
