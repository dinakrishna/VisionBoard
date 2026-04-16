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

        # Arm curl angles (calculating both sides)
        r_shoulder = pt(mp_pose.PoseLandmark.RIGHT_SHOULDER)
        r_elbow    = pt(mp_pose.PoseLandmark.RIGHT_ELBOW)
        r_wrist    = pt(mp_pose.PoseLandmark.RIGHT_WRIST)
        r_angle    = angle_between(r_shoulder, r_elbow, r_wrist)

        l_shoulder = pt(mp_pose.PoseLandmark.LEFT_SHOULDER)
        l_elbow    = pt(mp_pose.PoseLandmark.LEFT_ELBOW)
        l_wrist    = pt(mp_pose.PoseLandmark.LEFT_WRIST)
        l_angle    = angle_between(l_shoulder, l_elbow, l_wrist)

        # Rep counter logic: triggers if either arm goes "down" then "up"
        if r_angle > 155 or l_angle > 155:
            state["stage"] = "down"
        if (r_angle < 40 or l_angle < 40) and state["stage"] == "down":
            state["stage"] = "up"
            state["reps"] += 1

        tilt_px    = abs(r_shoulder[1] - l_shoulder[1])
        posture    = "Good posture" if tilt_px < 20 else "Straighten shoulders"

        # Draw angles on both elbows for visual feedback
        rex, rey = int(r_elbow[0]), int(r_elbow[1])
        lex, ley = int(l_elbow[0]), int(l_elbow[1])
        label(frame, f"{r_angle:.0f}deg", (rex - 30, rey - 10), AMBER, scale=0.55)
        label(frame, f"{l_angle:.0f}deg", (lex - 30, ley - 10), AMBER, scale=0.55)

        # Info panel
        cv2.rectangle(frame, (0, h - 80), (260, h), BLACK, -1)
        label(frame, f"Reps: {state['reps']}  Stage: {state['stage'] or '-'}", (10, h - 50), AMBER)
        label(frame, posture, (10, h - 20), GREEN if "Good" in posture else CORAL, scale=0.55)

    label(frame, "Mode 4 - Pose & Rep Counter  (Press R to reset)", (10, 30), AMBER)
    return frame

# ── Mode 7: Workout Pro (Large Display) ──────────────────────────────────────
def mode_workout_pro(frame, pose_model, state):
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

        # Landmark Points
        r_hip      = pt(mp_pose.PoseLandmark.RIGHT_HIP)
        r_shoulder = pt(mp_pose.PoseLandmark.RIGHT_SHOULDER)
        r_elbow    = pt(mp_pose.PoseLandmark.RIGHT_ELBOW)
        r_wrist    = pt(mp_pose.PoseLandmark.RIGHT_WRIST)
        r_index    = pt(mp_pose.PoseLandmark.RIGHT_INDEX)
        
        l_hip      = pt(mp_pose.PoseLandmark.LEFT_HIP)
        l_shoulder = pt(mp_pose.PoseLandmark.LEFT_SHOULDER)
        l_elbow    = pt(mp_pose.PoseLandmark.LEFT_ELBOW)
        l_wrist    = pt(mp_pose.PoseLandmark.LEFT_WRIST)
        l_index    = pt(mp_pose.PoseLandmark.LEFT_INDEX)

        # Calculate Angles
        # Elbow Angles
        r_elbow_ang = angle_between(r_shoulder, r_elbow, r_wrist)
        l_elbow_ang = angle_between(l_shoulder, l_elbow, l_wrist)
        # Arm/Shoulder Angles
        r_arm_ang   = angle_between(r_hip, r_shoulder, r_elbow)
        l_arm_ang   = angle_between(l_hip, l_shoulder, l_elbow)
        # Wrist Angles
        r_wrist_ang = angle_between(r_elbow, r_wrist, r_index)
        l_wrist_ang = angle_between(l_elbow, l_wrist, l_index)

        # Rep counter logic
        if r_elbow_ang > 155 or l_elbow_ang > 155:
            state["stage"] = "DOWN"
        if (r_elbow_ang < 40 or l_elbow_ang < 40) and state["stage"] == "DOWN":
            state["stage"] = "UP"
            state["reps"] += 1

        # Draw angles on joints (Original small style)
        label(frame, f"{r_elbow_ang:.0f}", (int(r_elbow[0]), int(r_elbow[1])), WHITE, scale=0.5)
        label(frame, f"{l_elbow_ang:.0f}", (int(l_elbow[0]), int(l_elbow[1])), WHITE, scale=0.5)
        label(frame, f"{r_arm_ang:.0f}", (int(r_shoulder[0]), int(r_shoulder[1])), AMBER, scale=0.5)
        label(frame, f"{l_arm_ang:.0f}", (int(l_shoulder[0]), int(l_shoulder[1])), AMBER, scale=0.5)
        label(frame, f"{r_wrist_ang:.0f}", (int(r_wrist[0]), int(r_wrist[1])), PURPLE, scale=0.5)
        label(frame, f"{l_wrist_ang:.0f}", (int(l_wrist[0]), int(l_wrist[1])), PURPLE, scale=0.5)

        # ── LARGE RIGHT-SIDE HUD ──
        panel_w = 280
        cv2.rectangle(frame, (w - panel_w, 0), (w, h), BLACK, -1)
        cv2.line(frame, (w - panel_w, 0), (w - panel_w, h), GREY, 2)

        # Big Rep Counter
        label(frame, "REPS", (w - panel_w + 15, 60), GREY, scale=1.0, thickness=2)
        label(frame, str(state['reps']), (w - panel_w + 15, 150), GREEN, scale=4.0, thickness=8)
        
        # Stage
        label(frame, f"STAGE: {state['stage'] or '-'}", (w - panel_w + 15, 210), AMBER, scale=1.2, thickness=3)

        # Big Angle Readouts (Swapped l/r variables to match physical sides in mirrored view)
        label(frame, "ARM L/R:", (w - panel_w + 15, 290), WHITE, scale=0.8, thickness=2)
        ang_str = f"{r_arm_ang:>3.0f} | {l_arm_ang:<3.0f}"
        label(frame, ang_str, (w - panel_w + 15, 350), AMBER, scale=1.4, thickness=4)

        label(frame, "ELBOW L/R:", (w - panel_w + 15, 430), WHITE, scale=0.8, thickness=2)
        elb_str = f"{r_elbow_ang:>3.0f} | {l_elbow_ang:<3.0f}"
        label(frame, elb_str, (w - panel_w + 15, 490), GREEN, scale=1.4, thickness=4)

        label(frame, "WRIST L/R:", (w - panel_w + 15, 570), WHITE, scale=0.8, thickness=2)
        wri_str = f"{r_wrist_ang:>3.0f} | {l_wrist_ang:<3.0f}"
        label(frame, wri_str, (w - panel_w + 15, 630), PURPLE, scale=1.4, thickness=4)

    label(frame, "Mode 7 - Workout Pro", (10, 30), AMBER)
    return frame

# ── Mode 8: Neck Rehab ───────────────────────────────────────────────────────
def mode_neck_rehab(frame, pose_model, state):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose_model.process(rgb)

    if "h_reps" not in state:
        state.update({"h_reps": 0, "v_reps": 0, "h_visited": set(), "v_stage": None})

    if result.pose_landmarks:
        lm = result.pose_landmarks.landmark
        def pt(idx): return (lm[idx].x * w, lm[idx].y * h)

        nose = pt(mp_pose.PoseLandmark.NOSE)
        l_sh = pt(mp_pose.PoseLandmark.LEFT_SHOULDER)
        r_sh = pt(mp_pose.PoseLandmark.RIGHT_SHOULDER)

        # Calculate Neck Reference Points
        sh_mid = ((l_sh[0] + r_sh[0]) / 2, (l_sh[1] + r_sh[1]) / 2)
        sh_width = abs(l_sh[0] - r_sh[0])

        # 1. Lateral Angle (Side tilt)
        # Angle between vertical line and head vector
        head_vec = (nose[0] - sh_mid[0], nose[1] - sh_mid[1])
        lat_angle = np.degrees(np.arctan2(head_vec[0], -head_vec[1]))

        # 2. Vertical Displacement (Pitch)
        # Normalized distance of nose from shoulder line
        vert_diff = (sh_mid[1] - nose[1]) / (sh_width + 1e-6)
        vert_angle = vert_diff * 100 # Relative scale

        # --- Rep Logic ---
        # Horizontal: 1 Left + 1 Right = 1 Rep
        if lat_angle > 15: state["h_visited"].add("LEFT")
        if lat_angle < -15: state["h_visited"].add("RIGHT")
        if len(state["h_visited"]) == 2:
            state["h_reps"] += 1
            state["h_visited"] = set()

        # Vertical: Up/Down
        if vert_angle > 45: state["v_stage"] = "UP"
        if vert_angle < 15 and state["v_stage"] == "UP":
            state["v_reps"] += 1
            state["v_stage"] = "DOWN"

        # Visuals
        cv2.line(frame, (int(sh_mid[0]), int(sh_mid[1])), (int(nose[0]), int(nose[1])), GREEN, 3)
        cv2.circle(frame, (int(sh_mid[0]), int(sh_mid[1])), 5, WHITE, -1)
        
        # Labels on joints
        label(frame, f"Neck: {abs(lat_angle):.0f}", (int(nose[0]), int(nose[1]-20)), AMBER, scale=0.6)

        # ── LARGE RIGHT-SIDE HUD ──
        panel_w = 280
        cv2.rectangle(frame, (w - panel_w, 0), (w, h), BLACK, -1)
        cv2.line(frame, (w - panel_w, 0), (w - panel_w, h), GREY, 2)

        # Horizontal Reps (The 1 Left + 1 Right logic)
        label(frame, "HORIZONTAL (L+R)", (w - panel_w + 15, 60), GREY, scale=0.7)
        label(frame, str(state['h_reps']), (w - panel_w + 15, 150), GREEN, scale=4.0, thickness=8)
        
        # Progress indicators for sides
        l_col = GREEN if "LEFT" in state["h_visited"] else GREY
        r_col = GREEN if "RIGHT" in state["h_visited"] else GREY
        label(frame, "L", (w - 85, 100), l_col, scale=1.5, thickness=4)
        label(frame, "R", (w - 45, 100), r_col, scale=1.5, thickness=4)

        # Vertical Reps
        label(frame, "VERTICAL (UP/DN)", (w - panel_w + 15, 230), GREY, scale=0.7)
        label(frame, str(state['v_reps']), (w - panel_w + 15, 320), AMBER, scale=3.0, thickness=6)

        # Live Angles
        label(frame, "NECK ANGLES", (w - panel_w + 15, 420), WHITE, scale=0.8, thickness=2)
        
        # Lateral
        lat_str = "LEFT" if lat_angle > 5 else "RIGHT" if lat_angle < -5 else "CENTER"
        label(frame, f"SIDE: {abs(lat_angle):.0f} {lat_str}", (w - panel_w + 15, 480), GREEN, scale=1.0, thickness=2)
        
        # Vertical
        v_status = "UP" if vert_angle > 35 else "DOWN" if vert_angle < 15 else "MID"
        label(frame, f"PITCH: {v_status}", (w - panel_w + 15, 540), AMBER, scale=1.0, thickness=2)

        # Safety Warning
        if abs(lat_angle) > 40:
            label(frame, "MAX RANGE REACHED", (w - panel_w + 15, 650), CORAL, scale=0.8, thickness=2)

    label(frame, "Mode 8 - Neck Rehab", (10, 30), GREEN)
    return frame

# ── Mode 9: ArmGame (Target Matching) ────────────────────────────────────────
def mode_arm_game(frame, pose_model, hands_model, state):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res_pose = pose_model.process(rgb)
    res_hands = hands_model.process(rgb)

    if "targets" not in state:
        state.update({
            "targets": None, "success_count": 0, "is_matching": False,
            "active_side": "RIGHT", "gesture_time": 0, "detected_hand": ""
        })

    # --- Gesture Detection for Auto-Set ---
    hand_open = False
    detected_side = ""
    if res_hands.multi_hand_landmarks and res_hands.multi_handedness:
        for hand_lm, handedness in zip(res_hands.multi_hand_landmarks, res_hands.multi_handedness):
            # Mirrored handedness: MP "Left" is Physical Right
            mp_label = handedness.classification[0].label
            phys_side = "RIGHT" if mp_label == "Left" else "LEFT"
            
            lm = hand_lm.landmark
            # Robust open palm check: all tips extended further from wrist than MCPs
            wrist = np.array([lm[0].x, lm[0].y])
            is_open = True
            for tip, mcp in [(4,2), (8,6), (12,10), (16,14), (20,18)]:
                if np.linalg.norm(np.array([lm[tip].x, lm[tip].y]) - wrist) < \
                   np.linalg.norm(np.array([lm[mcp].x, lm[mcp].y]) - wrist):
                    is_open = False
                    break
            if is_open:
                hand_open = True
                detected_side = phys_side
                break

    if hand_open:
        state["gesture_time"] += 1/15 # Approx increment based on FPS
        if state["gesture_time"] >= 2.0: # 2 second hold
            state["trigger_set"] = True
            state["gesture_time"] = 0
    else:
        state["gesture_time"] = 0
    state["detected_hand"] = detected_side if hand_open else ""

    if res_pose.pose_landmarks:
        # Draw full pose landmarks, similar to Mode 7
        mp_drawing.draw_landmarks(
            frame, res_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=AMBER, thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=WHITE, thickness=2)
        )

        lm = res_pose.pose_landmarks.landmark
        def pt(idx): return (lm[idx].x * w, lm[idx].y * h)

        # Select side landmarks (considering mirror: Physical Right is MediaPipe Left)
        if state["active_side"] == "RIGHT":
            hip, sh, elb, wri, idx = pt(23), pt(11), pt(13), pt(15), pt(19)
            o_hip, o_sh, o_elb, o_wri, o_idx = pt(24), pt(12), pt(14), pt(16), pt(20)
        else:
            hip, sh, elb, wri, idx = pt(24), pt(12), pt(14), pt(16), pt(20)
            o_hip, o_sh, o_elb, o_wri, o_idx = pt(23), pt(11), pt(13), pt(15), pt(19)

        # Current Angles
        cur_arm   = angle_between(hip, sh, elb)
        cur_elbow = angle_between(sh, elb, wri)
        cur_wrist = angle_between(elb, wri, idx)

        # Logic for "Set" via gesture or key
        if state.get("trigger_set"):
            state["targets"] = (cur_arm, cur_elbow, cur_wrist)
            state["trigger_set"] = False
            # Visual flash
            cv2.rectangle(frame, (0,0), (w,h), GREEN, 20)
        
        # Calculate other side for visual feedback labels
        o_cur_arm   = angle_between(o_hip, o_sh, o_elb)
        o_cur_elbow = angle_between(o_sh, o_elb, o_wri)
        o_cur_wrist = angle_between(o_elb, o_wri, o_idx)

        # Match Logic
        matched = False
        if state["targets"]:
            t_arm, t_elb, t_wri = state["targets"]
            # 8-degree tolerance for success
            tol = 8
            arm_ok = abs(cur_arm - t_arm) < tol
            elb_ok = abs(cur_elbow - t_elb) < tol
            wri_ok = abs(cur_wrist - t_wri) < tol
            
            if arm_ok and elb_ok and wri_ok:
                matched = True
                if not state["is_matching"]:
                    state["success_count"] += 1
                    state["is_matching"] = True
            else:
                state["is_matching"] = False

        # Visuals on joints
        for p, ang, col in [
            (sh, cur_arm, AMBER), (elb, cur_elbow, GREEN), (wri, cur_wrist, PURPLE),
            (o_sh, o_cur_arm, AMBER), (o_elb, o_cur_elbow, GREEN), (o_wri, o_cur_wrist, PURPLE)
        ]:
            label(frame, f"{ang:.0f}", (int(p[0]), int(p[1])), col, scale=0.5)

        # ── LARGE RIGHT-SIDE HUD ──
        panel_w = 280 # Adjusted width
        cv2.rectangle(frame, (w - panel_w, 0), (w, h), BLACK, -1)
        cv2.line(frame, (w - panel_w, 0), (w - panel_w, h), GREY, 2)

        # Success Counter
        label(frame, f"ARM: {state['active_side']}", (w - panel_w + 15, 40), AMBER, scale=0.7)
        label(frame, "SUCCESSES", (w - panel_w + 15, 80), GREY, scale=0.6)
        label(frame, str(state['success_count']), (w - panel_w + 15, 160), GREEN if matched else WHITE, scale=3.5, thickness=7)
        
        if matched:
            cv2.rectangle(frame, (w - panel_w + 10, 10), (w - 10, h - 10), GREEN, 3)
            label(frame, "GOAL REACHED!", (w - panel_w + 15, 210), GREEN, scale=0.9, thickness=2)

        # Calibration Progress Bar
        if state["gesture_time"] > 0:
            prog_w = int((state["gesture_time"] / 2.0) * (panel_w - 40))
            cv2.rectangle(frame, (w - panel_w + 20, 230), (w - 20, 245), GREY, 1)
            cv2.rectangle(frame, (w - panel_w + 20, 230), (w - panel_w + 20 + prog_w, 245), GREEN, -1)
            label(frame, f"SETTING ({state['detected_hand']})...", (w - panel_w + 20, 225), GREEN, scale=0.4)

        # Instructions
        if not state["targets"]:
            label(frame, "HOLD OPEN PALM", (w - panel_w + 15, 210), AMBER, scale=0.7, thickness=2)
            label(frame, "TO SET TARGETS", (w - panel_w + 15, 240), AMBER, scale=0.7, thickness=2)
        
        # Angle Comparison Readouts
        y_off = 310
        for name, cur, target, col in [
            ("ARM", cur_arm, state["targets"][0] if state["targets"] else 0, AMBER),
            ("ELBOW", cur_elbow, state["targets"][1] if state["targets"] else 0, GREEN),
            ("WRIST", cur_wrist, state["targets"][2] if state["targets"] else 0, PURPLE),
        ]:
            label(frame, f"{name}:", (w - panel_w + 15, y_off), WHITE, scale=0.7) # Adjusted offset
            diff = abs(cur - target) if state["targets"] else 0
            status_col = col if diff < 8 else GREY
            
            # Show Current | Target
            t_str = f"{target:.0f}" if state["targets"] else "--"
            val_str = f"{cur:>3.0f} / {t_str}"
            label(frame, val_str, (w - panel_w + 15, y_off + 50), status_col, scale=1.2, thickness=3) # Adjusted offset
            y_off += 110

        label(frame, "A: Swap Arm  R: Reset", (w - panel_w + 15, h - 25), GREY, scale=0.5)

    label(frame, "Mode 9 - ArmGame (Rehab)", (10, 30), AMBER)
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
    mode_names    = {1: "Hand", 2: "Face Mesh", 3: "Eyes", 4: "Pose", 5: "Emotion", 6: "All", 7: "Workout Pro", 8: "Neck Rehab", 9: "ArmGame"}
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
    print("  7  Workout Pro (Big display)")
    print("  8  Neck Rehab (Surgery Recovery)")
    print("  9  ArmGame (Target Matching)")
    print("  A  Toggle Active Arm (Mode 9)")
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
        elif mode == 7:
            frame = mode_workout_pro(frame, pose_model, pose_state)
        elif mode == 8:
            frame = mode_neck_rehab(frame, pose_model, pose_state)
        elif mode == 9:
            frame = mode_arm_game(frame, pose_model, hands_model, pose_state)

        # HUD
        h = frame.shape[0]
        label(frame, f"FPS: {fps:.0f}", (frame.shape[1] - 90, 30), GREY, scale=0.55)
        label(frame, "1-9: mode  Q: quit", (10, h - 10), GREY, scale=0.45)

        cv2.imshow("VisionBoard", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6'), ord('7'), ord('8'), ord('9')]:
            mode = int(chr(key))
            eye_state  = {}    # reset stateful modes
            print(f"  Switched to mode {mode}: {mode_names[mode]}")
        elif key == ord('r') or key == ord('R'):
            pose_state = {}
            print("  Rep counter reset.")
        elif key == ord('s') or key == ord('S'):
            if mode == 9:
                pose_state["trigger_set"] = True
                print("  ArmGame: Targets captured!")
        elif key == ord('a') or key == ord('A'):
            if mode == 9:
                current = pose_state.get("active_side", "RIGHT")
                pose_state["active_side"] = "LEFT" if current == "RIGHT" else "RIGHT"
                pose_state["targets"] = None # Clear targets when switching arms
                print(f"  ArmGame: Active arm set to {pose_state['active_side']}")

    cap.release()
    cv2.destroyAllWindows()
    hands_model.close()
    face_model.close()
    pose_model.close()

if __name__ == "__main__":
    main()
