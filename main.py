import sys
import time
import math
import cv2
import mediapipe as mp
import mediapipe.solutions.hands as mp_hands
import mediapipe.solutions.face_detection as mp_face
import mediapipe.solutions.drawing_utils as mp_draw
import mediapipe.solutions.drawing_styles as mp_styles

VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else "cat-dance.mp4"
THRESHOLD = 0.18

DISPLAY_SCALE = 1 / 2.5
cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1080)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1920)
cam.set(cv2.CAP_PROP_FPS, 30)
video = cv2.VideoCapture(VIDEO_PATH)

fps = video.get(cv2.CAP_PROP_FPS) or 30
frame_interval = 1.0 / fps

hands = mp_hands.Hands.Hands(
    max_num_hands = 2,
    min_detection_confidence = 0.6,
    min_tracking_confidence = 0.5
)
face = mp_face.FaceDetection(min_detection_confidence = 0.6)

mp_draw = mp.solutions.drawing_utils 
mp_styles = mp.solutions.drawing_styles
HAND_CONNECTIONS = mp_hands.HAND_CONNECTIONS

current_frame = None
last_advance = 0.0
window_name = "video"
window_open = False

while True:
    ok, frame = cam.read()
    if not ok:
        break
    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    f_res = face.process(rgb)
    h_res = hands.process(rgb)

    nose = None
    if f_res.detections:
        kp = f_res.detections[0].location_data.relative_keypoints[2]
        nose = (kp.x, kp.y)
    
    near = False
    if h_res.multi_hand_landmarks:
        for hand_lm in h_res.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_lm,
                HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style()
            )
            if nose:
                xs = {lm.x for lm in hand_lm.landmark}
                ys = {lm.y for lm in hand_lm.landmark}
                cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
                if math.hypot(cx - nose[0], cy - nose[1]) < THRESHOLD:
                    near = True
    
    if near:
        now = time.time()
        if now - last_advance >= frame_interval:
            ok_v, vframe = video.read()
            if not ok_v:
                video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok_v, vframe = video.read()
            if ok_v:
                current_frame = vframe
            last_advance = now
        if current_frame is not None:
            cv2.imshow(window_name, current_frame)
            window_open = True
    else:
        if window_open:
            cv2.destroyWindow(window_name)
            window_open = False
    
    display = cv2.resize(frame, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE, interpolation=cv2.INTER_AREA)
    cv2.imshow("cam", display)
    if cv2.waitKey(1) & 0xFF ==27:
        break


cam.release()
video.release()
cv2.destroyAllWindows()