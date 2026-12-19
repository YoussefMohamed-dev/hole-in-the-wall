import cv2
import mediapipe as mp
import numpy as np
import time
import math

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =====================================================
# 1. SETTINGS
# =====================================================

GAME_NAME = "HOLE IN THE WALL"
MODEL_PATH = "models/pose_landmarker.task"

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

GAME_TIME = 30
WIN_SCORE = 80
SUCCESS_HOLD_TIME = 1.5

WHITE = (255, 255, 255)
BLACK = (15, 15, 15)
GREEN = (0, 230, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)

# =====================================================
# 2. BODY CONNECTIONS AND POINTS
# =====================================================

CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]

# Include the nose/head point as well as shoulders, arms, hips and legs.
IMPORTANT_POINTS = [
    0, 11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28
]

# =====================================================
# 3. LEVELS
# =====================================================

LEVELS = [
    {
        "name": "LEVEL 1 - EASY",
        "description": "OPEN YOUR ARMS",
        "pose": {
            0: (0.50, 0.08),
            11: (0.35, 0.23),
            12: (0.65, 0.23),
            13: (0.18, 0.23),
            14: (0.82, 0.23),
            15: (0.05, 0.23),
            16: (0.95, 0.23),
            23: (0.40, 0.52),
            24: (0.60, 0.52),
            25: (0.35, 0.75),
            26: (0.65, 0.75),
            27: (0.30, 0.98),
            28: (0.70, 0.98)
        }
    },
    {
        "name": "LEVEL 2 - MEDIUM",
        "description": "RAISE ONE ARM",
        "pose": {
            0: (0.50, 0.08),
            11: (0.35, 0.23),
            12: (0.65, 0.23),
            13: (0.30, 0.12),
            14: (0.82, 0.23),
            15: (0.25, 0.02),
            16: (0.95, 0.23),
            23: (0.40, 0.52),
            24: (0.60, 0.52),
            25: (0.35, 0.75),
            26: (0.65, 0.75),
            27: (0.30, 0.98),
            28: (0.70, 0.98)
        }
    },
    {
        "name": "LEVEL 3 - HARD",
        "description": "RAISE BOTH ARMS",
        "pose": {
            0: (0.50, 0.08),
            11: (0.35, 0.23),
            12: (0.65, 0.23),
            13: (0.30, 0.12),
            14: (0.70, 0.12),
            15: (0.25, 0.02),
            16: (0.75, 0.02),
            23: (0.40, 0.52),
            24: (0.60, 0.52),
            25: (0.25, 0.75),
            26: (0.75, 0.75),
            27: (0.12, 0.98),
            28: (0.88, 0.98)
        }
    }
]

# =====================================================
# 4. TEXT FUNCTION
# =====================================================

def put_text(image, message, position, size=0.7,
             color=WHITE, thickness=2):
    cv2.putText(
        image, message, position,
        cv2.FONT_HERSHEY_SIMPLEX,
        size, color, thickness, cv2.LINE_AA
    )

# =====================================================
# 5. START SCREEN
# =====================================================

start_requested = False


def mouse_callback(event, x, y, flags, param):
    global start_requested
    if event == cv2.EVENT_LBUTTONDOWN:
        start_requested = True


def create_start_screen():
    screen = np.zeros((480, 960, 3), dtype=np.uint8)
    screen[:] = (45, 35, 25)

    put_text(screen, "HOLE IN THE WALL", (190, 145), 1.6, YELLOW, 4)
    put_text(
        screen,
        "MATCH YOUR BODY WITH THE WALL OPENING",
        (175, 220), 0.65
    )

    cv2.rectangle(screen, (330, 275), (630, 350), GREEN, 3)
    put_text(screen, "START GAME", (385, 322), 0.9, WHITE, 2)
    put_text(
        screen, "PRESS SPACE OR CLICK START",
        (270, 400), 0.65, YELLOW
    )
    put_text(screen, "PRESS Q TO QUIT", (390, 450), 0.5)
    return screen

# =====================================================
# 6. WALL
# =====================================================

def draw_wall(width, height):
    wall = np.zeros((height, width, 3), dtype=np.uint8)
    wall[:] = (65, 65, 115)

    for y in range(0, height, 40):
        offset = 0 if (y // 40) % 2 == 0 else 40
        for x in range(-80, width, 80):
            x1 = x + offset
            cv2.rectangle(
                wall, (x1, y), (x1 + 80, y + 40),
                (115, 115, 160), 2
            )
    return wall

# =====================================================
# 7. DRAW TARGET HOLE
# =====================================================

def draw_hole(panel, target):
    height, width = panel.shape[:2]

    def get_point(index):
        x, y = target[index]
        return (
            int(width * (0.12 + x * 0.76)),
            int(height * (0.15 + y * 0.78))
        )

    for a, b in CONNECTIONS:
        cv2.line(panel, get_point(a), get_point(b),
                 BLACK, 38, cv2.LINE_AA)

    cv2.circle(panel, get_point(0), 30, BLACK, -1, cv2.LINE_AA)

    for a, b in CONNECTIONS:
        cv2.line(panel, get_point(a), get_point(b),
                 YELLOW, 3, cv2.LINE_AA)

    for index in target:
        cv2.circle(panel, get_point(index), 5, WHITE, -1)

# =====================================================
# 8. CALCULATE MATCH SCORE - FIXED
# =====================================================

def calculate_score(landmarks, target):
    """
    Compare the player's pose with the target pose.
    Both sets of coordinates are normalized in the same way.
    The mirrored comparison is also tested because webcam
    preview is flipped horizontally.
    """

    visible = []

    for index in IMPORTANT_POINTS:
        if index not in target:
            continue

        point = landmarks[index]
        visibility = getattr(point, "visibility", 1.0)

        if visibility > 0.50:
            visible.append(index)

    if len(visible) < 9:
        return 0

    player_x = np.array([landmarks[i].x for i in visible], dtype=np.float32)
    player_y = np.array([landmarks[i].y for i in visible], dtype=np.float32)

    target_x = np.array([target[i][0] for i in visible], dtype=np.float32)
    target_y = np.array([target[i][1] for i in visible], dtype=np.float32)

    p_width = float(np.max(player_x) - np.min(player_x))
    p_height = float(np.max(player_y) - np.min(player_y))
    t_width = float(np.max(target_x) - np.min(target_x))
    t_height = float(np.max(target_y) - np.min(target_y))

    if min(p_width, p_height, t_width, t_height) < 0.001:
        return 0

    # Normalize player and target independently to a 0..1 body box.
    px = (player_x - np.min(player_x)) / p_width
    py = (player_y - np.min(player_y)) / p_height
    tx = (target_x - np.min(target_x)) / t_width
    ty = (target_y - np.min(target_y)) / t_height

    # Test both orientations to avoid left/right webcam mirroring issues.
    normal_distances = np.sqrt((px - tx) ** 2 + (py - ty) ** 2)
    mirrored_distances = np.sqrt(((1.0 - px) - tx) ** 2 + (py - ty) ** 2)

    normal_error = float(np.mean(normal_distances))
    mirrored_error = float(np.mean(mirrored_distances))
    average_error = min(normal_error, mirrored_error)

    # Smooth score: small pose errors still produce a useful percentage.
    score = 100.0 * math.exp(-2.5 * average_error)

    return int(max(0, min(100, round(score))))

# =====================================================
# 9. DRAW PLAYER SKELETON
# =====================================================

def draw_player(frame, landmarks):
    height, width = frame.shape[:2]

    for a, b in CONNECTIONS:
        p1 = landmarks[a]
        p2 = landmarks[b]

        v1 = getattr(p1, "visibility", 1.0)
        v2 = getattr(p2, "visibility", 1.0)

        if v1 > 0.5 and v2 > 0.5:
            cv2.line(
                frame,
                (int(p1.x * width), int(p1.y * height)),
                (int(p2.x * width), int(p2.y * height)),
                GREEN, 3
            )

    for index in IMPORTANT_POINTS:
        point = landmarks[index]
        if getattr(point, "visibility", 1.0) > 0.5:
            cv2.circle(
                frame,
                (int(point.x * width), int(point.y * height)),
                6, RED, -1
            )

# =====================================================
# 10. OPEN CAMERA AND MEDIAPIPE
# =====================================================

def start_camera():
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError(
            "Cannot open camera. Close other apps using the webcam."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1
    )

    detector = vision.PoseLandmarker.create_from_options(options)
    return camera, detector

# =====================================================
# 11. GAME VARIABLES
# =====================================================

level_index = 0
total_score = 0

level_start_time = time.time()
success_start = None
time_up_start = None
level_completed = False
game_finished = False
timestamp = 0

# =====================================================
# 12. MAIN PROGRAM
# =====================================================

camera = None
detector = None

try:
    cv2.namedWindow(GAME_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(GAME_NAME, 960, 480)
    cv2.setMouseCallback(GAME_NAME, mouse_callback)

    # START SCREEN
    print("Waiting for game start...")

    while True:
        cv2.imshow(GAME_NAME, create_start_screen())
        key = cv2.waitKey(30) & 0xFF

        if key == ord("q"):
            raise SystemExit

        if key == ord(" ") or start_requested:
            break

        if cv2.getWindowProperty(GAME_NAME, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit

    # START GAME
    print("Starting camera...")
    camera, detector = start_camera()
    print("Camera started successfully!")
    level_start_time = time.time()

    # GAME LOOP
    while True:
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r") and game_finished:
            level_index = 0
            total_score = 0
            game_finished = False
            level_completed = False
            success_start = None
            time_up_start = None
            level_start_time = time.time()
            continue

        # FINAL SCREEN
        if game_finished:
            screen = np.zeros((480, 960, 3), dtype=np.uint8)
            screen[:] = (40, 45, 30)

            put_text(screen, "CONGRATULATIONS!", (230, 140),
                     1.4, GREEN, 4)
            put_text(screen, "YOU COMPLETED ALL LEVELS!",
                     (230, 220), 0.8)
            put_text(screen, f"TOTAL SCORE: {total_score}",
                     (320, 290), 0.9, YELLOW)
            put_text(screen, "PRESS R TO PLAY AGAIN",
                     (310, 370), 0.7)

            cv2.imshow(GAME_NAME, screen)
            continue

        # CAMERA FRAME
        ret, frame = camera.read()

        if not ret:
            print("Camera frame could not be read.")
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

        # MEDIAPIPE
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(timestamp + 1, int(time.monotonic() * 1000))
        result = detector.detect_for_video(mp_image, timestamp)

        detected = False
        level_score = 0
        target = LEVELS[level_index]["pose"]

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]
            level_score = calculate_score(landmarks, target)
            draw_player(frame, landmarks)
            detected = True

        # TIMER
        elapsed = time.time() - level_start_time
        remaining = max(0, GAME_TIME - int(elapsed))

        # SUCCESS
        if detected and level_score >= WIN_SCORE:
            if success_start is None:
                success_start = time.time()

            if (time.time() - success_start >= SUCCESS_HOLD_TIME
                    and not level_completed):
                level_completed = True
                total_score += 100
        else:
            if not level_completed:
                success_start = None

        # NEXT LEVEL / LEVEL COMPLETED
        if level_completed:
            panel = draw_wall(640, 480)
            draw_hole(panel, target)

            put_text(panel, "LEVEL COMPLETED!", (120, 400),
                     0.9, GREEN, 3)
            put_text(frame, "GREAT JOB!", (180, 230),
                     1.0, GREEN, 3)

            game_screen = np.hstack((frame, panel))
            cv2.imshow(GAME_NAME, game_screen)

            if success_start is not None and time.time() - success_start >= 2.5:
                if level_index < len(LEVELS) - 1:
                    level_index += 1
                    level_start_time = time.time()
                    success_start = None
                    time_up_start = None
                    level_completed = False
                else:
                    game_finished = True
            continue

        # TIME UP - show retry message and restart this level after a short pause
        if remaining <= 0:
            panel = draw_wall(640, 480)
            draw_hole(panel, target)
            put_text(panel, "TIME UP! RESTARTING LEVEL",
                     (55, 400), 0.65, RED, 3)
            put_text(panel, "PLEASE GET READY...",
                     (155, 435), 0.55, WHITE, 2)
            game_screen = np.hstack((frame, panel))
            cv2.imshow(GAME_NAME, game_screen)

            # Use a dedicated timer for the retry screen.
            if time_up_start is None:
                time_up_start = time.time()

            if time.time() - time_up_start >= 2.0:
                level_start_time = time.time()
                success_start = None
                time_up_start = None
            continue

        # DRAW WALL
        panel = draw_wall(640, 480)
        draw_hole(panel, target)

        level = LEVELS[level_index]
        put_text(panel, level["name"], (20, 35), 0.8, YELLOW)
        put_text(panel, level["description"], (20, 75), 0.55)
        put_text(panel, f"TIME: {remaining}", (20, 120), 0.7)
        put_text(panel, f"MATCH: {level_score}%", (20, 160),
                 0.7, GREEN)
        put_text(panel, f"TOTAL SCORE: {total_score}",
                 (20, 200), 0.6)

        # PLAYER STATUS
        if detected:
            put_text(frame, f"MATCH: {level_score}%",
                     (20, 40), 0.8, GREEN)
        else:
            put_text(frame, "STAND IN FRONT OF CAMERA",
                     (20, 40), 0.6, RED)

        # COMBINE CAMERA AND WALL
        game_screen = np.hstack((frame, panel))
        cv2.imshow(GAME_NAME, game_screen)

        if cv2.getWindowProperty(GAME_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

finally:
    if camera is not None:
        camera.release()

    if detector is not None:
        detector.close()

    cv2.destroyAllWindows()
    print("GAME CLOSED")