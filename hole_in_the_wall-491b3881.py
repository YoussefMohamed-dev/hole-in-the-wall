import cv2
import mediapipe as mp
import numpy as np
import time
import math
import os
import sys
import threading
import urllib.error
import urllib.request

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =====================================================
# 1. SETTINGS
# =====================================================

GAME_NAME = "HOLE IN THE WALL"
# The model lives next to this script, not in whatever folder the shell
# happens to be sitting in (that is what put it in C:\\Windows\\system32).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker.task")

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

# Pause lengths used by the game loop (values unchanged).
RETRY_PAUSE = 2.0
COMPLETE_PAUSE = 2.5

# The window is 960x480: two 480x480 panels side by side.
PANEL_WIDTH = 480
PANEL_HEIGHT = 480
WINDOW_WIDTH = PANEL_WIDTH * 2
WINDOW_HEIGHT = PANEL_HEIGHT

# ---- interface palette (BGR) ----
UI_BG = (30, 25, 21)
UI_BG_DEEP = (17, 14, 12)
UI_PANEL = (46, 40, 35)
UI_PANEL_EDGE = (92, 82, 72)
UI_TRACK = (66, 58, 52)
UI_INK = (243, 243, 243)
UI_MUTED = (154, 148, 141)
UI_ACCENT = (0, 214, 255)
UI_ACCENT_DIM = (0, 132, 168)
UI_GREEN = (120, 232, 96)
UI_RED = (78, 78, 236)

FONT_UI = cv2.FONT_HERSHEY_SIMPLEX
FONT_TITLE = cv2.FONT_HERSHEY_DUPLEX

# ---- startup: model download and camera probing ----
# Official MediaPipe pose landmarker models. The first one that downloads is
# saved as MODEL_PATH; the second is only a fallback if the first is unreachable.
MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
]

# A real .task file is several megabytes; anything smaller is a broken download.
MODEL_MIN_BYTES = 512 * 1024

CAMERA_INDICES = (0, 1, 2)

# How long a camera that opened is given to deliver its first frame.
CAMERA_WARMUP_SECONDS = 1.5
CAMERA_WARMUP_DELAY = 0.04

# =====================================================
# 2. CONNECTIONS, POINTS AND LEVELS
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

# --- LEVELS ---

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
# 3. DRAWING HELPERS
#
# Every label is measured with cv2.getTextSize before it is
# drawn, so a longer string can never push text past a panel
# edge or under another label.
# =====================================================


def text_size(text, scale, thickness=1, font=None):
    font = FONT_UI if font is None else font
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    return width, height, baseline


def fit_scale(text, max_width, scale, thickness=1, font=None, min_scale=0.28):
    """Shrink the font scale until the text fits inside max_width."""
    font = FONT_UI if font is None else font
    while scale > min_scale and text_size(text, scale, thickness, font)[0] > max_width:
        scale -= 0.02
    return scale


def draw_text(image, text, x, y, scale=0.6, color=UI_INK, thickness=1,
              font=None, anchor="lt", max_width=None):
    """
    Draw measured text.

    anchor is two letters:
      horizontal: l = x is the left edge, c = x is the centre, r = x is the right edge
      vertical:   t = y is the top, m = y is the middle, b = y is the baseline
    max_width squeezes the scale down until the string fits.
    """
    font = FONT_UI if font is None else font
    if max_width is not None:
        scale = fit_scale(text, max_width, scale, thickness, font)

    width, height, _ = text_size(text, scale, thickness, font)

    if anchor[0] == "l":
        origin_x = x
    elif anchor[0] == "c":
        origin_x = x - width / 2.0
    else:
        origin_x = x - width

    if anchor[1] == "t":
        origin_y = y + height
    elif anchor[1] == "m":
        origin_y = y + height / 2.0
    else:
        origin_y = y

    cv2.putText(image, text, (int(round(origin_x)), int(round(origin_y))),
                font, scale, color, thickness, cv2.LINE_AA)
    return width, height


def draw_spaced_text(image, text, centre_x, y, scale, color, thickness,
                     spacing, font=None):
    """Same as draw_text but with extra space between the letters."""
    font = FONT_UI if font is None else font
    widths = [text_size(character, scale, thickness, font)[0] for character in text]
    total = sum(widths) + spacing * (len(text) - 1)
    x = centre_x - total / 2.0

    for character, width in zip(text, widths):
        if character != " ":
            draw_text(image, character, x, y, scale, color, thickness, font, "lt")
        x += width + spacing

    return total


def _rounded_points(x1, y1, x2, y2, radius, steps=10):
    radius = int(max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2)))
    corners = [
        ((x1 + radius, y1 + radius), 180, 270),
        ((x2 - radius, y1 + radius), 270, 360),
        ((x2 - radius, y2 - radius), 0, 90),
        ((x1 + radius, y2 - radius), 90, 180),
    ]

    points = []
    for (cx, cy), start, end in corners:
        for angle in np.linspace(start, end, steps):
            radians = math.radians(angle)
            points.append((cx + radius * math.cos(radians),
                           cy + radius * math.sin(radians)))

    return np.array(points, dtype=np.int32)


def draw_rounded(image, x1, y1, x2, y2, radius=12, fill=None, alpha=1.0,
                 outline=None, thickness=1):
    """Filled and/or outlined rounded rectangle, optionally translucent."""
    height, width = image.shape[:2]

    x1 = int(max(0, min(x1, width - 2)))
    y1 = int(max(0, min(y1, height - 2)))
    x2 = int(max(x1 + 2, min(x2, width)))
    y2 = int(max(y1 + 2, min(y2, height)))

    points = _rounded_points(x1, y1, x2, y2, radius)

    if fill is not None:
        if alpha >= 0.999:
            cv2.fillPoly(image, [points], fill, cv2.LINE_AA)
        else:
            region = image[y1:y2, x1:x2]
            overlay = region.copy()
            local = points - np.array([x1, y1], dtype=np.int32)
            cv2.fillPoly(overlay, [local], fill, cv2.LINE_AA)
            image[y1:y2, x1:x2] = cv2.addWeighted(
                overlay, alpha, region, 1.0 - alpha, 0
            )

    if outline is not None:
        cv2.polylines(image, [points], True, outline, thickness, cv2.LINE_AA)


def draw_bar(image, x, y, width, height, fraction, color, track=UI_TRACK,
             track_alpha=0.85):
    """Rounded meter bar that fills from the left."""
    fraction = float(max(0.0, min(1.0, fraction)))

    draw_rounded(image, x, y, x + width, y + height, height // 2,
                 fill=track, alpha=track_alpha)

    filled = int(round(width * fraction))
    if filled >= height:
        draw_rounded(image, x, y, x + filled, y + height, height // 2, fill=color)
    elif filled > 1:
        cv2.ellipse(image, (x + filled // 2, y + height // 2),
                    (max(1, filled // 2), height // 2), 0, 0, 360,
                    color, -1, cv2.LINE_AA)


# --- BACKGROUNDS ---

_background_cache = {}
_vignette_cache = {}


def apply_vignette(image, strength=0.55):
    height, width = image.shape[:2]
    key = (width, height, strength)

    mask = _vignette_cache.get(key)
    if mask is None:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        distance = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
        distance /= math.sqrt(2.0)
        mask = np.clip(1.0 - strength * np.clip((distance - 0.40) / 0.60, 0, 1) ** 1.5,
                       0.0, 1.0).astype(np.float32)
        _vignette_cache[key] = mask

    return (image.astype(np.float32) * mask[..., None]).astype(np.uint8)


def create_menu_background(width=WINDOW_WIDTH, height=WINDOW_HEIGHT):
    """Dark gradient with a faint brick texture, built once and reused."""
    key = (width, height)
    if key in _background_cache:
        return _background_cache[key].copy()

    top = np.array(UI_BG, dtype=np.float32)
    bottom = np.array(UI_BG_DEEP, dtype=np.float32)

    background = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        blend = y / max(1, height - 1)
        background[y, :] = (top * (1.0 - blend) + bottom * blend).astype(np.uint8)

    texture = draw_wall(width, height).astype(np.float32)
    background = np.clip(background.astype(np.float32) * 0.93 + texture * 0.07,
                         0, 255).astype(np.uint8)

    background = apply_vignette(background, 0.60)
    _background_cache[key] = background
    return background.copy()


# =====================================================
# 4. START SCREEN
# =====================================================

start_requested = False
pointer = (-1, -1)


def mouse_callback(event, x, y, flags, param):
    global start_requested, pointer
    pointer = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        start_requested = True


def start_button_rect():
    width, height = 280, 66
    return (WINDOW_WIDTH - width) // 2, 282, width, height


def create_start_screen():
    screen = create_menu_background()

    draw_spaced_text(screen, "HOLE IN THE WALL", WINDOW_WIDTH // 2, 92, 1.45,
                     UI_INK, 3, 5, FONT_TITLE)
    cv2.line(screen, (WINDOW_WIDTH // 2 - 50, 148), (WINDOW_WIDTH // 2 + 50, 148),
             UI_ACCENT, 3, cv2.LINE_AA)
    draw_spaced_text(screen, "MATCH YOUR BODY WITH THE WALL OPENING",
                     WINDOW_WIDTH // 2, 164, 0.50, UI_MUTED, 1, 1.4)

    # How to play: three measured chips in a centred row.
    steps = ["STAND BACK", "MATCH THE POSE", "HOLD 1.5 SECONDS"]
    chips = []
    for index, step in enumerate(steps):
        label = "%d   %s" % (index + 1, step)
        scale = fit_scale(label, 220, 0.44, 1)
        chips.append((label, scale, text_size(label, scale, 1)[0] + 34))

    gap = 14
    row_width = sum(chip[2] for chip in chips) + gap * (len(chips) - 1)
    x = WINDOW_WIDTH // 2 - row_width / 2.0

    for label, scale, chip_width in chips:
        draw_rounded(screen, x, 208, x + chip_width, 246, 19,
                     fill=UI_PANEL, alpha=0.85, outline=UI_PANEL_EDGE, thickness=1)
        draw_text(screen, label, x + chip_width / 2.0, 227, scale, UI_INK, 1,
                  FONT_UI, "cm")
        x += chip_width + gap

    # START button, brighter while the pointer is over it.
    bx, by, bw, bh = start_button_rect()
    hovered = bx <= pointer[0] <= bx + bw and by <= pointer[1] <= by + bh

    draw_rounded(screen, bx + 4, by + 6, bx + bw + 4, by + bh + 6, 18,
                 fill=(0, 0, 0), alpha=0.35)
    draw_rounded(screen, bx, by, bx + bw, by + bh, 18,
                 fill=(150, 246, 130) if hovered else UI_GREEN,
                 outline=UI_INK if hovered else None, thickness=2)
    draw_text(screen, "START GAME", bx + bw / 2.0, by + bh / 2.0 - 1, 0.82,
              UI_BG_DEEP, 2, FONT_TITLE, "cm")

    draw_text(screen, "PRESS SPACE OR CLICK START", WINDOW_WIDTH // 2, 372, 0.50,
              UI_INK, 1, FONT_UI, "ct")
    draw_text(screen, "PRESS Q TO QUIT", WINDOW_WIDTH // 2, 404, 0.44, UI_MUTED, 1,
              FONT_UI, "ct")

    cv2.line(screen, (0, WINDOW_HEIGHT - 2), (WINDOW_WIDTH, WINDOW_HEIGHT - 2),
             UI_ACCENT_DIM, 2, cv2.LINE_AA)
    return screen


# =====================================================
# 5. WALL AND TARGET HOLE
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


# --- TARGET HOLE ---

def draw_hole(panel, target):
    height, width = panel.shape[:2]

    # Stroke sizes follow the panel width so the hole keeps the same
    # proportions on any panel size.
    unit = width / 640.0
    hole_stroke = max(6, int(round(38 * unit)))
    head_radius = max(10, int(round(30 * unit)))
    outline_stroke = max(2, int(round(3 * unit)))
    joint_radius = max(2, int(round(5 * unit)))

    def get_point(index):
        x, y = target[index]
        return (
            int(width * (0.12 + x * 0.76)),
            int(height * (0.15 + y * 0.78))
        )

    for a, b in CONNECTIONS:
        cv2.line(panel, get_point(a), get_point(b),
                 BLACK, hole_stroke, cv2.LINE_AA)

    cv2.circle(panel, get_point(0), head_radius, BLACK, -1, cv2.LINE_AA)

    for a, b in CONNECTIONS:
        cv2.line(panel, get_point(a), get_point(b),
                 YELLOW, outline_stroke, cv2.LINE_AA)

    for index in target:
        cv2.circle(panel, get_point(index), joint_radius, WHITE, -1)


# =====================================================
# 6. SCORE AND PLAYER SKELETON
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


# --- PLAYER SKELETON ---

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
# 7. IN-GAME HUD
# =====================================================

def split_level_name(name, index):
    """'LEVEL 1 - EASY' -> ('LEVEL 1', 'EASY'), with a safe fallback."""
    if " - " in name:
        head, _, tail = name.partition(" - ")
        return head, tail
    return "LEVEL %d" % (index + 1), name


def draw_hud(frame, index, level_score, remaining_fraction, remaining_seconds,
             total_score, detected, hold_fraction, pulse):
    height, width = frame.shape[:2]
    level = LEVELS[index]
    margin = 12

    # ---- level badge, top left ----
    card_x, card_y, card_w, card_h = margin, margin, 286, 72
    draw_rounded(frame, card_x, card_y, card_x + card_w, card_y + card_h, 14,
                 fill=UI_BG, alpha=0.74, outline=UI_PANEL_EDGE, thickness=1)

    badge_x, badge_y, badge = card_x + 10, card_y + 14, 44
    draw_rounded(frame, badge_x, badge_y, badge_x + badge, badge_y + badge, 11,
                 fill=UI_ACCENT, alpha=0.95)
    draw_text(frame, str(index + 1), badge_x + badge / 2.0, badge_y + badge / 2.0,
              0.92, UI_BG_DEEP, 2, FONT_TITLE, "cm")

    text_x = badge_x + badge + 12
    text_room = card_x + card_w - text_x - 12
    head, tail = split_level_name(level["name"], index)
    draw_text(frame, "%s OF %d" % (head, len(LEVELS)), text_x, card_y + 12, 0.36,
              UI_MUTED, 1, FONT_UI, "lt", max_width=text_room)
    draw_text(frame, tail, text_x, card_y + 24, 0.58, UI_ACCENT, 2, FONT_UI, "lt",
              max_width=text_room)
    draw_text(frame, level["description"], text_x, card_y + 47, 0.44, UI_INK, 1,
              FONT_UI, "lt", max_width=text_room)

    # ---- total score, top right ----
    score_w = 140
    score_x = width - margin - score_w
    draw_rounded(frame, score_x, card_y, score_x + score_w, card_y + card_h, 14,
                 fill=UI_BG, alpha=0.74, outline=UI_PANEL_EDGE, thickness=1)
    draw_text(frame, "TOTAL SCORE", score_x + score_w / 2.0, card_y + 12, 0.34,
              UI_MUTED, 1, FONT_UI, "ct", max_width=score_w - 20)
    draw_text(frame, str(total_score), score_x + score_w / 2.0, card_y + 42, 0.88,
              UI_INK, 2, FONT_TITLE, "cm", max_width=score_w - 24)

    # ---- match meter, bottom left ----
    meter_w, meter_h = 222, 58
    meter_y = height - margin - meter_h
    draw_rounded(frame, margin, meter_y, margin + meter_w, meter_y + meter_h, 14,
                 fill=UI_BG, alpha=0.74, outline=UI_PANEL_EDGE, thickness=1)

    if level_score >= WIN_SCORE:
        score_color = UI_GREEN
    elif level_score >= 50:
        score_color = UI_ACCENT
    else:
        score_color = UI_RED

    holding = hold_fraction > 0
    draw_text(frame, "HOLD ON" if holding else "MATCH", margin + 12, meter_y + 9,
              0.36, UI_GREEN if holding else UI_MUTED, 1, FONT_UI, "lt")
    draw_text(frame, "%d%%" % level_score, margin + meter_w - 12, meter_y + 6,
              0.62, score_color, 2, FONT_UI, "rt", max_width=meter_w - 84)

    draw_bar(frame, margin + 12, meter_y + 31, meter_w - 24, 9,
             level_score / 100.0, score_color)
    if holding:
        draw_bar(frame, margin + 12, meter_y + 46, meter_w - 24, 5,
                 hold_fraction, UI_GREEN, track_alpha=0.55)

    # ---- timer, bottom right ----
    timer_x = width - margin - meter_w
    low_time = remaining_seconds <= 5
    timer_edge = UI_RED if (low_time and pulse > 0.45) else UI_PANEL_EDGE
    draw_rounded(frame, timer_x, meter_y, timer_x + meter_w, meter_y + meter_h, 14,
                 fill=UI_BG, alpha=0.74, outline=timer_edge,
                 thickness=2 if low_time else 1)

    draw_text(frame, "TIME LEFT", timer_x + 12, meter_y + 9, 0.36,
              UI_RED if low_time else UI_MUTED, 1, FONT_UI, "lt")
    draw_text(frame, "%ds" % int(math.ceil(remaining_seconds)),
              timer_x + meter_w - 12, meter_y + 6, 0.62,
              UI_RED if low_time else UI_ACCENT, 2, FONT_UI, "rt",
              max_width=meter_w - 110)

    draw_bar(frame, timer_x + 12, meter_y + 31, meter_w - 24, 9,
             remaining_fraction, UI_RED if low_time else UI_ACCENT)

    # ---- stand-in-front hint ----
    if not detected:
        hint = "STAND IN FRONT OF CAMERA"
        hint_scale = fit_scale(hint, 300, 0.42, 1)
        hint_w = text_size(hint, hint_scale, 1)[0] + 28
        hint_x = width // 2 - hint_w // 2
        hint_y = meter_y - 10 - 30
        draw_rounded(frame, hint_x, hint_y, hint_x + hint_w, hint_y + 30, 15,
                     fill=UI_RED, alpha=0.82)
        draw_text(frame, hint, width // 2, hint_y + 15, hint_scale, WHITE, 1,
                  FONT_UI, "cm")


# =====================================================
# 8. OVERLAYS AND END SCREENS
# =====================================================

def dim_screen(screen, alpha=0.50):
    overlay = np.empty_like(screen)
    overlay[:] = UI_BG_DEEP
    return cv2.addWeighted(overlay, alpha, screen, 1.0 - alpha, 0)


def draw_centred_card(screen, card_w, card_h):
    screen_height, screen_width = screen.shape[:2]
    x1 = (screen_width - card_w) // 2
    y1 = (screen_height - card_h) // 2
    draw_rounded(screen, x1, y1, x1 + card_w, y1 + card_h, 20,
                 fill=UI_BG, alpha=0.97, outline=UI_PANEL_EDGE, thickness=2)
    return x1, y1, card_w, card_h


def create_level_completed_screen(game_screen, total_score, progress):
    screen = dim_screen(game_screen, 0.45)
    x1, y1, card_w, card_h = draw_centred_card(screen, 470, 186)
    centre = x1 + card_w / 2.0

    draw_text(screen, "LEVEL COMPLETED", centre, y1 + 26, 0.92, UI_GREEN, 3,
              FONT_TITLE, "ct", max_width=card_w - 60)
    draw_text(screen, "+100 POINTS", centre, y1 + 78, 0.62, UI_ACCENT, 2,
              FONT_UI, "ct", max_width=card_w - 60)
    draw_text(screen, "TOTAL SCORE %d" % total_score, centre, y1 + 114, 0.46,
              UI_MUTED, 1, FONT_UI, "ct", max_width=card_w - 60)
    draw_bar(screen, x1 + 60, y1 + 150, card_w - 120, 6, progress, UI_GREEN,
             track_alpha=0.45)
    return screen


def create_time_up_screen(game_screen, progress):
    screen = dim_screen(game_screen, 0.50)
    x1, y1, card_w, card_h = draw_centred_card(screen, 470, 186)
    centre = x1 + card_w / 2.0

    draw_text(screen, "TIME UP", centre, y1 + 26, 1.05, UI_RED, 3, FONT_TITLE,
              "ct", max_width=card_w - 60)
    draw_text(screen, "RESTARTING LEVEL", centre, y1 + 82, 0.62, UI_INK, 2,
              FONT_UI, "ct", max_width=card_w - 60)
    draw_text(screen, "GET READY", centre, y1 + 118, 0.46, UI_MUTED, 1, FONT_UI,
              "ct", max_width=card_w - 60)
    draw_bar(screen, x1 + 60, y1 + 150, card_w - 120, 6, progress, UI_RED,
             track_alpha=0.45)
    return screen


def create_final_screen(total_score):
    screen = create_menu_background()
    x1, y1, card_w, card_h = draw_centred_card(screen, 540, 302)
    centre = x1 + card_w / 2.0

    draw_text(screen, "ALL LEVELS DONE", centre, y1 + 26, 0.94, UI_GREEN, 3,
              FONT_TITLE, "ct", max_width=card_w - 70)
    draw_text(screen, "YOU COMPLETED EVERY LEVEL", centre, y1 + 76, 0.48,
              UI_MUTED, 1, FONT_UI, "ct", max_width=card_w - 70)
    draw_text(screen, "TOTAL SCORE", centre, y1 + 112, 0.44, UI_MUTED, 1,
              FONT_UI, "ct", max_width=card_w - 70)
    draw_text(screen, str(total_score), centre, y1 + 140, 1.70, UI_ACCENT, 3,
              FONT_TITLE, "ct", max_width=card_w - 90)

    cv2.line(screen, (x1 + 80, y1 + 226), (x1 + card_w - 80, y1 + 226),
             UI_PANEL_EDGE, 1, cv2.LINE_AA)

    draw_text(screen, "PRESS R TO PLAY AGAIN", centre, y1 + 244, 0.60, UI_INK, 2,
              FONT_UI, "ct", max_width=card_w - 70)
    draw_text(screen, "PRESS Q TO QUIT", centre, y1 + 274, 0.44, UI_MUTED, 1,
              FONT_UI, "ct", max_width=card_w - 70)
    return screen


def wrap_text(text, max_width, scale, thickness=1, font=None):
    """Split one long line into pieces that each fit inside max_width."""
    font = FONT_UI if font is None else font
    if text_size(text, scale, thickness, font)[0] <= max_width:
        return [text]

    pieces = []
    current = ""

    for word in text.split(" "):
        candidate = word if not current else current + " " + word
        if text_size(candidate, scale, thickness, font)[0] <= max_width:
            current = candidate
            continue

        if current:
            pieces.append(current)

        # A single word wider than the card (a long path or URL) is hard-split.
        while text_size(word, scale, thickness, font)[0] > max_width and len(word) > 1:
            cut = len(word) - 1
            while cut > 1 and text_size(word[:cut], scale, thickness, font)[0] > max_width:
                cut -= 1
            pieces.append(word[:cut])
            word = word[cut:]

        current = word

    if current:
        pieces.append(current)

    return pieces or [text]


def create_message_screen(title, lines, accent=UI_RED, card_w=620, note=None):
    """A centred card with a title, wrapped body lines and an optional note."""
    screen = create_menu_background()

    body = []
    for line in lines:
        if line == "":
            body.append("")
            continue
        body.extend(wrap_text(line, card_w - 64, 0.46, 1, FONT_UI))

    line_gap = 29
    top = 84
    bottom = 44 if note is None else 78
    max_height = WINDOW_HEIGHT - 44

    while (top + line_gap * max(1, len(body)) + bottom > max_height
           and line_gap > 19):
        line_gap -= 1

    card_h = top + line_gap * max(1, len(body)) + bottom
    card_h = min(max(card_h, 200), max_height)

    x1, y1, card_w, card_h = draw_centred_card(screen, card_w, card_h)
    centre = x1 + card_w / 2.0

    draw_text(screen, title, centre, y1 + 28, 0.88, accent, 3, FONT_TITLE, "ct",
              max_width=card_w - 60)

    y = y1 + top
    for line in body:
        if line:
            draw_text(screen, line, centre, y, 0.46, UI_INK, 1, FONT_UI, "ct",
                      max_width=card_w - 60)
        y += line_gap

    if note:
        draw_text(screen, note, centre, y1 + card_h - 40, 0.42, UI_MUTED, 1,
                  FONT_UI, "ct", max_width=card_w - 60)

    return screen


def show_message_screen(title, lines, accent=UI_RED, note=None):
    """Show a static message until a key is pressed or the window closes."""
    screen = create_message_screen(title, lines, accent=accent, note=note)

    while True:
        cv2.imshow(GAME_NAME, screen)
        if (cv2.waitKey(30) & 0xFF) != 255:
            break
        if cv2.getWindowProperty(GAME_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break


# =====================================================
# 9. STARTUP: MODEL FILE, CAMERA, MEDIAPIPE
#
# Startup problems are reported one at a time and by name, so the card
# on screen always says which one actually happened:
#   MODEL FILE MISSING     - no .task file on disk and the download failed
#   MODEL FILE UNREADABLE  - the file is there but MediaPipe rejects it
#   CAMERA NOT FOUND       - no camera index/backend delivered a frame
#   CAMERA LOST            - a camera that worked stopped sending frames
# =====================================================


def model_absolute_path():
    return os.path.abspath(MODEL_PATH)


def model_file_problem():
    """None when the model file looks usable, otherwise 'missing'/'incomplete'."""
    path = model_absolute_path()

    if not os.path.isfile(path):
        return "missing"

    try:
        size = os.path.getsize(path)
    except OSError:
        return "missing"

    if size < MODEL_MIN_BYTES:
        return "incomplete"

    return None


def format_megabytes(byte_count):
    return "%.1f MB" % (byte_count / (1024.0 * 1024.0))


def download_model_file(progress=None):
    """
    Fetch the pose model from MediaPipe and save it to MODEL_PATH.

    Returns (True, url) or (False, reason).
    """
    target = model_absolute_path()
    folder = os.path.dirname(target)

    if folder and not os.path.isdir(folder):
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as error:
            return False, "could not create the folder: %s" % error

    last_error = "unknown error"

    for url in MODEL_URLS:
        temporary = target + ".download"
        print("Downloading model from:", url)

        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "hole-in-the-wall-game"}
            )

            with urllib.request.urlopen(request, timeout=30) as response, \
                    open(temporary, "wb") as handle:
                expected = int(response.headers.get("Content-Length") or 0)
                written = 0

                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    handle.write(chunk)
                    written += len(chunk)
                    if progress is not None:
                        progress(written, expected)

            if written < MODEL_MIN_BYTES:
                raise OSError("download was only %d bytes" % written)

            os.replace(temporary, target)
            print("Model saved to:", target, "(%s)" % format_megabytes(written))
            return True, url

        except Exception as error:
            last_error = str(error) or error.__class__.__name__
            print("Download failed:", url, "->", last_error)
            try:
                if os.path.exists(temporary):
                    os.remove(temporary)
            except OSError:
                pass

    return False, last_error


def show_download_card():
    """
    Download the model while a DOWNLOADING MODEL... card stays on screen.

    Returns {'ok': bool, 'detail': str, 'window_open': bool}.
    """
    progress = {"bytes": 0, "total": 0}
    outcome = {"ok": False, "detail": "unknown error"}

    def on_progress(written, total):
        progress["bytes"] = written
        progress["total"] = total

    def worker():
        outcome["ok"], outcome["detail"] = download_model_file(on_progress)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    window_open = True

    while thread.is_alive():
        downloaded = format_megabytes(progress["bytes"])
        if progress["total"]:
            amount = "%s of %s" % (downloaded, format_megabytes(progress["total"]))
        else:
            amount = downloaded + " downloaded"

        screen = create_message_screen(
            "DOWNLOADING MODEL...",
            [
                "The pose model was not on this PC, so the game",
                "is fetching it from MediaPipe now.",
                "",
                amount,
                "",
                "This happens once. Keep this window open.",
            ],
            accent=UI_ACCENT,
            note="Press Q to quit",
        )

        try:
            cv2.imshow(GAME_NAME, screen)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                window_open = False
                break
            if cv2.getWindowProperty(GAME_NAME, cv2.WND_PROP_VISIBLE) < 1:
                window_open = False
                break
        except cv2.error:
            window_open = False
            break

    thread.join()

    return {
        "ok": outcome["ok"],
        "detail": outcome["detail"],
        "window_open": window_open,
    }


def camera_backends():
    """(label, cv2 backend id) pairs to try, most likely first."""
    backends = []

    if sys.platform.startswith("win"):
        direct_show = getattr(cv2, "CAP_DSHOW", None)
        if direct_show is not None:
            backends.append(("DirectShow", direct_show))

    # CAP_ANY is the platform default (Media Foundation on Windows).
    backends.append(("default", getattr(cv2, "CAP_ANY", 0)))
    return backends


def open_camera(index, backend):
    """Return (camera, None) when frames arrive, otherwise (None, reason)."""
    try:
        camera = cv2.VideoCapture(index, backend)
    except cv2.error:
        return None, "could not open"

    if camera is None or not camera.isOpened():
        if camera is not None:
            camera.release()
        return None, "could not open"

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    # Many Windows cameras answer the first few reads with nothing, so keep
    # reading for a moment before calling this one dead.
    deadline = time.monotonic() + CAMERA_WARMUP_SECONDS

    while time.monotonic() < deadline:
        ok, frame = camera.read()
        if ok and frame is not None and getattr(frame, "size", 0):
            return camera, None
        time.sleep(CAMERA_WARMUP_DELAY)

    camera.release()
    return None, "opened but sent no frames"


def start_camera(on_attempt=None):
    """
    Find a camera that actually delivers frames.

    Returns (camera, label, attempts). Raises RuntimeError with .attempts
    when no index/backend pair works.
    """
    attempts = []

    for index in CAMERA_INDICES:
        for backend_label, backend in camera_backends():
            label = "camera %d, %s" % (index, backend_label)

            if on_attempt is not None:
                on_attempt(label)

            print("Trying %s ..." % label, end=" ")
            camera, reason = open_camera(index, backend)

            if camera is not None:
                print("OK")
                return camera, label, attempts

            print(reason)
            attempts.append("%s - %s" % (label, reason))

    error = RuntimeError("No camera returned a frame.")
    error.attempts = attempts
    raise error


def create_detector():
    """Load the pose landmarker. Raises when the model file is unusable."""
    # MediaPipe on Windows cannot open a model path that contains non-ASCII
    # characters (an Arabic folder name, for example), and it reports that as
    # an unreadable model. Reading the bytes here and handing MediaPipe the
    # buffer skips the file path completely, whatever the folder is called.
    with open(MODEL_PATH, "rb") as handle:
        model_bytes = handle.read()

    if len(model_bytes) < 512 * 1024:
        raise ValueError(
            "the model file is only %d bytes, so the download was incomplete"
            % len(model_bytes)
        )

    try:
        base_options = python.BaseOptions(model_asset_buffer=model_bytes)
    except TypeError:
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1
    )

    return vision.PoseLandmarker.create_from_options(options)


# =====================================================
# 10. GAME VARIABLES AND MAIN PROGRAM
# =====================================================

level_index = 0
total_score = 0

level_start_time = time.time()
success_start = None
time_up_start = None
level_completed = False
game_finished = False
timestamp = 0


# --- MAIN PROGRAM ---

camera = None
detector = None


def draw_wall_panel(index):
    """The right-hand panel: wall plus the target pose."""
    panel = draw_wall(PANEL_WIDTH, PANEL_HEIGHT)
    draw_hole(panel, LEVELS[index]["pose"])

    label = "TARGET POSE"
    draw_text(panel, label, 20, 14, 0.38, (214, 214, 224), 1, FONT_UI, "lt")
    cv2.line(panel, (20, 32),
             (20 + text_size(label, 0.38, 1)[0], 32),
             (214, 214, 224), 1, cv2.LINE_AA)
    return panel


def draw_camera_probe_card(label):
    """A short card shown while each camera index/backend is tried."""
    screen = create_message_screen(
        "LOOKING FOR CAMERA",
        [
            "Trying: " + label,
            "",
            "A working camera opens in a moment.",
        ],
        accent=UI_ACCENT,
    )

    try:
        cv2.imshow(GAME_NAME, screen)
        cv2.waitKey(1)
    except cv2.error:
        pass


def main():
    global start_requested, camera, detector
    global level_index, total_score, level_start_time, success_start
    global time_up_start, level_completed, game_finished, timestamp

    cv2.namedWindow(GAME_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(GAME_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)
    cv2.setMouseCallback(GAME_NAME, mouse_callback)

    try:
        # ---- MODEL FILE ----
        problem = model_file_problem()

        if problem is not None:
            print("Model file problem (%s):" % problem, model_absolute_path())
            outcome = show_download_card()

            if not outcome["window_open"]:
                return

            if not outcome["ok"]:
                print("Model download failed:", outcome["detail"])

                if problem == "incomplete":
                    title = "MODEL FILE BROKEN"
                    first = "The pose model file on this PC is incomplete,"
                    second = "and downloading a fresh copy did not work:"
                else:
                    title = "MODEL FILE MISSING"
                    first = "The pose model is not on this PC,"
                    second = "and downloading it did not work:"

                show_message_screen(
                    title,
                    [
                        first,
                        second,
                        outcome["detail"],
                        "",
                        "Save the model file here:",
                        model_absolute_path(),
                        "",
                        "Download it from:",
                        MODEL_URLS[0],
                        "",
                        "Keep the name pose_landmarker.task, then run again.",
                    ],
                    accent=UI_RED,
                    note="Press any key to close.",
                )
                return

        # ---- MEDIAPIPE ----
        try:
            detector = create_detector()
        except Exception as error:
            print("Model could not be loaded:", error)
            show_message_screen(
                "MODEL FILE UNREADABLE",
                [
                    "The pose model is on this PC, but MediaPipe",
                    "could not load it:",
                    model_absolute_path(),
                    "",
                    "Delete that file and run the game again.",
                    "It will download a fresh copy.",
                ],
                accent=UI_RED,
                note="Press any key to close.",
            )
            return

        print("Pose model loaded from:", model_absolute_path())

        # START SCREEN
        print("Waiting for game start...")

        while True:
            cv2.imshow(GAME_NAME, create_start_screen())
            key = cv2.waitKey(30) & 0xFF

            if key == ord("q"):
                return

            if key == ord(" ") or start_requested:
                break

            if cv2.getWindowProperty(GAME_NAME, cv2.WND_PROP_VISIBLE) < 1:
                return

        # START GAME
        print("Looking for a camera...")

        try:
            camera, camera_label, attempts = start_camera(draw_camera_probe_card)
        except RuntimeError as error:
            attempts = getattr(error, "attempts", [])
            print("No camera found. Tried:", attempts)
            show_message_screen(
                "CAMERA NOT FOUND",
                [
                    "No camera on this PC sent a picture.",
                    "Tried:",
                ] + attempts + [
                    "",
                    "Close other apps that use the webcam",
                    "(Teams, Zoom, Camera), then run again.",
                ],
                accent=UI_RED,
                note="Press any key to close.",
            )
            return

        print("Camera started:", camera_label)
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
                cv2.imshow(GAME_NAME, create_final_screen(total_score))

                if cv2.getWindowProperty(GAME_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue

            # CAMERA FRAME
            ret, frame = camera.read()

            if not ret:
                print("Camera frame could not be read. Camera:", camera_label)
                show_message_screen(
                    "CAMERA LOST",
                    [
                        "The webcam stopped sending frames",
                        "while the game was running.",
                        "",
                        "Check the cable, or close the app that",
                        "took the camera, then run again.",
                    ],
                    accent=UI_RED,
                    note="Press any key to close."
                )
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

            # Display copy, sized to the left panel.
            view = cv2.resize(frame, (PANEL_WIDTH, PANEL_HEIGHT))

            detected = False
            level_score = 0
            target = LEVELS[level_index]["pose"]

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                level_score = calculate_score(landmarks, target)
                draw_player(view, landmarks)
                detected = True

            # TIMER
            elapsed = time.time() - level_start_time
            remaining = max(0, GAME_TIME - int(elapsed))
            remaining_seconds = max(0.0, GAME_TIME - elapsed)
            remaining_fraction = min(1.0, remaining_seconds / GAME_TIME)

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
                game_screen = np.hstack((view, draw_wall_panel(level_index)))

                held = 0.0 if success_start is None else time.time() - success_start
                cv2.imshow(GAME_NAME, create_level_completed_screen(
                    game_screen, total_score,
                    min(1.0, held / COMPLETE_PAUSE)
                ))

                if (success_start is not None
                        and time.time() - success_start >= COMPLETE_PAUSE):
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
                game_screen = np.hstack((view, draw_wall_panel(level_index)))

                # Use a dedicated timer for the retry screen.
                if time_up_start is None:
                    time_up_start = time.time()

                cv2.imshow(GAME_NAME, create_time_up_screen(
                    game_screen,
                    min(1.0, (time.time() - time_up_start) / RETRY_PAUSE)
                ))

                if time.time() - time_up_start >= RETRY_PAUSE:
                    level_start_time = time.time()
                    success_start = None
                    time_up_start = None
                continue

            # DRAW WALL
            panel = draw_wall_panel(level_index)

            # PLAYER STATUS AND HUD
            hold_fraction = 0.0
            if success_start is not None and level_score >= WIN_SCORE:
                hold_fraction = min(1.0, (time.time() - success_start) / SUCCESS_HOLD_TIME)

            draw_hud(
                view, level_index, level_score, remaining_fraction,
                remaining_seconds, total_score, detected, hold_fraction,
                0.5 + 0.5 * abs(math.sin(time.time() * 6.0))
            )

            # COMBINE CAMERA AND WALL
            cv2.imshow(GAME_NAME, np.hstack((view, panel)))

            if cv2.getWindowProperty(GAME_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        if camera is not None:
            camera.release()

        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()
        print("GAME CLOSED")


if __name__ == "__main__":
    main()
