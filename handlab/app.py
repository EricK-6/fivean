"""HandLab main loop: camera -> hand tracking -> active mode -> overlays."""
import threading
import time

import cv2
import numpy as np

from . import ui
from .config import CAM_H, CAM_W
from .modes.draw import DrawMode
from .modes.rps import RPSMode
from .modes.sign import SignMode
from .modes.teach import TeachMode
from .tracker import HandTracker

WINDOW = "HandLab"
TAB_H = 64
STATUS_H = 40
XRAY_W = 430


def list_cameras():
    """Camera names in the order OpenCV's AVFoundation backend numbers them (macOS only)."""
    try:
        import AVFoundation as AV
        devs = list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo)) + \
            list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeMuxed))
        return [(str(d.localizedName()), str(d.deviceType())) for d in devs]
    except Exception:
        return []


def pick_camera():
    """Prefer the Mac's built-in camera over an iPhone (Continuity Camera) or other devices."""
    cams = list_cameras()
    for i, (name, kind) in enumerate(cams):
        if "BuiltIn" in kind or "FaceTime" in name:
            return i, name
    for i, (name, kind) in enumerate(cams):
        if "Continuity" not in kind and "iPhone" not in name:
            return i, name
    return 0, cams[0][0] if cams else "camera 0"


class Camera:
    """Grabs frames on a background thread so the UI always gets the newest one."""

    def __init__(self, source):
        self.source = source
        self.is_file = isinstance(source, str)
        self.frame = None
        self.error = None
        self.frames = 0
        self._stop = threading.Event()
        self.cap = None
        self._open()
        threading.Thread(target=self._loop, daemon=True).start()

    def _open(self):
        if self.is_file:
            self.cap = cv2.VideoCapture(self.source)
        else:
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_AVFOUNDATION)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.error = None if self.cap.isOpened() else "open"

    def _loop(self):
        fails = 0
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.is_file else 0
        while not self._stop.is_set():
            ok, f = self.cap.read() if self.cap is not None and self.cap.isOpened() else (False, None)
            if ok:
                fails = 0
                self.frame = f
                self.frames += 1
                self.error = None
                if self.is_file:
                    time.sleep(1 / (fps or 30))
                continue
            if self.is_file and self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the video
                continue
            fails += 1
            if fails > 30:
                self.error = "read"
                self.frame = None
                time.sleep(1.5)
                self.cap.release()
                self._open()  # keep retrying: the camera may come back (permissions, unplug)
                fails = 0
            time.sleep(0.03)

    def read(self):
        return None if self.frame is None else self.frame.copy()

    def release(self):
        self._stop.set()
        time.sleep(0.05)
        if self.cap is not None:
            self.cap.release()


class App:
    def __init__(self, source=0, fullscreen=False, start_mode=0, headless=False):
        self.tracker = HandTracker()
        self.modes = [SignMode(self), TeachMode(self), DrawMode(self), RPSMode(self)]
        self.mode_i = start_mode
        self.xray = False
        self.help = False
        self.hands = []
        self.fps = 0.0
        self._last = time.perf_counter()
        self.headless = headless
        self.fullscreen = fullscreen
        self.source = source
        self.cam = None
        self._tab_rects = []
        self._toasts = []
        self._card_t = time.time()  # show the first mode's title card on launch
        self._frame_i = 0
        self._vignette = ui.Vignette()
        self._open_hand = ui.open_hand_pose()
        self.confetti = ui.Confetti()
        self.brightness = 128.0
        self.no_hand_t = 0.0

    @property
    def mode(self):
        return self.modes[self.mode_i]

    def switch(self, i):
        if 0 <= i < len(self.modes) and i != self.mode_i:
            self.mode_i = i
            self.mode.on_enter()
            self._card_t = time.time()

    def toast(self, text, color=ui.GOOD, secs=2.8):
        """Show a short message under the tab bar (one consistent style for all modes)."""
        self._toasts = [(text, color, time.time(), secs)] + [t for t in self._toasts if t[0] != text][:2]

    # ---------------------------------------------------------------- one frame
    def step(self, raw):
        """Process one camera frame (BGR, un-mirrored) and return the rendered UI."""
        now = time.perf_counter()
        dt = min(now - self._last, 0.1)
        self._last = now
        self.fps = 0.9 * self.fps + 0.1 * (1 / max(dt, 1e-3)) if self.fps else 1 / max(dt, 1e-3)

        frame = cv2.flip(raw, 1)
        if frame.shape[1] != CAM_W or frame.shape[0] != CAM_H:
            frame = _fit(frame, CAM_W, CAM_H)
        self.hands = self.tracker.process(frame)
        self._frame_i += 1
        if self._frame_i % 15 == 1:  # brightness check, cheap on a thumbnail
            self.brightness = float(cv2.resize(frame, (64, 36)).mean())
        self.no_hand_t = 0.0 if self.hands else self.no_hand_t + dt
        self._vignette.apply(frame)

        # modes draw into the area above the status bar (a view, so no copies)
        view = frame[:CAM_H - STATUS_H]
        self.mode.update(view, self.hands, dt)
        if self.no_hand_t > 3.0 and not self.help and time.time() - self._card_t > 1.6 \
                and self.mode.wants_hand_prompt():
            self._draw_hand_prompt(view)
        if self.xray:
            self._draw_xray(view)
        self.confetti.draw(frame, dt)
        self._draw_tabs(frame)
        self._draw_status(frame)
        self._draw_toasts(frame)
        self._draw_title_card(frame)
        if self.help:
            self._draw_help(view)
        return frame

    # ---------------------------------------------------------------- overlays
    def _draw_tabs(self, frame):
        H, W = frame.shape[:2]
        ui.panel(frame, 0, 0, W, TAB_H, 0.88, radius=0)
        cv2.circle(frame, (32, TAB_H // 2), 11, ui.ACCENT, -1, cv2.LINE_AA)
        cv2.circle(frame, (32, TAB_H // 2), 5, ui.WHITE, -1, cv2.LINE_AA)
        ui.put_text(frame, "HandLab", (52, TAB_H // 2), 26, ui.WHITE, "bold", "lm")
        x = 182
        self._tab_rects = []
        for i, m in enumerate(self.modes):
            label = m.name
            tw = ui.text_size(label, 18, "medium")[0] + 58
            active = i == self.mode_i
            if active:
                ui.panel(frame, x, 12, tw, TAB_H - 24, 0.95, (92, 66, 34), 10)
            nc = ui.ACCENT if active else (80, 74, 70)
            cv2.circle(frame, (x + 22, TAB_H // 2), 12, nc, -1, cv2.LINE_AA)
            ui.put_text(frame, str(i + 1), (x + 22, TAB_H // 2), 15, ui.BG if active else ui.WHITE, "bold", "cm")
            ui.put_text(frame, label, (x + 42, TAB_H // 2), 18, ui.WHITE if active else ui.MUTED, "medium", "lm")
            self._tab_rects.append((x, 12, x + tw, TAB_H - 12))
            x += tw + 6
        hx = W - 16
        for key, lbl in [("H", "help"), ("X", "under the hood")]:
            w = ui.text_size(key, 15, "bold")[0] + 16 + 8 + ui.text_size(lbl, 15)[0] + 22
            hx -= w
            ui.key_hint(frame, hx, TAB_H // 2 - 14, key, lbl, 15)
        if self.xray:  # mark the X-ray toggle as active
            cv2.rectangle(frame, (hx - 3, TAB_H // 2 - 17), (hx + 22, TAB_H // 2 + 17), ui.ACCENT, 2, cv2.LINE_AA)
        ui.put_text(frame, self.mode.tagline, (22, TAB_H + 14), 18, (200, 195, 190), "regular")

    def _draw_status(self, frame):
        H, W = frame.shape[:2]
        y = H - STATUS_H
        ui.panel(frame, 0, y, W, STATUS_H, 0.88, radius=0)
        x = 16
        for key, lbl in self.mode.hints:
            x = ui.key_hint(frame, x, y + 7, key, lbl, 14) - 6
        right = W - 16
        cam = f"{self.fps:3.0f} fps   tracking on {self.tracker.device}"
        right -= ui.put_text(frame, cam, (right, y + STATUS_H // 2), 14, ui.MUTED, "regular", "rm") + 18
        if self.brightness < 55:
            msg = "Low light: face a lamp or window"
            w = ui.text_size(msg, 14, "bold")[0] + 24
            ui.panel(frame, right - w, y + 7, w, STATUS_H - 14, 0.95, (30, 110, 160), 6)
            ui.put_text(frame, msg, (right - w // 2, y + STATUS_H // 2), 14, ui.WHITE, "bold", "cm")

    def _draw_toasts(self, frame):
        W = frame.shape[1]
        now = time.time()
        self._toasts = [t for t in self._toasts if now - t[2] < t[3]]
        y = TAB_H + 40
        for text, color, t0, secs in self._toasts:
            age = now - t0
            a = min(1.0, age / 0.15, (secs - age) / 0.4)
            w = ui.text_size(text, 20, "medium")[0] + 56
            yy = y - int(12 * (1 - min(1, age / 0.15)))
            ui.panel(frame, W // 2 - w // 2, yy, w, 46, 0.92 * a, (36, 32, 30), 23)
            cv2.circle(frame, (W // 2 - w // 2 + 24, yy + 23), 6, color, -1, cv2.LINE_AA)
            ui.put_text(frame, text, (W // 2 + 12, yy + 23), 20, ui.WHITE, "medium", "cm", alpha=a)
            y += 54

    def _draw_title_card(self, frame):
        age = time.time() - self._card_t
        if age > 1.6:
            return
        H, W = frame.shape[:2]
        a = min(1.0, age / 0.06, (1.6 - age) / 0.3)
        m = self.mode
        w = max(ui.text_size(m.name, 44, "bold")[0], ui.text_size(m.tagline, 20)[0]) + 140
        x, y = W // 2 - w // 2, H // 2 - 70
        ui.panel(frame, x - 4, y - 4, w + 8, 148, 0.98 * a, (36, 30, 26), 24)
        cv2.circle(frame, (x + 60, y + 70), 30, tuple(int(c * a) for c in ui.ACCENT), -1, cv2.LINE_AA)
        ui.put_text(frame, str(self.mode_i + 1), (x + 60, y + 70), 30, ui.BG, "bold", "cm", alpha=a)
        ui.put_text(frame, m.name, (x + 110, y + 50), 44, ui.WHITE, "bold", "lm", alpha=a)
        ui.put_text(frame, m.tagline, (x + 110, y + 98), 20, ui.MUTED, "regular", "lm", alpha=a)

    def _draw_hand_prompt(self, frame):
        H, W = frame.shape[:2]
        t = time.time()
        pulse = 0.5 + 0.5 * np.sin(t * 3)
        cx, cy = W // 2, H // 2 - 10
        ui.panel(frame, cx - 190, cy - 120, 380, 240, 0.55, radius=24)
        wave = np.radians(12 * np.sin(t * 4))
        pose = self._open_hand.reshape(21, 3).copy()
        c, s = np.cos(wave), np.sin(wave)
        pose[:, :2] = pose[:, :2] @ np.array([[c, s], [-s, c]])
        ui.glyph(frame, pose.reshape(-1), cx, cy - 22, 150, tuple(int(v * (0.6 + 0.4 * pulse)) for v in ui.ACCENT), 3)
        ui.put_text(frame, "Raise your hand into view", (cx, cy + 82), 22, ui.WHITE, "medium", "cm")

    def _draw_xray(self, frame):
        H, W = frame.shape[:2]
        x0, y0 = W - XRAY_W - 12, TAB_H + 12
        ui.panel(frame, x0, y0, XRAY_W, H - y0 - 150, 0.93, (30, 26, 24))
        ui.put_text(frame, "UNDER THE HOOD", (x0 + 18, y0 + 14), 15, ui.ACCENT, "bold")
        self.mode.draw_xray(frame, x0 + 18, y0 + 44, XRAY_W - 36, H - y0 - 210)
        # pipeline strip
        stages = self.mode.pipeline()
        if not stages:
            return
        x, y = 20, TAB_H + 44
        for i, (name, detail) in enumerate(stages):
            w = max(ui.text_size(name, 15, "bold")[0], ui.text_size(detail, 13)[0]) + 22
            ui.panel(frame, x, y, w, 46, 0.85, (60, 48, 30), 8)
            ui.put_text(frame, name, (x + w // 2, y + 15), 15, ui.WHITE, "bold", "cm")
            ui.put_text(frame, detail, (x + w // 2, y + 33), 13, ui.MUTED, "regular", "cm")
            x += w
            if i < len(stages) - 1:
                cv2.arrowedLine(frame, (x + 3, y + 23), (x + 21, y + 23), ui.ACCENT, 2, cv2.LINE_AA, tipLength=0.4)
                x += 24
        ui.put_text(frame, f"hand tracking {self.tracker.latency_ms:.0f} ms on {self.tracker.device}",
                    (20, y + 56), 13, ui.MUTED)

    def _draw_help(self, frame):
        H, W = frame.shape[:2]
        w, h = 640, 130 + 34 * (len(self.mode.keys) + 5)
        x, y = W // 2 - w // 2, max(TAB_H + 8, H // 2 - h // 2 + TAB_H // 2)
        ui.panel(frame, x, y, w, h, 0.94)
        ui.put_text(frame, self.mode.name, (x + 30, y + 24), 28, ui.WHITE, "bold")
        ui.put_text(frame, self.mode.tagline, (x + 30, y + 64), 17, ui.MUTED)
        yy = y + 106
        for key, desc in self.mode.keys + [("1-4", "switch demo (or click a tab)"),
                                           ("X", "under the hood: see the network"), ("F", "fullscreen"),
                                           ("H / Esc", "close help"), ("Q", "quit")]:
            ui.key_hint(frame, x + 30, yy, key, desc, 17)
            yy += 34

    # ---------------------------------------------------------------- input
    def on_key(self, key):
        if key == 255 or key < 0:
            return True
        if self.help and key in (27, ord("h")):
            self.help = False
            return True
        if self.mode.on_key(key):
            return True
        if key == ord("q"):
            return False
        if ord("1") <= key <= ord("4"):
            self.switch(key - ord("1"))
        elif key == ord("x"):
            self.xray = not self.xray
        elif key == ord("h"):
            self.help = not self.help
        elif key == ord("f"):
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
        return True

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for i, (x0, y0, x1, y1) in enumerate(self._tab_rects):
                if x0 <= x <= x1 and y0 <= y <= y1:
                    self.switch(i)

    # ---------------------------------------------------------------- run
    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, CAM_W, CAM_H)
        if self.fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(WINDOW, self._on_mouse)
        self.cam = Camera(self.source)
        started = time.time()
        last_count = -1
        try:
            while True:
                if self.cam.frames != last_count and self.cam.frame is not None:
                    last_count = self.cam.frames
                    out = self.step(self.cam.read())
                    cv2.imshow(WINDOW, out)
                elif self.cam.frame is None:
                    cv2.imshow(WINDOW, self._camera_screen(time.time() - started))
                key = cv2.waitKey(5) & 0xFF
                if not self.on_key(key):
                    break
                try:  # window closed with the red button
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
        finally:
            self.cam.release()
            self.tracker.close()
            cv2.destroyAllWindows()

    def _camera_screen(self, waited):
        img = np.full((CAM_H, CAM_W, 3), ui.BG, np.uint8)
        ui.put_text(img, "HandLab", (CAM_W // 2, 230), 64, ui.WHITE, "bold", "cm")
        if waited < 4 and self.cam.error is None:
            ui.put_text(img, "Starting camera" + "." * (int(waited * 3) % 4), (CAM_W // 2, 320), 26,
                        ui.MUTED, "regular", "cm")
            return img
        ui.put_text(img, "Can't read the camera", (CAM_W // 2, 320), 32, ui.WARN, "bold", "cm")
        lines = ["macOS: System Settings > Privacy & Security > Camera,",
                 "then allow the app you launched HandLab from (Terminal / VS Code) and restart it.",
                 "Wrong camera? List them with  ./run.sh --list-cameras",
                 "No camera at all? Play a recorded video:  ./run.sh --video demo.mov",
                 "Retrying automatically.  Press Q to quit."]
        for i, line in enumerate(lines):
            ui.put_text(img, line, (CAM_W // 2, 390 + i * 38), 20, ui.MUTED, "regular", "cm")
        return img


def _fit(frame, W, H):
    """Resize/crop any camera resolution to WxH without distortion."""
    h, w = frame.shape[:2]
    s = max(W / w, H / h)
    frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))))
    h, w = frame.shape[:2]
    x, y = (w - W) // 2, (h - H) // 2
    return frame[y:y + H, x:x + W]
