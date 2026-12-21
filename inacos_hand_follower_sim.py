"""INACOS Phase 4: hand-follower command simulation. NO motor/MQTT output."""
import argparse
import math
import statistics
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import socket
import struct
import threading
import time

HEADER = struct.Struct("!4sII")
MAX_JPEG = 64 * 1024
WINDOW = "INACOS | Hand Follower Simulation"
CONNECTIONS = (
    (0,1),(1,2),(2,3),(3,4), (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12), (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17),
)


def recv_exact(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    offset = 0
    while offset < size:
        n = sock.recv_into(view[offset:])
        if n == 0:
            raise ConnectionError("ESP32 closed connection")
        offset += n
    return data


def read_frame(sock):
    magic, seq, size = HEADER.unpack(recv_exact(sock, HEADER.size))
    if magic != b"INAC" or not 0 < size <= MAX_JPEG:
        raise ValueError(f"Invalid TCP header: magic={magic!r}, size={size}")
    return seq, recv_exact(sock, size)


@dataclass(frozen=True)
class Frame:
    generation: int
    seq: int
    jpeg: bytearray
    received: float


class LatestReceiver(threading.Thread):
    """A single-slot mailbox: network reads never wait for MediaPipe."""
    def __init__(self, ip, port, timeout, retry):
        super().__init__(daemon=True)
        self.ip, self.port = ip, port
        self.timeout, self.retry = timeout, retry
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.connected = False
        self.generation = 0
        self.latest = None
        self.rx = self.wire_skipped = self.overwritten = self.reconnects = 0

    def snapshot(self):
        with self.lock:
            return (self.connected, self.generation, self.rx,
                    self.wire_skipped, self.overwritten, self.reconnects)

    def take(self):
        with self.lock:
            frame = self.latest
            self.latest = None
            return frame

    def stop(self):
        self.stop_event.set()

    def run(self):
        while not self.stop_event.is_set():
            print(f"[TCP] Connecting to {self.ip}:{self.port} ...", flush=True)
            try:
                with socket.create_connection((self.ip, self.port),
                                              timeout=self.timeout) as sock:
                    sock.settimeout(self.timeout)
                    with self.lock:
                        self.generation += 1
                        if self.generation > 1:
                            self.reconnects += 1
                        self.latest = None
                        self.connected = True
                        generation = self.generation
                    print("[TCP] Connected.", flush=True)
                    last_seq = None
                    while not self.stop_event.is_set():
                        seq, jpeg = read_frame(sock)
                        received = time.monotonic()
                        with self.lock:
                            if last_seq is not None:
                                gap = (seq - last_seq - 1) & 0xFFFFFFFF
                                if gap < 0x80000000:
                                    self.wire_skipped += gap
                            last_seq = seq
                            if self.latest is not None:
                                self.overwritten += 1
                            self.latest = Frame(generation, seq, jpeg, received)
                            self.rx += 1
            except (OSError, ValueError) as exc:
                if not self.stop_event.is_set():
                    print(f"[TCP] Disconnected: {exc}; retrying.", flush=True)
            finally:
                with self.lock:
                    self.connected = False
                    self.latest = None
            self.stop_event.wait(self.retry)


def palm_measure(landmarks, width, height):
    """Palm center and apparent size, normalized by image width."""
    if len(landmarks) != 21 or width <= 0 or height <= 0:
        return None
    palm = [landmarks[i] for i in (0, 5, 9, 13, 17)]
    if any(not (math.isfinite(p.x) and math.isfinite(p.y)
                and 0 <= p.x <= 1 and 0 <= p.y <= 1) for p in palm):
        return None
    cx = sum(p.x for p in palm) / len(palm)
    cy = sum(p.y for p in palm) / len(palm)
    aspect = height / width
    def span(a, b):
        return math.hypot(a.x - b.x, (a.y - b.y) * aspect)
    size = (span(landmarks[0], landmarks[9]) +
            span(landmarks[5], landmarks[17])) / 2
    return (cx, cy, size) if size >= 0.02 else None


class Follower:
    """Pure simulated controller; a tracking fault always disarms it."""
    def __init__(self, invert_turn=False):
        self.invert_turn = invert_turn
        self.armed = False
        self.command = "STOP"
        self.reason = "CALIBRATE (C)"
        self.reference = None
        self.x = self.y = self.size = None
        self.samples = deque(maxlen=5)
        self.generation = None

    @property
    def ratio(self):
        return self.size / self.reference if self.size is not None and self.reference else None

    def disarm(self, reason):
        self.armed = False
        self.command = "STOP"
        self.reason = reason

    def invalidate(self, reason):
        self.disarm(reason)
        self.x = self.y = self.size = None
        self.samples.clear()

    def observe(self, measurement, generation):
        if generation != self.generation:
            self.invalidate("NEW CONNECTION - A TO ARM")
            self.generation = generation
        if measurement is None:
            self.invalidate("NO VALID HAND")
            return
        x, y, size = measurement
        self.samples.append((x, size))
        if self.x is None:
            self.x, self.y, self.size = x, y, size
        else:
            alpha = 0.35
            self.x = alpha * x + (1-alpha) * self.x
            self.y = alpha * y + (1-alpha) * self.y
            self.size = alpha * size + (1-alpha) * self.size
        if not self.armed:
            self.command = "STOP"
            self.reason = "PRESS A TO ARM" if self.reference else "CALIBRATE (C)"
            return
        self._decide()

    def calibrate(self):
        self.disarm("CALIBRATION")
        if len(self.samples) < 5 or self.x is None:
            self.reason = "HOLD HAND STEADY IN CENTER"
            return False
        sizes = [s for _, s in self.samples]
        median = statistics.median(sizes)
        if any(abs(x-.5) > .10 for x, _ in self.samples) or max(sizes)-min(sizes) > median*.20:
            self.reason = "CENTER HAND AND HOLD STEADY"
            return False
        self.reference = median
        self.reason = "CALIBRATED - PRESS A"
        return True

    def arm(self):
        self.disarm("CENTER HAND AT CALIBRATED DISTANCE")
        if self.reference is None:
            self.reason = "CALIBRATE (C) FIRST"
            return False
        if (len(self.samples) < 5 or self.x is None or self.ratio is None or
                not .45 <= self.x <= .55 or not .90 <= self.ratio <= 1.10 or
                any(not .40 <= x <= .60 or not .85 <= s/self.reference <= 1.15
                    for x, s in self.samples)):
            return False
        self.armed = True
        self.reason = "ARMED"
        return True

    def _decide(self):
        error = self.x - .5
        # Hysteresis: an active turn exits at 0.06 rather than its 0.10 entry.
        raw_left = "RIGHT" if self.invert_turn else "LEFT"
        raw_right = "LEFT" if self.invert_turn else "RIGHT"
        if error < -.10 or (self.command == raw_left and error < -.06):
            self.command = raw_left
        elif error > .10 or (self.command == raw_right and error > .06):
            self.command = raw_right
        elif self.ratio < .82 or (self.command == "FORWARD" and self.ratio < .90):
            self.command = "FORWARD"
        elif self.ratio > 1.20 or (self.command == "BACKWARD" and self.ratio > 1.10):
            self.command = "BACKWARD"
        else:
            self.command = "STOP"


def draw_landmarks(cv2, frame, result, swap_handedness=False):
    h, w = frame.shape[:2]
    for i, landmarks in enumerate(result.hand_landmarks):
        pts = [(round(p.x * (w - 1)), round(p.y * (h - 1))) for p in landmarks]
        if len(pts) != 21:
            continue
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (40, 225, 100), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 4, (255, 220, 50), -1, cv2.LINE_AA)
        palm = [landmarks[j] for j in (0, 5, 9, 13, 17)]
        cx = sum(p.x for p in palm) / len(palm)
        cy = sum(p.y for p in palm) / len(palm)
        center = (round(cx * (w - 1)), round(cy * (h - 1)))
        cv2.circle(frame, center, 9, (0, 180, 255), 2, cv2.LINE_AA)
        label = "Hand"
        if i < len(result.handedness) and result.handedness[i]:
            cat = result.handedness[i][0]
            name = cat.category_name
            if swap_handedness:
                name = {"Left": "Right", "Right": "Left"}.get(name, name)
            label = f"{name} {cat.score:.2f}"
        x = max(8, min(w - 210, center[0] + 12))
        y = max(76, min(h - 35, center[1] - 10))
        cv2.putText(frame, f"{label} ({cx:.2f}, {cy:.2f})", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 220, 255), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ip", nargs="?", default="192.168.4.1")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--model", type=Path,
                        default=Path(__file__).with_name("hand_landmarker.task"))
    parser.add_argument("--seconds", type=float, default=0,
                        help="0 = run until Q/Esc")
    parser.add_argument("--stale-ms", type=float, default=350,
                        help="Discard old local receiver results (not end-to-end latency)")
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--retry", type=float, default=2.0)
    parser.add_argument("--swap-handedness", action="store_true",
                        help="Swap only the displayed Left/Right label")
    parser.add_argument("--invert-turn", action="store_true",
                        help="Invert simulated LEFT/RIGHT direction if camera mounting requires it")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model missing: {args.model}. Download hand_landmarker.task first.")
    if args.stale_ms <= 0 or args.timeout <= 0 or args.retry <= 0 or args.seconds < 0:
        parser.error("Timeout/stale/retry must be positive, seconds >= 0.")
    import cv2
    import numpy as np
    import mediapipe as mp

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model.resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    receiver = LatestReceiver(args.ip, args.port, args.timeout, args.retry)
    follower = Follower(args.invert_turn)
    last_report = None
    last_timestamp_ms = -1
    display = None
    displayed_at = -1.0
    displayed_generation = -1
    hands = 0
    processed = detected = bad = stale = 0
    ai_total = decode_total = 0.0
    rx_fps = ai_fps = 0.0
    interval_start = start = time.monotonic()
    last_snapshot = receiver.snapshot()
    stale_limit = args.stale_ms / 1000
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 640, 480)
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as vision:
            receiver.start()
            start = interval_start = time.monotonic()
            while True:
                now = time.monotonic()
                if args.seconds and now - start >= args.seconds:
                    break
                packet = receiver.take()
                if packet is not None:
                    if now - packet.received > stale_limit:
                        stale += 1
                        display = None
                    else:
                        t = time.perf_counter()
                        bgr = cv2.imdecode(np.frombuffer(packet.jpeg, np.uint8),
                                           cv2.IMREAD_COLOR)
                        decode_ms = (time.perf_counter() - t) * 1000
                        if bgr is None:
                            bad += 1
                            display = None
                        else:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                            timestamp_ms = max(last_timestamp_ms + 1,
                                               int(packet.received * 1000))
                            last_timestamp_ms = timestamp_ms
                            t = time.perf_counter()
                            result = vision.detect_for_video(image, timestamp_ms)
                            ai_ms = (time.perf_counter() - t) * 1000
                            processed += 1
                            decode_total += decode_ms
                            ai_total += ai_ms
                            connected, generation, *_ = receiver.snapshot()
                            if (not connected or generation != packet.generation or
                                    time.monotonic() - packet.received > stale_limit):
                                stale += 1
                                display = None
                            else:
                                display = cv2.resize(bgr, (640, 480))
                                hands = len(result.hand_landmarks)
                                detected += int(hands > 0)
                                draw_landmarks(cv2, display, result, args.swap_handedness)
                                measurement = (palm_measure(result.hand_landmarks[0],
                                                bgr.shape[1], bgr.shape[0])
                                                if hands == 1 else None)
                                follower.observe(measurement, packet.generation)
                                displayed_at = packet.received
                                displayed_generation = packet.generation

                now = time.monotonic()
                snapshot = receiver.snapshot()
                connected, generation, rx, gaps, overwritten, reconnects = snapshot
                if now - interval_start >= 5:
                    elapsed = now - interval_start
                    rx_fps = (rx - last_snapshot[2]) / elapsed
                    ai_fps = processed / elapsed
                    avg_ai = ai_total / processed if processed else 0
                    avg_decode = decode_total / processed if processed else 0
                    print(f"[VISION] RX={rx_fps:.2f} FPS | AI={ai_fps:.2f} FPS"
                          f" | frames={processed} | hand_frames={detected}"
                          f" | ESP_skipped={gaps - last_snapshot[3]}"
                          f" | local_overwrite={overwritten - last_snapshot[4]}"
                          f" | stale={stale} | decode_failures={bad}"
                          f" | decode_avg={avg_decode:.2f} ms | AI_avg={avg_ai:.2f} ms"
                          f" | reconnects={reconnects}", flush=True)
                    last_snapshot = snapshot
                    interval_start = now
                    processed = detected = bad = stale = 0
                    ai_total = decode_total = 0.0

                valid = (connected and display is not None and
                         generation == displayed_generation and
                         now - displayed_at <= stale_limit)
                if valid:
                    canvas = display.copy()
                    status = "HAND DETECTED" if hands else "NO HAND"
                    color = (40, 230, 90) if hands else (0, 190, 255)
                else:
                    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
                    status = "WAITING / STALE FRAME" if connected else "RECONNECTING"
                    color = (0, 0, 255)
                    follower.invalidate("STALE FRAME" if connected else "CONNECTION LOST")
                if valid:
                    # Dead-zone boundaries are the true horizontal command thresholds.
                    for x in (256, 384):
                        cv2.line(canvas, (x, 65), (x, 410), (0, 210, 255), 1)
                    cv2.line(canvas, (320, 65), (320, 410), (160, 160, 160), 1)
                report = (follower.armed, follower.command)
                if report != last_report:
                    print(f"[SIM] {'ARMED' if follower.armed else 'DISARMED'} "
                          f"| command={follower.command} | {follower.reason}", flush=True)
                    last_report = report
                cv2.rectangle(canvas, (0, 0), (640, 62), (21, 27, 36), -1)
                cv2.putText(canvas, status, (12, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.67, color, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"RX {rx_fps:.1f} FPS | AI {ai_fps:.1f} FPS | SIMULATION ONLY",
                            (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (230, 230, 230), 1, cv2.LINE_AA)
                cv2.rectangle(canvas, (0, 410), (640, 480), (21, 27, 36), -1)
                armed_text = "ARMED" if follower.armed else "DISARMED"
                command_color = (50, 230, 90) if follower.armed else (0, 170, 255)
                cv2.putText(canvas, f"{armed_text} | {follower.command}", (12, 432),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, command_color, 2, cv2.LINE_AA)
                ratio = follower.ratio
                detail = f"x={follower.x:.2f} | size ratio={ratio:.2f}" if ratio is not None else follower.reason
                if not follower.armed:
                    detail = follower.reason
                cv2.putText(canvas, detail, (12, 453), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (230, 230, 230), 1, cv2.LINE_AA)
                cv2.putText(canvas, "C: Calibrate | A: Arm | Space: Stop | Q: Quit",
                            (12, 472), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (170, 180, 190), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(5) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == 32:
                    follower.disarm("MANUAL STOP")
                elif key in (ord("c"), ord("C"), ord("a"), ord("A")):
                    # Re-check freshness after GUI poll, not just before rendering.
                    live, gen, *_ = receiver.snapshot()
                    fresh = (live and display is not None and gen == displayed_generation
                             and time.monotonic() - displayed_at <= stale_limit
                             and follower.x is not None)
                    if not fresh:
                        follower.invalidate("NO FRESH HAND")
                    elif key in (ord("c"), ord("C")):
                        follower.calibrate()
                        print(f"[SIM] {follower.reason}", flush=True)
                    else:
                        follower.arm()
                        print(f"[SIM] {follower.reason}", flush=True)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if packet is None:
                    time.sleep(0.005)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        follower.disarm("PROGRAM CLOSED")
        print("[SIM] STOP - program closed", flush=True)
        receiver.stop()
        if receiver.is_alive():
            receiver.join(args.timeout + 0.5)
        cv2.destroyAllWindows()
        _, _, rx, gaps, overwritten, reconnects = receiver.snapshot()
        print(f"[TOTAL] RX={rx}, ESP_skipped={gaps}, local_overwrite={overwritten}, "
              f"reconnects={reconnects}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
