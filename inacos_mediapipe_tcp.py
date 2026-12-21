"""INACOS hand tracking (TCP V2). Vision only; no motor or MQTT commands."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import socket
import struct
import threading
import time

HEADER = struct.Struct("!4sII")
MAX_JPEG = 64 * 1024
WINDOW = "INACOS | ESP32 Hand Tracking"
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


def draw_landmarks(cv2, frame, result):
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
            label = f"{cat.category_name} {cat.score:.2f}"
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
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--retry", type=float, default=1.0)
    parser.add_argument("--hands", type=int, choices=(1, 2), default=1)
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
        num_hands=args.hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    receiver = LatestReceiver(args.ip, args.port, args.timeout, args.retry)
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
                                draw_landmarks(cv2, display, result)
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
                cv2.rectangle(canvas, (0, 0), (640, 62), (21, 27, 36), -1)
                cv2.putText(canvas, status, (12, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.67, color, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"RX {rx_fps:.1f} FPS | AI {ai_fps:.1f} FPS | VISION ONLY",
                            (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (230, 230, 230), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, canvas)
                if cv2.waitKey(5) & 0xFF in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if packet is None:
                    time.sleep(0.005)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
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
