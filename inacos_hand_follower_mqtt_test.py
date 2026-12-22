"""INACOS MQTT dry run: real vision, simulated wheel requests, no motor output."""
import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
import socket
import struct
import threading
import time

HEADER = struct.Struct("!4sII")
MAX_JPEG = 64 * 1024
WINDOW = "INACOS | MQTT Dry Run"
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
    """Image-space palm center; no distance/size calibration required."""
    if len(landmarks) != 21 or width <= 0 or height <= 0:
        return None
    palm = [landmarks[i] for i in (0, 5, 9, 13, 17)]
    # Modest landmark overshoot at an image edge is normal.
    if any(not (math.isfinite(p.x) and math.isfinite(p.y)
                and -.10 <= p.x <= 1.10 and -.10 <= p.y <= 1.10) for p in palm):
        return None
    cx = sum(p.x for p in palm) / len(palm)
    cy = sum(p.y for p in palm) / len(palm)
    return (cx, cy) if 0 <= cx <= 1 and 0 <= cy <= 1 else None


class Follower:
    """Three-zone simulation. A visual loss pauses but does not disarm.
    Manual stop and a TCP session change always require explicit re-arm.
    """
    def __init__(self, invert_turn=False, confirm_frames=2,
                 base_speed=.35, turn_alpha=.40):
        self.invert_turn = invert_turn
        self.confirm_frames = confirm_frames
        if not (0 < base_speed <= 1 and 0 < turn_alpha <= 1):
            raise ValueError("base_speed and turn_alpha must be in (0,1]")
        self.base_speed = base_speed
        self.turn_alpha = turn_alpha
        self.left_speed = self.right_speed = self.turn_strength = 0.0
        self.armed = False
        self._zero_motion()
        self.reason = "PRESS A TO ENABLE"
        self.x = self.y = None
        self.good = 0
        self.generation = None
        self.reacquired = 0
        self.waiting_reacquire = False

    def _zero_motion(self):
        self.command = "STOP"
        self.left_speed = self.right_speed = self.turn_strength = 0.0

    def disarm(self, reason):
        self.armed = False
        self._zero_motion()
        self.reason = reason
        self.waiting_reacquire = False
        self.x = self.y = None
        self.good = 0

    def invalidate(self, reason):
        self.disarm(reason)

    def hand_lost(self, reason="NO VALID HAND"):
        if self.armed:
            self.waiting_reacquire = True
        self._zero_motion()
        self.x = self.y = None
        self.good = 0
        self.reason = reason if self.armed else "PRESS A TO ENABLE"

    def observe(self, measurement, generation):
        if generation != self.generation:
            self.disarm("NEW CONNECTION - A TO ENABLE")
            self.generation = generation
        if measurement is None:
            self.hand_lost()
            return
        self.x, self.y = measurement
        self.good = min(self.good + 1, self.confirm_frames)
        if not self.armed:
            self._zero_motion()
            self.reason = "PRESS A TO ENABLE"
        elif self.good < self.confirm_frames:
            self._zero_motion()
            self.reason = f"REACQUIRING {self.good}/{self.confirm_frames}"
        else:
            if self.waiting_reacquire:
                self.reacquired += 1
                self.waiting_reacquire = False
            self.reason = "AUTO TRACKING"
            self._decide()

    def arm(self):
        if self.x is None or self.good < self.confirm_frames:
            self._zero_motion()
            self.reason = "SHOW A STABLE HAND FIRST"
            return False
        self.armed = True
        self.reason = "AUTO TRACKING"
        self.waiting_reacquire = False
        self._decide()
        return True

    def _decide(self):
        # Keep the three strict zones; smoothly vary turn strength within a side.
        # Speeds are normalized simulation values, not measured RPM or PWM.
        if self.x < .40:
            direction = "RIGHT" if self.invert_turn else "LEFT"
            target = min(1.0, max(0.0, (.40 - self.x) / .40))
        elif self.x > .60:
            direction = "LEFT" if self.invert_turn else "RIGHT"
            target = min(1.0, max(0.0, (self.x - .60) / .40))
        else:
            # No residual steering in center; both wheels immediately equal.
            self.command = "FORWARD"
            self.turn_strength = 0.0
            self.left_speed = self.right_speed = self.base_speed
            return

        previous = self.turn_strength if self.command == direction else 0.0
        self.turn_strength = previous + self.turn_alpha * (target - previous)
        self.command = direction
        inner = self.base_speed * (1.0 - self.turn_strength)
        if direction == "LEFT":
            self.left_speed, self.right_speed = inner, self.base_speed
        else:
            self.left_speed, self.right_speed = self.base_speed, inner



CONTROL_TOPIC = "inacos/test/control/movement"
VISION_TOPIC = "inacos/test/telemetry/vision"


def stop_payload():
    return {"mode": "simulation", "command": "STOP", "left_speed": 0,
            "right_speed": 0, "armed": False}


def motion_payload(follower, valid):
    if not valid or not follower.armed or follower.command == "STOP":
        return stop_payload()
    return {"mode": "simulation", "command": follower.command,
            "left_speed": round(100*follower.left_speed),
            "right_speed": round(100*follower.right_speed), "armed": True}


class MqttPublisher(threading.Thread):
    """Independent rate-limited sender. Only latest state is stored here."""
    def __init__(self, host, port, stale_limit):
        super().__init__(daemon=True)
        self.host, self.port = host, port
        self.stale_limit = stale_limit
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.online = False
        self.epoch = 0
        self.latest = None

    def status(self):
        with self.lock:
            return self.online, self.epoch

    def update(self, epoch, frame_time, control, telemetry):
        with self.lock:
            if self.online and self.epoch == epoch:
                self.latest = (frame_time, control, telemetry)

    def select(self, now):
        with self.lock:
            if not self.online:
                return None
            if self.latest is None:
                return stop_payload(), {"mode": "simulation", "vision_online": False}
            frame_time, control, telemetry = self.latest
            if now-frame_time > self.stale_limit:
                return stop_payload(), {**telemetry, "vision_online": False,
                                        "hand_detected": False, "command": "STOP",
                                        "left_speed": 0, "right_speed": 0, "armed": False}
            return control, telemetry

    def close(self):
        self.stop_event.set()
        if self.is_alive():
            self.join(2)

    def run(self):
        import paho.mqtt.client as mqtt
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                             client_id="inacos-vision-test",
                             clean_session=True, protocol=mqtt.MQTTv311)
        client.will_set(CONTROL_TOPIC, json.dumps(stop_payload()),
                        qos=0, retain=False)
        client.reconnect_delay_set(min_delay=1, max_delay=5)

        def on_connect(c, userdata, flags, reason_code, properties):
            with self.lock:
                self.online = not reason_code.is_failure
                if self.online:
                    self.epoch += 1
                self.latest = None
            print(f"[MQTT] connect: {reason_code}", flush=True)

        def on_disconnect(c, userdata, flags, reason_code, properties):
            with self.lock:
                self.online = False
                self.latest = None
            print(f"[MQTT] disconnect: {reason_code}", flush=True)

        client.on_connect = on_connect
        client.on_disconnect = on_disconnect
        seq = 0
        next_telemetry = 0.0
        try:
            client.connect_async(self.host, self.port, keepalive=10)
            client.loop_start()
            while not self.stop_event.is_set():
                start = time.monotonic()
                selected = self.select(start)
                if selected is not None:
                    control, telemetry = selected
                    seq += 1
                    # QoS 0, non-retained, no deliberate replay of motion.
                    client.publish(CONTROL_TOPIC, json.dumps({**control, "seq":seq},
                                   separators=(",",":")), qos=0, retain=False)
                    if start >= next_telemetry:
                        next_telemetry = start + .5
                        client.publish(VISION_TOPIC, json.dumps(telemetry,
                                       separators=(",",":")), qos=0, retain=False)
                self.stop_event.wait(max(0, .10-(time.monotonic()-start)))
        except Exception as exc:
            print(f"[MQTT] worker error: {exc}", flush=True)
        finally:
            if client.is_connected():
                try:
                    client.publish(CONTROL_TOPIC, json.dumps(stop_payload()),
                                   qos=0, retain=False).wait_for_publish(timeout=.3)
                except (RuntimeError, ValueError):
                    pass
            client.disconnect()
            client.loop_stop()
            with self.lock:
                self.online = False
                self.latest = None


def draw_landmarks(cv2, frame, result, swap_handedness=False):
    h, w = frame.shape[:2]
    for i, landmarks in enumerate(result.hand_landmarks):
        if len(landmarks) != 21 or any(not (math.isfinite(p.x) and math.isfinite(p.y)) for p in landmarks):
            continue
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
    parser.add_argument("--detect-confidence", type=float, default=.40)
    parser.add_argument("--presence-confidence", type=float, default=.45)
    parser.add_argument("--confirm-frames", type=int, default=2,
                        help="Consecutive valid detections required before auto-resume")
    parser.add_argument("--base-speed", type=float, default=.35,
                        help="Normalized simulated cruising speed, 0-1")
    parser.add_argument("--turn-alpha", type=float, default=.40,
                        help="EMA smoothing factor for turn strength, 0-1")
    parser.add_argument("--broker", default="192.168.4.2",
                        help="Laptop IP on the ESP32 SoftAP network")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    args = parser.parse_args()
    if not (0 < args.base_speed <= 1 and 0 < args.turn_alpha <= 1):
        parser.error("base-speed and turn-alpha must be in (0,1].")
    if not (0 < args.detect_confidence <= 1 and 0 < args.presence_confidence <= 1
            and 1 <= args.confirm_frames <= 10):
        parser.error("Confidence must be in (0,1]; confirm-frames must be 1-10.")
    if not args.model.is_file():
        parser.error(f"Model missing: {args.model}. Download hand_landmarker.task first.")
    if args.stale_ms <= 0 or args.timeout <= 0 or args.retry <= 0 or args.seconds < 0:
        parser.error("Timeout/stale/retry must be positive, seconds >= 0.")
    import cv2
    import numpy as np
    import mediapipe as mp
    import paho.mqtt.client  # Validate dependency before starting the worker.

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model.resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=args.detect_confidence,
        min_hand_presence_confidence=args.presence_confidence,
        min_tracking_confidence=0.5,
    )
    receiver = LatestReceiver(args.ip, args.port, args.timeout, args.retry)
    follower = Follower(args.invert_turn, args.confirm_frames,
                        args.base_speed, args.turn_alpha)
    mqtt_out = MqttPublisher(args.broker, args.mqtt_port, args.stale_ms/1000)
    mqtt_epoch = 0
    last_report = None
    last_speed_report = 0.0
    last_speed_pair = None
    last_timestamp_ms = -1
    display = None
    displayed_at = -1.0
    displayed_generation = -1
    hands = 0
    processed = detected = bad = stale = invalid_geometry = 0
    ai_total = decode_total = 0.0
    rx_fps = ai_fps = 0.0
    measured_ai = None
    have_metrics = False
    interval_start = start = time.monotonic()
    last_snapshot = receiver.snapshot()
    stale_limit = args.stale_ms / 1000
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 640, 480)
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as vision:
            receiver.start()
            mqtt_out.start()
            start = interval_start = time.monotonic()
            while True:
                now = time.monotonic()
                if args.seconds and now - start >= args.seconds:
                    break
                broker_online, epoch = mqtt_out.status()
                if not broker_online or epoch != mqtt_epoch:
                    follower.invalidate("MQTT NOT READY - A TO ENABLE")
                    mqtt_epoch = epoch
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
                            detected += int(bool(result.hand_landmarks))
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
                                draw_landmarks(cv2, display, result, args.swap_handedness)
                                measurement = (palm_measure(result.hand_landmarks[0],
                                                bgr.shape[1], bgr.shape[0])
                                                if hands == 1 else None)
                                invalid_geometry += int(hands > 0 and measurement is None)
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
                    measured_ai = avg_ai if processed else None
                    have_metrics = True
                    print(f"[VISION] RX={rx_fps:.2f} FPS | AI={ai_fps:.2f} FPS"
                          f" | frames={processed} | hand_frames={detected}"
                          f" | no_hand={processed - detected} | invalid_geometry={invalid_geometry}"
                          f" | reacquired={follower.reacquired}"
                          f" | ESP_skipped={gaps - last_snapshot[3]}"
                          f" | local_overwrite={overwritten - last_snapshot[4]}"
                          f" | stale={stale} | decode_failures={bad}"
                          f" | decode_avg={avg_decode:.2f} ms | AI_avg={avg_ai:.2f} ms"
                          f" | reconnects={reconnects}", flush=True)
                    last_snapshot = snapshot
                    interval_start = now
                    processed = detected = bad = stale = invalid_geometry = 0
                    ai_total = decode_total = 0.0

                valid = (connected and display is not None and
                         generation == displayed_generation and
                         now - displayed_at <= stale_limit)
                if valid:
                    canvas = display.copy()
                    status = "HAND DETECTED" if follower.x is not None else "NO VALID HAND"
                    color = (40, 230, 90) if follower.x is not None else (0, 190, 255)
                else:
                    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
                    status = "WAITING / STALE FRAME" if connected else "RECONNECTING"
                    color = (0, 0, 255)
                    if not connected or generation != follower.generation:
                        follower.invalidate("CONNECTION LOST - A TO ENABLE")
                    else:
                        # On a temporary unusable local frame, stop and reacquire.
                        follower.hand_lost("WAITING FOR FRESH FRAME")
                # Network publisher only sees the latest valid frame state.
                broker_online, epoch = mqtt_out.status()
                if not broker_online or epoch != mqtt_epoch:
                    follower.invalidate("MQTT NOT READY - A TO ENABLE")
                    mqtt_epoch = epoch
                control = motion_payload(follower, valid and broker_online)
                telemetry = {**control, "vision_online": valid,
                             "hand_detected": bool(valid and follower.x is not None),
                             "rx_fps": round(rx_fps,2) if have_metrics else None,
                             "ai_fps": round(ai_fps,2) if have_metrics else None,
                             "inference_ms": round(measured_ai,2) if measured_ai is not None else None,
                             "turn_strength": round(follower.turn_strength*100)}
                mqtt_out.update(epoch, displayed_at, control, telemetry)
                if valid:
                    # Strict LEFT / FORWARD / RIGHT zones.
                    for x in (256, 384):
                        cv2.line(canvas, (x, 65), (x, 410), (0, 210, 255), 1)
                    zone_names = ("RIGHT", "FORWARD", "LEFT") if args.invert_turn else ("LEFT", "FORWARD", "RIGHT")
                    for pos, name in zip((94, 276, 500), zone_names):
                        cv2.putText(canvas, name, (pos, 87), cv2.FONT_HERSHEY_SIMPLEX,
                                    .55, (0, 230, 255), 1, cv2.LINE_AA)
                report = (follower.armed, follower.command)
                speed_pair = (round(follower.left_speed * 100), round(follower.right_speed * 100))
                # STOP and direction transitions report immediately; speed changes at <=5 Hz.
                if report != last_report or (
                    speed_pair != last_speed_pair and now - last_speed_report >= .20
                ):
                    print(f"[SIM] {'ARMED' if follower.armed else 'DISARMED'} "
                          f"| command={follower.command} | left={speed_pair[0]}%"
                          f" | right={speed_pair[1]}% | turn={follower.turn_strength*100:.0f}%"
                          f" | {follower.reason}", flush=True)
                    last_report = report
                    last_speed_pair = speed_pair
                    last_speed_report = now
                cv2.rectangle(canvas, (0, 0), (640, 62), (21, 27, 36), -1)
                cv2.putText(canvas, status, (12, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.67, color, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"RX {rx_fps:.1f} | AI {ai_fps:.1f} | MQTT {'ON' if broker_online else 'OFF'} | TEST ONLY",
                            (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (230, 230, 230), 1, cv2.LINE_AA)
                cv2.rectangle(canvas, (0, 410), (640, 480), (21, 27, 36), -1)
                armed_text = ("ACTIVE" if follower.command != "STOP" else "AUTO WAIT") if follower.armed else "DISARMED"
                command_color = (50, 230, 90) if follower.command != "STOP" else (0, 170, 255)
                cv2.putText(canvas, f"{armed_text} | {follower.command}", (12, 432),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, command_color, 2, cv2.LINE_AA)
                detail = (f"x={follower.x:.2f} | L {follower.left_speed*100:.0f}% | "
                          f"R {follower.right_speed*100:.0f}% | turn {follower.turn_strength*100:.0f}%"
                          if follower.command != "STOP" and follower.x is not None
                          else f"L 0% | R 0% | {follower.reason}")
                cv2.putText(canvas, detail, (12, 453), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (230, 230, 230), 1, cv2.LINE_AA)
                cv2.putText(canvas, "A: Enable once | Space: Stop | Q: Quit",
                            (12, 472), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (170, 180, 190), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(5) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == 32:
                    follower.disarm("MANUAL STOP")
                elif key in (ord("a"), ord("A")):
                    # Re-check freshness after GUI poll, not just before rendering.
                    live, gen, *_ = receiver.snapshot()
                    mq_live, mq_epoch = mqtt_out.status()
                    fresh = (live and display is not None and gen == displayed_generation
                             and time.monotonic() - displayed_at <= stale_limit
                             and follower.x is not None and mq_live and mq_epoch == mqtt_epoch)
                    if not fresh:
                        follower.invalidate("NO FRESH HAND")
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
        print("[SIM] STOP | left=0% | right=0% | program closed", flush=True)
        mqtt_out.close()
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
