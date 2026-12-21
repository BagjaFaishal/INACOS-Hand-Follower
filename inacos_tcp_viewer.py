"""INACOS direct TCP viewer/benchmark. Run with ESP32 IP, not laptop IP."""
import argparse
import socket
import struct
import time

HEADER = struct.Struct("!4sII")
MAX_JPEG = 64 * 1024


def recv_exact(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    offset = 0
    while offset < size:
        n = sock.recv_into(view[offset:])
        if not n:
            raise ConnectionError("ESP32 closed connection")
        offset += n
    return data


def read_frame(sock):
    magic, seq, length = HEADER.unpack(recv_exact(sock, HEADER.size))
    if magic != b"INAC" or not 0 < length <= MAX_JPEG:
        raise ValueError(f"Invalid frame header: {magic!r}, size={length}")
    return seq, recv_exact(sock, length)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ip", help="ESP32 IP from serial monitor")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--no-display", action="store_true",
                        help="Measure TCP receive only, without OpenCV decode")
    parser.add_argument("--seconds", type=float, default=0,
                        help="Stop after N seconds (0 = unlimited)")
    args = parser.parse_args()
    if not args.no_display:
        import cv2
        import numpy as np

    print(f"Connecting to {args.ip}:{args.port} ...")
    try:
        with socket.create_connection((args.ip, args.port), timeout=5) as sock:
            sock.settimeout(5)
            print("Connected. Q or Esc to quit viewer; Ctrl+C to stop.")
            start = session_start = time.perf_counter()
            frames = payload = skipped = decoded = bad = 0
            last_seq = None
            receive_sum = receive_max = decode_sum = 0.0
            fps = 0.0
            while True:
                t = time.perf_counter()
                seq, jpeg = read_frame(sock)
                receive_ms = (time.perf_counter() - t) * 1000
                receive_sum += receive_ms
                receive_max = max(receive_max, receive_ms)
                if last_seq is not None:
                    skipped += (seq - last_seq - 1) & 0xFFFFFFFF
                last_seq = seq
                frames += 1
                payload += len(jpeg)
                if not args.no_display:
                    dec_start = time.perf_counter()
                    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8),
                                         cv2.IMREAD_COLOR)
                    decode_sum += (time.perf_counter() - dec_start) * 1000
                    if frame is None:
                        bad += 1
                    else:
                        decoded += 1
                        cv2.putText(frame, f"TCP RX: {fps:.1f} FPS", (8, 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
                        cv2.imshow("INACOS Direct TCP", frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                now = time.perf_counter()
                elapsed = now - start
                if elapsed >= 5 or (args.seconds and now - session_start >= args.seconds):
                    fps = frames / elapsed
                    print(f"[RX] {fps:.2f} FPS | frames={frames} | "
                          f"skipped={skipped} | {payload / elapsed / 1024:.2f} KB/s | "
                          f"receive avg={receive_sum / frames:.2f} ms | "
                          f"receive max={receive_max:.2f} ms", end="")
                    if not args.no_display:
                        print(f" | decoded={decoded} | decode failures={bad} | "
                              f"decode avg={decode_sum / frames:.2f} ms", end="")
                    print(flush=True)
                    frames = payload = skipped = decoded = bad = 0
                    receive_sum = receive_max = decode_sum = 0.0
                    start = now
                if args.seconds and now - session_start >= args.seconds:
                    break
    except KeyboardInterrupt:
        print("\nStopped.")
    except (OSError, ValueError) as exc:
        print(f"Connection ended: {exc}. Run again to reconnect.")
        return 1
    finally:
        if not args.no_display:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
