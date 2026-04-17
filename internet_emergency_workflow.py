import html
import json
import shlex
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2

try:
    import serial
except ImportError:
    serial = None

try:
    from test_gps import parse_nmea
except ImportError:
    parse_nmea = None


def guess_local_ip():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def build_maps_url(gps_fix):
    if not gps_fix:
        return None
    lat = gps_fix.get("lat")
    lon = gps_fix.get("lon")
    if lat is None or lon is None:
        return None
    return f"https://maps.google.com/?q={lat:.6f},{lon:.6f}"


def read_gps_fix(port, baud, timeout):
    if serial is None or parse_nmea is None or not port:
        return None

    try:
        ser = serial.Serial(port, baud, timeout=1)
    except Exception:
        return None

    best_fix = None
    deadline = time.time() + max(1.0, timeout)
    with ser:
        while time.time() < deadline:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("ascii", errors="replace").strip()
            parsed = parse_nmea(line)
            if not parsed:
                continue
            if parsed["type"] == "RMC" and parsed.get("status") == "A":
                best_fix = {
                    "lat": parsed.get("lat"),
                    "lon": parsed.get("lon"),
                    "source": "RMC",
                    "satellites": None,
                }
                break
            if parsed["type"] == "GGA" and parsed.get("fix_quality") not in (None, "", "0"):
                best_fix = {
                    "lat": parsed.get("lat"),
                    "lon": parsed.get("lon"),
                    "source": "GGA",
                    "satellites": parsed.get("satellites"),
                }
                break
    return best_fix


class TelegramBotClient:
    def __init__(self, token):
        self.token = token.strip()
        self.base_url = f"https://api.telegram.org/bot{self.token}"

    def _request(self, method, payload):
        data = urllib.parse.urlencode(payload).encode("utf-8")
        request = urllib.request.Request(f"{self.base_url}/{method}", data=data)
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8")
        result = json.loads(body)
        if not result.get("ok"):
            raise RuntimeError(f"Telegram API {method} failed: {body}")
        return result["result"]

    def send_message(self, chat_id, text, reply_markup=None):
        payload = {
            "chat_id": str(chat_id),
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": "true",
        }
        if reply_markup is not None:
            payload["reply_markup"] = json.dumps(reply_markup)
        return self._request("sendMessage", payload)

    def answer_callback_query(self, callback_query_id, text):
        return self._request(
            "answerCallbackQuery",
            {
                "callback_query_id": callback_query_id,
                "text": text,
                "show_alert": "false",
            },
        )

    def get_updates(self, offset=None, timeout=10, allowed_updates=None):
        payload = {"timeout": int(timeout)}
        if offset is not None:
            payload["offset"] = int(offset)
        if allowed_updates is not None:
            payload["allowed_updates"] = json.dumps(list(allowed_updates))
        return self._request("getUpdates", payload)


class _LiveViewState:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.status_text = "Monitoring"
        self.detail_text = "No danger incident yet."

    def set_frame(self, frame, status_text=None, detail_text=None):
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        with self.lock:
            self.latest_jpeg = encoded.tobytes()
            if status_text is not None:
                self.status_text = status_text
            if detail_text is not None:
                self.detail_text = detail_text

    def snapshot(self):
        with self.lock:
            return self.latest_jpeg, self.status_text, self.detail_text


def _build_live_view_handler(state):
    class LiveViewHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/stream.mjpg"):
                self._serve_stream()
                return
            if self.path.startswith("/latest.jpg"):
                self._serve_latest()
                return
            self._serve_index()

        def log_message(self, format_, *args):
            return

        def _serve_index(self):
            _, status_text, detail_text = state.snapshot()
            body = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="3">
  <title>Emergency Live View</title>
  <style>
    body {{ font-family: sans-serif; background: #101820; color: #f3f7fa; margin: 24px; }}
    h1 {{ margin-bottom: 8px; }}
    p {{ margin-top: 0; opacity: 0.88; }}
    img {{ max-width: 100%; border: 2px solid #ff5c5c; border-radius: 10px; }}
    a {{ color: #8fd3ff; }}
  </style>
</head>
<body>
  <h1>Emergency Live View</h1>
  <p>Status: {html.escape(status_text)}</p>
  <p>Details: {html.escape(detail_text)}</p>
  <p><a href="/stream.mjpg">Open MJPEG stream</a></p>
  <img src="/latest.jpg?t={int(time.time())}" alt="Latest camera frame">
</body>
</html>"""
            payload = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _serve_latest(self):
            latest_jpeg, _, _ = state.snapshot()
            if latest_jpeg is None:
                self.send_error(503, "No frame available yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(latest_jpeg)))
            self.end_headers()
            self.wfile.write(latest_jpeg)

        def _serve_stream(self):
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    latest_jpeg, _, _ = state.snapshot()
                    if latest_jpeg is not None:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(latest_jpeg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(latest_jpeg)
                        self.wfile.write(b"\r\n")
                    time.sleep(0.25)
            except (BrokenPipeError, ConnectionResetError):
                return

    return LiveViewHandler


@dataclass
class Incident:
    incident_id: str
    created_at: float
    reason_summary: str
    stream_url: Optional[str] = None
    maps_url: Optional[str] = None
    gps_fix: Optional[dict] = None
    state: str = "pending"
    user_message_id: Optional[int] = None
    callback_source_chat: Optional[str] = None


class NoSimEmergencyWorkflow:
    def __init__(
        self,
        telegram_token,
        user_chat_id,
        guardian_chat_id=None,
        guardian_phone=None,
        guardian_call_command=None,
        ack_timeout_s=30.0,
        cooldown_s=90.0,
        stream_host="0.0.0.0",
        stream_port=8081,
        gps_port="/dev/ttyS0",
        gps_baud=9600,
        gps_timeout=4.0,
        subject_name="Protected user",
    ):
        self.enabled = bool(telegram_token and user_chat_id)
        self.guardian_chat_id = guardian_chat_id
        self.guardian_phone = guardian_phone
        self.guardian_call_command = guardian_call_command
        self.ack_timeout_s = max(5.0, float(ack_timeout_s))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.gps_port = gps_port
        self.gps_baud = int(gps_baud)
        self.gps_timeout = max(1.0, float(gps_timeout))
        self.subject_name = subject_name
        self.user_chat_id = user_chat_id

        self._state = _LiveViewState()
        self._server = None
        self._server_thread = None
        self._bot = TelegramBotClient(telegram_token) if self.enabled else None
        self._stop_event = threading.Event()
        self._poll_thread = None
        self._incident_thread = None
        self._update_offset = None
        self._last_incident_at = 0.0
        self._active_incident = None
        self._condition = threading.Condition()

        local_ip = guess_local_ip()
        self.stream_url = f"http://{local_ip}:{int(stream_port)}/"

        if self.enabled:
            handler = _build_live_view_handler(self._state)
            self._server = ThreadingHTTPServer((stream_host, int(stream_port)), handler)
            self._server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._server_thread.start()
            self._prime_update_offset()
            self._poll_thread = threading.Thread(target=self._poll_telegram_updates, daemon=True)
            self._poll_thread.start()

    def _prime_update_offset(self):
        if self._bot is None:
            return
        try:
            updates = self._bot.get_updates(timeout=0, allowed_updates=["callback_query"])
        except Exception:
            return
        if updates:
            self._update_offset = max(update["update_id"] for update in updates) + 1

    def _poll_telegram_updates(self):
        while not self._stop_event.is_set():
            try:
                updates = self._bot.get_updates(
                    offset=self._update_offset,
                    timeout=10,
                    allowed_updates=["callback_query"],
                )
            except Exception:
                time.sleep(2.0)
                continue

            for update in updates:
                self._update_offset = update["update_id"] + 1
                callback_query = update.get("callback_query")
                if callback_query:
                    self._handle_callback_query(callback_query)

    def _handle_callback_query(self, callback_query):
        data = callback_query.get("data", "")
        callback_id = callback_query.get("id")
        parts = data.split(":", 1)
        if len(parts) != 2:
            if callback_id:
                self._bot.answer_callback_query(callback_id, "Unknown response")
            return

        action, incident_id = parts
        with self._condition:
            incident = self._active_incident
            if incident is None or incident.incident_id != incident_id:
                if callback_id:
                    self._bot.answer_callback_query(callback_id, "This alert is no longer active")
                return

            if action == "safe":
                incident.state = "safe"
                if callback_id:
                    self._bot.answer_callback_query(callback_id, "Marked safe")
            elif action == "help":
                incident.state = "help"
                if callback_id:
                    self._bot.answer_callback_query(callback_id, "Help request received")
            else:
                if callback_id:
                    self._bot.answer_callback_query(callback_id, "Unknown response")
                return
            self._condition.notify_all()

    def update_frame(self, frame, status_text=None, detail_text=None):
        self._state.set_frame(frame, status_text=status_text, detail_text=detail_text)

    def trigger_alert(self, detections, frame):
        if not self.enabled or not detections:
            return False

        now = time.time()
        with self._condition:
            if self._active_incident is not None:
                self._state.set_frame(frame)
                return False
            if (now - self._last_incident_at) < self.cooldown_s:
                self._state.set_frame(frame)
                return False

            reason_summary = ", ".join(
                sorted(
                    {
                        detection.get("alert_reason") or detection.get("label") or "danger"
                        for detection in detections
                    }
                )
            )
            incident = Incident(
                incident_id=str(int(now)),
                created_at=now,
                reason_summary=reason_summary,
                stream_url=self.stream_url,
            )
            self._active_incident = incident
            self._last_incident_at = now

        self._state.set_frame(
            frame,
            status_text="Awaiting user response",
            detail_text=f"Danger detected: {reason_summary}",
        )

        self._incident_thread = threading.Thread(
            target=self._run_incident_workflow,
            args=(incident,),
            daemon=True,
        )
        self._incident_thread.start()
        return True

    def _run_incident_workflow(self, incident):
        incident.gps_fix = read_gps_fix(self.gps_port, self.gps_baud, self.gps_timeout)
        incident.maps_url = build_maps_url(incident.gps_fix)

        user_text = self._build_user_message(incident)
        keyboard = {
            "inline_keyboard": [
                [
                    {"text": "I am safe", "callback_data": f"safe:{incident.incident_id}"},
                    {"text": "Need help", "callback_data": f"help:{incident.incident_id}"},
                ]
            ]
        }
        try:
            response = self._bot.send_message(
                self._active_incident_message_chat_id(),
                user_text,
                reply_markup=keyboard,
            )
            incident.user_message_id = response.get("message_id")
        except Exception as exc:
            with self._condition:
                incident.state = "error"
                self._active_incident = None
                self._condition.notify_all()
            self._state.detail_text = f"Telegram send failed: {exc}"
            return

        deadline = time.time() + self.ack_timeout_s
        with self._condition:
            while incident.state == "pending" and time.time() < deadline:
                self._condition.wait(timeout=1.0)
            if incident.state == "pending":
                incident.state = "timeout"

        if incident.state == "safe":
            self._state.status_text = "User marked safe"
            self._state.detail_text = "Danger alert closed by the protected user."
        else:
            reason = "No response from the protected user" if incident.state == "timeout" else "Protected user requested help"
            self._escalate_to_guardian(incident, reason)
            self._state.status_text = "Guardian escalation sent"
            self._state.detail_text = reason

        with self._condition:
            self._active_incident = None
            self._condition.notify_all()

    def _active_incident_message_chat_id(self):
        return self.user_chat_id

    @property
    def user_chat_id(self):
        return getattr(self, "_user_chat_id", None)

    @user_chat_id.setter
    def user_chat_id(self, value):
        self._user_chat_id = value

    def _build_user_message(self, incident):
        lines = [
            f"<b>Danger detected for {html.escape(self.subject_name)}</b>",
            f"Reason: {html.escape(incident.reason_summary)}",
            f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        ]
        if incident.maps_url:
            lines.append(f"Location: {incident.maps_url}")
        else:
            lines.append("Location: GPS fix not available yet")
        lines.append(f"Live view: {incident.stream_url}")
        lines.append(f"Reply within {int(self.ack_timeout_s)} seconds.")
        return "\n".join(lines)

    def _build_guardian_message(self, incident, escalation_reason):
        lines = [
            f"<b>Emergency escalation for {html.escape(self.subject_name)}</b>",
            f"Escalation reason: {html.escape(escalation_reason)}",
            f"Original danger: {html.escape(incident.reason_summary)}",
        ]
        if incident.maps_url:
            lines.append(f"Location: {incident.maps_url}")
        else:
            lines.append("Location: GPS fix not available yet")
        lines.append(f"Live view: {incident.stream_url}")
        return "\n".join(lines)

    def _escalate_to_guardian(self, incident, escalation_reason):
        text = self._build_guardian_message(incident, escalation_reason)
        if self.guardian_chat_id:
            try:
                self._bot.send_message(self.guardian_chat_id, text)
            except Exception:
                pass
        if self.guardian_call_command and self.guardian_phone:
            self._run_guardian_call_command(incident, escalation_reason)

    def _run_guardian_call_command(self, incident, escalation_reason):
        substitutions = {
            "guardian_phone": self.guardian_phone,
            "reason": incident.reason_summary,
            "escalation_reason": escalation_reason,
            "stream_url": incident.stream_url or "",
            "maps_url": incident.maps_url or "",
            "subject_name": self.subject_name,
        }
        quoted = {key: shlex.quote(str(value)) if str(value) else "" for key, value in substitutions.items()}
        command = self.guardian_call_command.format(**quoted)
        try:
            subprocess.run(["/bin/bash", "-lc", command], check=False)
        except Exception:
            return

    def close(self):
        self._stop_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._server_thread is not None:
            self._server_thread.join(timeout=1.0)
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=1.0)
        if self._incident_thread is not None:
            self._incident_thread.join(timeout=1.0)
