"""
ESP32 Edge Scoring & Triage Serial Bridge
AI-Based Ovarian Tumor Classification System (BEC785)

Communicates with a bare ESP32 over USB Serial (JSON line protocol) to offload
tumor severity scoring (0 - 100), O-RADS triage mapping, and onboard LED risk signaling.
Falls back gracefully when no ESP32 board is connected.
"""

import json
import os
import threading
import time
from typing import Optional

try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    serial = None
    SERIAL_AVAILABLE = False


class ESP32Bridge:
    """Thread-safe USB Serial bridge to an ESP32 triage co-processor."""

    PORT_KEYWORDS = (
        "cp210",
        "ch340",
        "ch9102",
        "usbserial",
        "usbmodem",
        "wchusbserial",
        "uart",
        "esp32",
        "silicon labs",
    )

    def __init__(self, port: Optional[str] = None, baudrate: int = 115200, timeout: float = 1.5):
        self._lock = threading.Lock()
        self.baudrate = baudrate
        self.timeout = timeout
        self.port: Optional[str] = port or os.getenv("ESP32_PORT")
        self.ser = None
        self.last_error: Optional[str] = None
        self.last_triage: Optional[dict] = None

        if not SERIAL_AVAILABLE:
            self.last_error = "pyserial package not installed"
            return

        self.connect(self.port)

    def list_available_ports(self) -> list:
        """Lists all visible serial ports on the host machine."""
        if not SERIAL_AVAILABLE:
            return []
        ports = []
        for p in serial.tools.list_ports.comports():
            ports.append({
                "device": p.device,
                "description": p.description or "",
                "hwid": p.hwid or "",
            })
        return ports

    def _auto_detect_port(self) -> Optional[str]:
        """Finds the first USB-UART port likely belonging to an ESP32."""
        if not SERIAL_AVAILABLE:
            return None
        for p in serial.tools.list_ports.comports():
            text = f"{p.device} {p.description or ''} {p.hwid or ''}".lower()
            if any(kw in text for kw in self.PORT_KEYWORDS):
                return p.device
        return None

    def close(self) -> None:
        """Closes the active serial connection if open."""
        if self.ser is not None:
            try:
                if self.ser.is_open:
                    self.ser.close()
            except Exception:
                pass
            self.ser = None

    def connect(self, port: Optional[str] = None) -> bool:
        """Opens (or re-opens) the serial port connection to the ESP32."""
        with self._lock:
            self.close()
            if not SERIAL_AVAILABLE:
                self.last_error = "pyserial package not installed"
                return False

            target_port = port or self.port or self._auto_detect_port()
            if not target_port:
                self.port = None
                self.last_error = "No ESP32 USB serial port detected"
                return False

            try:
                ser = serial.Serial(
                    port=target_port,
                    baudrate=self.baudrate,
                    timeout=self.timeout,
                    dsrdtr=False,
                    rtscts=False,
                )
                # Clear any bootloader noise if opening the port triggered a reset
                time.sleep(0.25)
                ser.reset_input_buffer()
                self.ser = ser
                self.port = target_port
                self.last_error = None
                return True
            except Exception as e:
                self.port = target_port
                self.ser = None
                self.last_error = str(e)
                return False

    def _send_json_command(self, payload: dict) -> dict:
        """Sends one JSON line and reads back the first valid JSON response line."""
        if not SERIAL_AVAILABLE:
            return {"esp32_connected": False, "reason": "pyserial package not installed"}

        with self._lock:
            if self.ser is None or not self.ser.is_open:
                return {
                    "esp32_connected": False,
                    "reason": self.last_error or "ESP32 not connected",
                }

            try:
                msg = json.dumps(payload) + "\n"
                self.ser.reset_input_buffer()
                self.ser.write(msg.encode("utf-8"))
                self.ser.flush()

                # Read lines until we get valid JSON or timeout (skipping boot chatter)
                deadline = time.monotonic() + self.timeout
                while time.monotonic() < deadline:
                    raw = self.ser.readline().decode("utf-8", errors="ignore").strip()
                    if not raw:
                        continue
                    if raw.startswith("{") and raw.endswith("}"):
                        data = json.loads(raw)
                        data["esp32_connected"] = bool(data.get("esp32_ok", True))
                        data["port"] = self.port
                        data["transport"] = "usb_serial"
                        self.last_error = None
                        return data

                self.last_error = "ESP32 response timeout"
                return {"esp32_connected": False, "port": self.port, "reason": self.last_error}
            except Exception as e:
                self.last_error = str(e)
                self.close()
                return {"esp32_connected": False, "port": self.port, "reason": str(e)}

    def ping(self) -> dict:
        """Sends a ping command to verify live ESP32 firmware communication."""
        return self._send_json_command({"cmd": "ping"})

    def send_for_triage(self, class_probabilities: dict) -> dict:
        """
        Sends the 4 CNN class probabilities to the ESP32 for edge severity scoring
        and onboard LED risk signaling.
        """
        payload = {
            "benign": float(class_probabilities.get("benign", 0.0)),
            "early_stage": float(class_probabilities.get("early_stage", 0.0)),
            "moderate_stage": float(class_probabilities.get("moderate_stage", 0.0)),
            "extreme_stage": float(class_probabilities.get("extreme_stage", 0.0)),
        }
        result = self._send_json_command(payload)
        if result.get("esp32_connected"):
            self.last_triage = result
        return result

    def get_status(self, live_ping: bool = False) -> dict:
        """Returns current ESP32 connection status and optional live ping telemetry."""
        is_open = bool(self.ser is not None and self.ser.is_open)
        status = {
            "serial_library_available": SERIAL_AVAILABLE,
            "connected": is_open,
            "port": self.port,
            "baudrate": self.baudrate,
            "last_error": self.last_error,
            "last_triage": self.last_triage,
            "available_ports": self.list_available_ports(),
        }
        if live_ping and is_open:
            status["ping"] = self.ping()
            status["connected"] = bool(status["ping"].get("esp32_connected", False))
        return status
