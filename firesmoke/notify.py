"""
Optional alert delivery when an alarm switches ON.

Telegram: create a bot with @BotFather, send it any message, then set
    FIRESMOKE_TELEGRAM_TOKEN   = 123456:ABC...           (from BotFather)
    FIRESMOKE_TELEGRAM_CHAT_ID = your chat id            (see README)
Webhook: set FIRESMOKE_WEBHOOK_URL to any URL that accepts a JSON POST
(your own server, Zapier/Make/IFTTT, Discord or Slack incoming webhooks via a relay...).

Alerts are sent from a background thread so a slow network never freezes the video,
and each class has a cooldown so one fire does not send hundreds of messages.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

from .alarm import AlarmEvent


class Notifier:
    def __init__(self, telegram_token: str | None = None, telegram_chat_id: str | None = None,
                 webhook_url: str | None = None, cooldown_s: float = 60.0, console: bool = True) -> None:
        self.telegram_token = telegram_token
        self.telegram_chat_id = telegram_chat_id
        self.webhook_url = webhook_url
        self.cooldown_s = cooldown_s
        self.console = console
        self._last: dict[str, float] = {}

    @classmethod
    def from_env(cls, cooldown_s: float = 60.0) -> "Notifier":
        return cls(os.getenv("FIRESMOKE_TELEGRAM_TOKEN"), os.getenv("FIRESMOKE_TELEGRAM_CHAT_ID"),
                   os.getenv("FIRESMOKE_WEBHOOK_URL"), cooldown_s)

    @property
    def remote_enabled(self) -> bool:
        return bool((self.telegram_token and self.telegram_chat_id) or self.webhook_url)

    def alarm(self, event: AlarmEvent, source: str, snapshot: str | Path | None = None) -> None:
        if event.kind != "ALARM_ON":
            return
        now = time.monotonic()
        if now - self._last.get(event.label, -1e9) < self.cooldown_s:
            return
        self._last[event.label] = now
        when = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        text = (f"{event.label.upper()} ALARM\nSource: {source}\nTime: {when}\n"
                f"Video time: {event.time_s:.1f}s\nConfidence: {event.confidence:.2f}")
        if self.console:
            print(f"\a[ALERT] {text.replace(chr(10), ' | ')}")
        if self.remote_enabled:
            payload = {"type": "fire_smoke_alarm", "label": event.label, "time": when,
                       "video_time_s": round(event.time_s, 2), "confidence": round(event.confidence, 3),
                       "source": source, "snapshot": str(snapshot) if snapshot else None}
            threading.Thread(target=self._send, args=(text, payload, snapshot), daemon=True).start()

    def _send(self, text: str, payload: dict, snapshot: str | Path | None) -> None:
        import requests

        if self.telegram_token and self.telegram_chat_id:
            base = f"https://api.telegram.org/bot{self.telegram_token}"
            try:
                if snapshot and Path(snapshot).exists():
                    with open(snapshot, "rb") as f:
                        r = requests.post(f"{base}/sendPhoto", data={"chat_id": self.telegram_chat_id,
                                          "caption": text}, files={"photo": f}, timeout=15)
                else:
                    r = requests.post(f"{base}/sendMessage", data={"chat_id": self.telegram_chat_id,
                                      "text": text}, timeout=15)
                if not r.ok:
                    print(f"[notify] Telegram error {r.status_code}: {r.text[:200]}")
            except Exception as e:  # never let alerts crash detection
                print(f"[notify] Telegram failed: {e}")
        if self.webhook_url:
            try:
                r = requests.post(self.webhook_url, data=json.dumps(payload),
                                  headers={"Content-Type": "application/json"}, timeout=15)
                if not r.ok:
                    print(f"[notify] webhook error {r.status_code}: {r.text[:200]}")
            except Exception as e:
                print(f"[notify] webhook failed: {e}")
