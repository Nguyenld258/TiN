import hmac
import json
import os
import re
import sys
import tempfile
import unicodedata
import uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from imou_fetch import (  # noqa: E402
    API_BASE,
    APP_ID,
    APP_SECRET,
    CHANNEL_ID,
    DEVICE_ID,
    ZALO_API_BASE,
    ZALO_BOT_TOKEN,
    ZALO_CHAT_ID,
    ImouClient,
    _sanitize_error_text,
    download_image,
    now_camera,
)

SNAP_TRIGGERS = (
    "xem anh",
    "chup anh",
    "gui anh",
    "xin anh",
    "xem hinh",
    "chup hinh",
    "gui hinh",
    "xem cam",
    "xem camera",
    "chup cam",
    "/xemanh",
    "/snap",
)

SHORT_SNAP_WORDS = {"anh", "hinh", "cam", "camera", "chup", "snap"}

CHAT_ID_TRIGGERS = (
    "/chatid",
    "chatid",
    "lay id",
    "id nhom",
    "lay chat id",
)


def _strip_accents(text: str) -> str:
    replaced = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", replaced)
    without_marks = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return " ".join(without_marks.lower().split())


def _is_snap_request(text: str) -> bool:
    norm = _strip_accents(text)
    if any(trigger in norm for trigger in SNAP_TRIGGERS):
        return True
    without_mentions = re.sub(r"@\S+", " ", norm)
    clean = " ".join(re.sub(r"[^\w\s]", " ", without_mentions).split())
    if not clean:
        return False
    words = clean.split()
    if clean == "xem":
        return True
    if len(words) <= 3 and any(w in SHORT_SNAP_WORDS for w in words):
        return True
    return False


def _is_chat_id_request(text: str) -> bool:
    norm = _strip_accents(text)
    return any(trigger in norm for trigger in CHAT_ID_TRIGGERS)


def _extract_message(payload: dict[str, Any]) -> tuple[str, str, str, bool]:
    msg: Any = payload.get("message")
    if not isinstance(msg, dict):
        result = payload.get("result")
        if isinstance(result, dict):
            msg = result.get("message")
    if not isinstance(msg, dict):
        return "", "", "", False

    chat = msg.get("chat") if isinstance(msg.get("chat"), dict) else {}
    sender = msg.get("from") if isinstance(msg.get("from"), dict) else {}
    chat_id = str(chat.get("id") or msg.get("chat_id") or "").strip()
    text = str(msg.get("text") or "").strip()
    sender_name = str(
        sender.get("display_name")
        or " ".join(p for p in (sender.get("first_name"), sender.get("last_name")) if p)
        or ""
    ).strip()
    is_bot = bool(sender.get("is_bot", False))
    return chat_id, text, sender_name, is_bot


def _get_allowed_chat_ids() -> set[str]:
    allowed: set[str] = set()
    raw_list = os.getenv("ZALO_ALLOWED_CHAT_IDS", "").strip()
    for part in raw_list.split(","):
        cid = part.strip()
        if cid:
            allowed.add(cid)
    fallback_id = os.getenv("ZALO_CHAT_ID", ZALO_CHAT_ID).strip()
    if fallback_id:
        allowed.add(fallback_id)
    return allowed


def _verify_secret(headers: Any) -> bool:
    expected = os.getenv("ZALO_WEBHOOK_SECRET", "").strip()
    if not expected:
        return False
    provided = (
        headers.get("X-Bot-Api-Secret-Token")
        or headers.get("x-bot-api-secret-token")
        or headers.get("X-Telegram-Bot-Api-Secret-Token")
        or headers.get("x-telegram-bot-api-secret-token")
        or ""
    ).strip()
    if not provided:
        return False
    return hmac.compare_digest(expected, provided)


def send_text_to_zalo(bot_token: str, chat_id: str, text: str) -> None:
    url = f"{ZALO_API_BASE}/bot{bot_token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": chat_id, "text": text[:2000]},
        timeout=30,
    )
    resp.raise_for_status()
    body = resp.json()
    if body.get("ok") is False:
        raise RuntimeError(f"Zalo sendMessage failed: {body}")


def send_photo_to_zalo_chat(bot_token: str, chat_id: str, image_path: Path, caption: str) -> None:
    url = f"{ZALO_API_BASE}/bot{bot_token}/sendPhoto"
    with image_path.open("rb") as f:
        resp = requests.post(
            url,
            data={"chat_id": chat_id, "caption": caption[:2000]},
            files={"photo": (image_path.name, f, "image/jpeg")},
            timeout=30,
        )
    resp.raise_for_status()
    body = resp.json()
    if body.get("ok") is False:
        raise RuntimeError(f"Zalo sendPhoto failed: {body}")


def handle_webhook_payload(payload: dict[str, Any]) -> dict[str, Any]:
    chat_id, text, sender_name, is_bot = _extract_message(payload)
    if is_bot or not chat_id or not text:
        return {"ok": True, "action": "ignored"}

    bot_token = os.getenv("ZALO_BOT_TOKEN", ZALO_BOT_TOKEN).strip()
    if not bot_token:
        return {"ok": False, "action": "missing_bot_token"}

    if _is_chat_id_request(text):
        try:
            send_text_to_zalo(
                bot_token,
                chat_id,
                f"Chat ID của cuộc trò chuyện này là:\n{chat_id}\n\n"
                "Thêm ID này vào biến ZALO_ALLOWED_CHAT_IDS trên Vercel để cho phép xem ảnh camera.",
            )
        except Exception as exc:
            print(f"[WEBHOOK ERROR] sendMessage failed: {_sanitize_error_text(str(exc) or type(exc).__name__)}")
        return {"ok": True, "action": "sent_chat_id"}

    if not _is_snap_request(text):
        return {"ok": True, "action": "ignored"}

    allowed_ids = _get_allowed_chat_ids()
    if chat_id not in allowed_ids:
        try:
            send_text_to_zalo(
                bot_token,
                chat_id,
                "Cuộc trò chuyện này chưa được cấp quyền xem ảnh camera.\n"
                "Hãy nhắn /chatid để lấy ID và thêm vào ZALO_ALLOWED_CHAT_IDS trên Vercel.",
            )
        except Exception as exc:
            print(f"[WEBHOOK ERROR] sendMessage failed: {_sanitize_error_text(str(exc) or type(exc).__name__)}")
        return {"ok": True, "action": "unauthorized_chat"}

    app_id = os.getenv("IMOU_APP_ID", APP_ID).strip()
    app_secret = os.getenv("IMOU_APP_SECRET", APP_SECRET).strip()
    device_id = os.getenv("IMOU_DEVICE_ID", DEVICE_ID).strip()
    channel_id = os.getenv("IMOU_CHANNEL_ID", CHANNEL_ID).strip() or "0"
    api_base = os.getenv("IMOU_API_BASE", API_BASE).strip().rstrip("/")
    if not (app_id and app_secret and device_id):
        try:
            send_text_to_zalo(bot_token, chat_id, "Hệ thống đang thiếu cấu hình Imou trên server.")
        except Exception:
            pass
        return {"ok": False, "action": "missing_imou_config"}

    tmp_path = Path(tempfile.gettempdir()) / f"zalo_snap_{uuid.uuid4().hex}.jpg"
    try:
        client = ImouClient(api_base, app_id, app_secret)
        snap_url = client.capture_snapshot(device_id, channel_id)
        if not snap_url:
            raise RuntimeError("Không lấy được URL ảnh snapshot từ Imou.")
        if not download_image(snap_url, tmp_path):
            raise RuntimeError("Ảnh chụp từ camera không hợp lệ.")
        now_str = now_camera().strftime("%Y-%m-%d %H:%M:%S")
        caption = f"📸 Ảnh camera trực tiếp\nThời gian: {now_str}"
        if sender_name:
            caption += f"\nNgười yêu cầu: {sender_name}"
        send_photo_to_zalo_chat(bot_token, chat_id, tmp_path, caption)
        return {"ok": True, "action": "sent_photo"}
    except Exception as exc:
        err_msg = _sanitize_error_text(str(exc) or type(exc).__name__)
        print(f"[WEBHOOK ERROR] Capture/send failed: {err_msg}")
        try:
            send_text_to_zalo(
                bot_token,
                chat_id,
                "Không chụp hoặc gửi được ảnh lúc này, vui lòng thử lại sau ít giây.",
            )
        except Exception:
            pass
        return {"ok": False, "action": "error"}
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


class handler(BaseHTTPRequestHandler):
    def _write_json(self, status_code: int, data: dict[str, Any]) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        self._write_json(200, {"ok": True, "service": "imou-zalo-webhook"})

    def do_POST(self) -> None:
        if not _verify_secret(self.headers):
            self._write_json(403, {"ok": False, "error": "Unauthorized"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
        except Exception:
            self._write_json(400, {"ok": False, "error": "Invalid JSON"})
            return

        result = handle_webhook_payload(payload)
        self._write_json(200, result)

    def log_message(self, format: str, *args: Any) -> None:
        return
