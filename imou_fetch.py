import base64
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

API_BASE = os.getenv("IMOU_API_BASE", "https://openapi-sg.easy4ip.com/openapi").rstrip("/")
APP_ID = os.getenv("IMOU_APP_ID", "").strip()
APP_SECRET = os.getenv("IMOU_APP_SECRET", "").strip()
DEVICE_ID = os.getenv("IMOU_DEVICE_ID", "").strip()
CHANNEL_ID = os.getenv("IMOU_CHANNEL_ID", "0").strip()
IMOU_SAFETY_CODE = os.getenv("IMOU_SAFETY_CODE", "").strip()
IMOU_NATIVE_DIR = Path(os.getenv("IMOU_NATIVE_DIR", ".imou_native"))
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL_SECONDS", "15"))
LOOKBACK_MINUTES = int(os.getenv("LOOKBACK_MINUTES", "10"))
USE_SNAP_FALLBACK = os.getenv("USE_SNAP_FALLBACK", "true").lower() == "true"
MAX_ALARM_AI_PER_RUN = max(1, int(os.getenv("MAX_ALARM_AI_PER_RUN", "3")))

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "alarm_images"))
STATE_FILE = Path("seen_alarms.json")
VISION_STATE_FILE = Path("vision_state.json")

ZALO_BOT_TOKEN = os.getenv("ZALO_BOT_TOKEN", "").strip()
ZALO_CHAT_ID = os.getenv("ZALO_CHAT_ID", "").strip()
ZALO_API_BASE = "https://bot-api.zaloplatforms.com"
ZALO_SEND_ENABLED = os.getenv("ZALO_SEND_ENABLED", "true").lower() == "true"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv(
        "GEMINI_FALLBACK_MODELS",
        os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash,gemini-3-flash-preview"),
    ).split(",")
    if m.strip()
]
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "60"))
GEMINI_RETRY_DELAY_SECONDS = float(os.getenv("GEMINI_RETRY_DELAY_SECONDS", "5"))

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_ENDPOINT = os.getenv(
    "OPENROUTER_ENDPOINT",
    "https://openrouter.ai/api/v1/chat/completions",
).strip()
OPENROUTER_MODELS_LIST = [
    m.strip()
    for m in os.getenv(
        "OPENROUTER_MODELS_LIST",
        "openrouter/free,nvidia/nemotron-3.5-super-vl:free",
    ).split(",")
    if m.strip()
]

AI_MASK_NEIGHBOR = os.getenv("AI_MASK_NEIGHBOR", "true").lower() == "true"
AI_MASK_FAR_ROAD = os.getenv("AI_MASK_FAR_ROAD", "true").lower() == "true"

# Đa giác tọa độ chuẩn hóa (x_ratio, y_ratio) che vùng sân gạch, vỉa hè và phần đường
# trước cửa nhà hàng xóm (phía sau bức tường bê tông thấp màu trắng xám & bồn cây vàng).
NEIGHBOR_MASK_POLYGON: tuple[tuple[float, float], ...] = (
    (0.068, 0.000),
    (0.100, 0.200),
    (0.144, 0.405),
    (0.342, 0.240),
    (0.495, 0.260),
    (0.620, 0.145),
    (0.620, 0.000),
)

# Chỉ che góc mép nhà đối diện ở trên-phải (không cắt vào nóc xe bán tải/SUV cao đậu sát cửa).
FAR_ROAD_MASK_POLYGON: tuple[tuple[float, float], ...] = (
    (0.830, 0.000),
    (1.000, 0.125),
    (1.000, 0.000),
)

VISION_PROMPT = (
    "Quan sát ảnh camera an ninh trước cửa nhà này (vùng tô đen ở góc trên là khu vực nhà hàng xóm đã được che bỏ) "
    "và chỉ trả về JSON đúng cấu trúc:\n"
    '{"car_parked": true/false, "door_open": true/false, "person_at_door": true/false, "summary": "mô tả ngắn gọn 1 câu tiếng Việt"}\n'
    "Quy tắc đánh giá:\n"
    "1. car_parked = true khi thấy rõ xe ô tô (xe con, SUV, xe bán tải, xe tải, bất kể màu gì) đang đậu trên sân gạch đỏ "
    "HOẶC đậu sát mép sân gạch đỏ trước cửa nhà — kể cả khi phần đuôi xe bị che đen nhưng phần đầu xe (có bánh xe, ca-pô hoặc đèn trước) "
    "hoặc thân xe lộ rõ vượt qua bồn cây vàng và chiếm từ khoảng 1/3 chiều dài mép sân gạch đỏ trở lên (tính từ bồn cây vàng đến chậu cây góc dưới-phải). "
    "Chọn false khi sân và mép sân trống, chỉ có xe máy/xe đạp, xe chỉ ló một mẩu cản rất nhỏ sát mép vùng đen (không thấy bánh xe hay thân xe), "
    "hoặc xe ở xa phía làn đường bên kia sát mép trên-phải.\n"
    "2. door_open = true CHỈ KHI cánh cửa sắt tối màu dọc sát mép TRÁI khung hình (từ bức tường bê tông thấp màu trắng quay xuống dưới) đang mở hé hoặc mở rộng.\n"
    "3. person_at_door = true CHỈ KHI có người đang đứng hoặc bước rõ ràng trên phần sân gạch đỏ (từ bức tường trắng quay về gần camera) hoặc ngay sát cửa sắt mép TRÁI "
    "(không tính người đi ngoài đường nhựa hoặc người ngồi trong ô tô)."
)


def _prepare_image_for_ai(raw_bytes: bytes) -> tuple[bytes, str]:
    """Che nền tối trung tính vùng nhà hàng xóm & góc nhà đối diện trên bản sao gửi AI."""
    mime_type = _detect_image_mime(raw_bytes)
    if not AI_MASK_NEIGHBOR and not AI_MASK_FAR_ROAD:
        return raw_bytes, mime_type
    try:
        from PIL import Image, ImageDraw

        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            draw = ImageDraw.Draw(rgb)
            if AI_MASK_NEIGHBOR:
                n_pts = [(int(round(x * w)), int(round(y * h))) for x, y in NEIGHBOR_MASK_POLYGON]
                draw.polygon(n_pts, fill=(18, 18, 18))
            if AI_MASK_FAR_ROAD:
                f_pts = [(int(round(x * w)), int(round(y * h))) for x, y in FAR_ROAD_MASK_POLYGON]
                draw.polygon(f_pts, fill=(18, 18, 18))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=90)
            return buf.getvalue(), "image/jpeg"
    except Exception as exc:
        print(f"[AI WARN] Không áp dụng được vùng che ({type(exc).__name__}), dùng ảnh gốc.")
        return raw_bytes, mime_type


def _ai_enabled() -> bool:
    return bool(GEMINI_API_KEY or OPENROUTER_API_KEY)
CHECK_STATE_WHEN_IDLE = os.getenv("CHECK_STATE_WHEN_IDLE", "true").lower() == "true"
IDLE_SCAN_MINUTES = int(os.getenv("IDLE_SCAN_MINUTES", "5"))
CAR_CONFIRM_COUNT = max(1, int(os.getenv("CAR_CONFIRM_COUNT", "2")))
DOOR_CONFIRM_COUNT = max(1, int(os.getenv("DOOR_CONFIRM_COUNT", "1")))
PERSON_CONFIRM_COUNT = max(1, int(os.getenv("PERSON_CONFIRM_COUNT", "1")))

CAR_STATIC_LOCK_ENABLED = os.getenv("CAR_STATIC_LOCK_ENABLED", "true").lower() == "true"
CAR_ZONE_BBOX: tuple[float, float, float, float] = (0.25, 0.14, 0.98, 0.85)
CAR_ZONE_GRID: tuple[int, int] = (16, 12)
CAR_ZONE_SIG_LEN = CAR_ZONE_GRID[0] * CAR_ZONE_GRID[1]
CAR_STATIC_NCC_THRESHOLD = float(os.getenv("CAR_STATIC_NCC_THRESHOLD", "0.95"))
CAR_STATIC_TOP15_THRESHOLD = float(os.getenv("CAR_STATIC_TOP15_THRESHOLD", "28.0"))


def _compute_car_zone_signature(image_path: Path) -> list[int] | None:
    """Tính chữ ký độ sáng 16x12 vùng đậu xe (sau khi che nhà hàng xóm) để phát hiện xe đứng yên."""
    try:
        from PIL import Image

        ai_bytes, _ = _prepare_image_for_ai(image_path.read_bytes())
        with Image.open(io.BytesIO(ai_bytes)) as im:
            w, h = im.size
            x1 = int(round(CAR_ZONE_BBOX[0] * w))
            y1 = int(round(CAR_ZONE_BBOX[1] * h))
            x2 = int(round(CAR_ZONE_BBOX[2] * w))
            y2 = int(round(CAR_ZONE_BBOX[3] * h))
            crop = im.crop((x1, y1, x2, y2)).convert("L")
            small = crop.resize(CAR_ZONE_GRID, Image.Resampling.BILINEAR)
            getter = getattr(small, "get_flattened_data", None)
            pixels = list(getter()) if callable(getter) else list(small.getdata())
            return [int(v) for v in pixels]
    except Exception as exc:
        print(f"[AI WARN] Không tính được chữ ký vùng đậu xe ({type(exc).__name__}).")
        return None


def _compare_car_zone_signatures(sig_a: list[int], sig_b: list[int]) -> tuple[float, float]:
    """So sánh 2 chữ ký vùng đậu xe -> (ncc, top15_diff) bất biến với thay đổi độ sáng đều."""
    n = len(sig_a)
    mean_a = sum(sig_a) / n
    mean_b = sum(sig_b) / n
    ca = [x - mean_a for x in sig_a]
    cb = [x - mean_b for x in sig_b]
    num = sum(a * b for a, b in zip(ca, cb))
    den = math.sqrt(sum(a * a for a in ca) * sum(b * b for b in cb))
    ncc = (num / den) if den > 1e-9 else 1.0
    diffs = sorted((abs(a - b) for a, b in zip(ca, cb)), reverse=True)
    top_k = max(1, n // 7)
    top15_diff = sum(diffs[:top_k]) / top_k
    return ncc, top15_diff

CAMERA_TZ_OFFSET = float(os.getenv("CAMERA_TZ_OFFSET", "7"))
CAMERA_TZ = timezone(timedelta(hours=CAMERA_TZ_OFFSET))


def now_camera() -> datetime:
    return datetime.now(timezone.utc).astimezone(CAMERA_TZ)


class ImouClient:
    def __init__(self, api_base: str, app_id: str, app_secret: str) -> None:
        self.api_base = api_base
        self.app_id = app_id
        self.app_secret = app_secret
        self._access_token: str | None = None
        self._token_expire_at: float = 0.0

    def _build_payload(self, params: dict[str, Any]) -> dict[str, Any]:
        ts = int(time.time())
        nonce = str(uuid.uuid4())
        raw_sign = f"time:{ts},nonce:{nonce},appSecret:{self.app_secret}"
        sign = hashlib.md5(raw_sign.encode("utf-8")).hexdigest()
        return {
            "system": {
                "ver": "1.0",
                "appId": self.app_id,
                "sign": sign,
                "time": ts,
                "nonce": nonce,
            },
            "id": str(uuid.uuid4()),
            "params": params,
        }

    def _post(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.api_base}/{method}"
        payload = self._build_payload(params)
        resp = requests.post(url, json=payload, timeout=20)
        resp.raise_for_status()
        body = resp.json()
        result = body.get("result", {})
        code = str(result.get("code", ""))
        if code != "0":
            raise RuntimeError(f"Imou API [{method}] failed: code={code}, msg={result.get('msg')}")
        return result.get("data", {})

    def get_access_token(self, force_refresh: bool = False) -> str:
        now = time.time()
        if not force_refresh and self._access_token and now < self._token_expire_at - 60:
            return self._access_token
        data = self._post("accessToken", {})
        self._access_token = data["accessToken"]
        expire_seconds = int(data.get("expireTime", 259200))
        self._token_expire_at = now + expire_seconds
        print(f"[INFO] Đã lấy accessToken mới (hết hạn sau ~{expire_seconds // 3600} giờ).")
        return self._access_token

    def call_with_token(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        token = self.get_access_token()
        req_params = {**params, "token": token}
        try:
            return self._post(method, req_params)
        except RuntimeError as exc:
            # TK1002: token expired
            if "TK1002" in str(exc):
                token = self.get_access_token(force_refresh=True)
                req_params["token"] = token
                return self._post(method, req_params)
            raise

    def get_alarm_messages(
        self,
        device_id: str,
        channel_id: str,
        begin_time: str,
        end_time: str,
        count: int = 30,
    ) -> list[dict[str, Any]]:
        data = self.call_with_token(
            "getAlarmMessage",
            {
                "deviceId": device_id,
                "channelId": channel_id,
                "beginTime": begin_time,
                "endTime": end_time,
                "count": count,
                "nextAlarmId": "-1",
            },
        )
        return data.get("alarms", []) or []

    def capture_snapshot(self, device_id: str, channel_id: str) -> str | None:
        data = self.call_with_token(
            "setDeviceSnapEnhanced",
            {
                "deviceId": device_id,
                "channelId": channel_id,
                "encrypt": False,
            },
        )
        return data.get("url")


def load_seen_ids() -> set[str]:
    if not STATE_FILE.exists():
        return set()
    try:
        items = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return set(str(x) for x in items)
    except Exception:
        return set()


def save_seen_ids(seen: set[str]) -> None:
    # Giữ tối đa 1000 ID gần nhất để file không phình to
    recent = sorted(seen)[-1000:]
    STATE_FILE.write_text(json.dumps(recent, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vision_state() -> dict[str, Any]:
    default_state: dict[str, Any] = {
        "car_parked": False,
        "door_open": False,
        "person_at_door": False,
        "pending_counts": {
            "car_parked": 0,
            "door_open": 0,
            "person_at_door": 0,
        },
        "car_zone_signature": [],
        "last_updated": "",
        "last_ai_scan": "",
    }
    if not VISION_STATE_FILE.exists():
        return default_state
    try:
        data = json.loads(VISION_STATE_FILE.read_text(encoding="utf-8"))
        pending = data.get("pending_counts") or {}
        raw_sig = data.get("car_zone_signature")
        car_sig: list[int] = []
        if isinstance(raw_sig, list) and len(raw_sig) == CAR_ZONE_SIG_LEN:
            try:
                car_sig = [int(v) for v in raw_sig]
            except (TypeError, ValueError):
                car_sig = []
        return {
            "car_parked": bool(data.get("car_parked", False)),
            "door_open": bool(data.get("door_open", False)),
            "person_at_door": bool(data.get("person_at_door", False)),
            "pending_counts": {
                "car_parked": int(pending.get("car_parked", 0)),
                "door_open": int(pending.get("door_open", 0)),
                "person_at_door": int(pending.get("person_at_door", 0)),
            },
            "car_zone_signature": car_sig,
            "last_updated": str(data.get("last_updated", "")),
            "last_ai_scan": str(data.get("last_ai_scan", "")),
        }
    except Exception:
        return default_state


def save_vision_state(state: dict[str, Any]) -> None:
    VISION_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _sanitize_error_text(text: str, max_len: int = 240) -> str:
    cleaned = str(text)
    for secret in (
        GEMINI_API_KEY,
        OPENROUTER_API_KEY,
        ZALO_BOT_TOKEN,
        ZALO_CHAT_ID,
        APP_SECRET,
        APP_ID,
        DEVICE_ID,
        IMOU_SAFETY_CODE,
    ):
        if secret:
            cleaned = cleaned.replace(secret, "***")
    cleaned = re.sub(r"https?://\S+", "<redacted-url>", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _format_gemini_http_error(resp: requests.Response) -> str:
    status_code = resp.status_code
    err_status = ""
    err_msg = ""
    reason = ""
    try:
        err = resp.json().get("error", {})
        if isinstance(err, dict):
            err_status = str(err.get("status", "")).strip()
            err_msg = str(err.get("message", "")).strip()
            details = err.get("details")
            if isinstance(details, list):
                for item in details:
                    if isinstance(item, dict) and item.get("reason"):
                        reason = str(item["reason"]).strip()
                        break
    except Exception:
        err_msg = resp.text or f"HTTP {status_code}"

    head = f"HTTP {status_code}"
    if err_status:
        head += f" {err_status}"
    if reason:
        head += f" ({reason})"
    msg = f"{head}: {err_msg}" if err_msg else head

    combined = f"{reason} {err_msg}"
    if status_code in (400, 401, 403) and any(
        token in combined
        for token in ("API key not valid", "API_KEY_INVALID", "ACCESS_TOKEN_TYPE_UNSUPPORTED")
    ):
        msg += (
            " -> Cần kiểm tra lại GEMINI_API_KEY "
            "(tạo key mới tại aistudio.google.com/apikey, thường bắt đầu bằng AIza...)"
        )
    return _sanitize_error_text(msg, max_len=280)


def _extract_gemini_json(body: dict[str, Any]) -> dict[str, Any]:
    candidates = body.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini trả về rỗng (không có candidates)")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = ""
    for part in parts:
        if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str):
            candidate_text = part["text"].strip()
            if candidate_text:
                text = candidate_text
                break
    if not text:
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                candidate_text = part["text"].strip()
                if candidate_text:
                    text = candidate_text
                    break
    if not text:
        raise RuntimeError("Gemini không trả về nội dung JSON")
    return _parse_json_object(text)


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise RuntimeError(f"AI không trả về JSON hợp lệ: {_sanitize_error_text(cleaned, 120)}")
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            raise RuntimeError(f"AI không trả về JSON hợp lệ: {_sanitize_error_text(cleaned, 120)}")
    if not isinstance(parsed, dict):
        raise RuntimeError("Kết quả AI không phải JSON object")
    return parsed


def _format_openai_http_error(resp: requests.Response) -> str:
    status_code = resp.status_code
    err_code = ""
    err_msg = ""
    try:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            err_code = str(err.get("code", "")).strip()
            err_msg = str(err.get("message", "")).strip()
        elif isinstance(body, dict) and body.get("message"):
            err_msg = str(body["message"]).strip()
    except Exception:
        err_msg = resp.text or f"HTTP {status_code}"
    head = f"HTTP {status_code}"
    if err_code:
        head += f" ({err_code})"
    msg = f"{head}: {err_msg}" if err_msg else head
    return _sanitize_error_text(msg, max_len=240)


def _analyze_with_openrouter(mime_type: str, img_b64: str) -> dict[str, Any]:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("Thiếu OPENROUTER_API_KEY")
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "X-Title": "imou-alarm-fetcher",
    }
    last_err = ""
    for idx, model_name in enumerate(OPENROUTER_MODELS_LIST):
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VISION_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{img_b64}"}},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 300,
        }
        try:
            resp = requests.post(
                OPENROUTER_ENDPOINT,
                headers=headers,
                json=payload,
                timeout=GEMINI_TIMEOUT_SECONDS,
            )
        except requests.exceptions.RequestException as exc:
            last_err = _sanitize_error_text(str(exc) or type(exc).__name__)
            if idx < len(OPENROUTER_MODELS_LIST) - 1:
                print(
                    f"[AI FALLBACK] OpenRouter {model_name} lỗi kết nối/timeout ({type(exc).__name__}), "
                    f"chuyển sang {OPENROUTER_MODELS_LIST[idx + 1]}..."
                )
                continue
            raise RuntimeError(last_err)
        if resp.status_code == 200:
            try:
                body = resp.json()
                choices = body.get("choices") or []
                content = choices[0].get("message", {}).get("content", "") if choices else ""
                if isinstance(content, list):
                    content = "".join(
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict)
                    )
                if not str(content).strip():
                    raise RuntimeError(f"OpenRouter {model_name} trả về content rỗng")
                parsed = _parse_json_object(str(content))
                return {
                    "car_parked": bool(parsed.get("car_parked", False)),
                    "door_open": bool(parsed.get("door_open", False)),
                    "person_at_door": bool(parsed.get("person_at_door", False)),
                    "summary": str(parsed.get("summary", "")).strip(),
                    "model": f"openrouter:{model_name}",
                }
            except Exception as exc:
                ct = resp.headers.get("Content-Type", "")
                preview = _sanitize_error_text(resp.text[:120], max_len=120) if resp.text else "<empty>"
                last_err = _sanitize_error_text(
                    f"OpenRouter {model_name} HTTP 200 parse lỗi (ct={ct}, len={len(resp.text)}): {exc} | body={preview}",
                    max_len=240,
                )
                if idx < len(OPENROUTER_MODELS_LIST) - 1:
                    print(f"[AI FALLBACK] {last_err}, chuyển sang {OPENROUTER_MODELS_LIST[idx + 1]}...")
                    continue
                raise RuntimeError(last_err)
        last_err = _format_openai_http_error(resp)
        if idx < len(OPENROUTER_MODELS_LIST) - 1 and resp.status_code in (400, 404, 429, 500, 502, 503, 504):
            print(
                f"[AI FALLBACK] OpenRouter {model_name} trả về HTTP {resp.status_code}, "
                f"chuyển sang {OPENROUTER_MODELS_LIST[idx + 1]}..."
            )
            continue
        raise RuntimeError(last_err)
    raise RuntimeError(last_err or "OpenRouter không phản hồi thành công")


def analyze_image_with_gemini(image_path: Path) -> dict[str, Any] | None:
    if not _ai_enabled():
        return None
    raw_bytes = image_path.read_bytes()
    ai_bytes, mime_type = _prepare_image_for_ai(raw_bytes)
    img_b64 = base64.b64encode(ai_bytes).decode("ascii")

    gemini_err = ""
    if GEMINI_API_KEY:
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": VISION_PROMPT},
                        {"inlineData": {"mimeType": mime_type, "data": img_b64}},
                    ],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.0,
            },
        }
        models_to_try = [GEMINI_MODEL] + [m for m in GEMINI_FALLBACK_MODELS if m != GEMINI_MODEL]
        transient_codes = (500, 502, 503, 504)
        fallback_codes = (404, 429, 500, 502, 503, 504)

        for retry_round in range(2):
            saw_transient = False
            for m_idx, model_name in enumerate(models_to_try):
                if GEMINI_API_KEY.startswith("AQ."):
                    endpoints = [
                        f"https://aiplatform.googleapis.com/v1/publishers/google/models/{model_name}:generateContent",
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                    ]
                else:
                    endpoints = [
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                    ]

                try_next_model = False
                for idx, url in enumerate(endpoints):
                    try:
                        resp = requests.post(
                            url,
                            headers={"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"},
                            json=payload,
                            timeout=GEMINI_TIMEOUT_SECONDS,
                        )
                    except requests.exceptions.RequestException as exc:
                        gemini_err = _sanitize_error_text(str(exc) or type(exc).__name__)
                        saw_transient = True
                        if m_idx < len(models_to_try) - 1:
                            print(
                                f"[AI FALLBACK] Model {model_name} bị lỗi kết nối/timeout ({type(exc).__name__}), "
                                f"tự chuyển sang {models_to_try[m_idx + 1]}..."
                            )
                            try_next_model = True
                        break
                    if resp.status_code == 200:
                        parsed = _extract_gemini_json(resp.json())
                        return {
                            "car_parked": bool(parsed.get("car_parked", False)),
                            "door_open": bool(parsed.get("door_open", False)),
                            "person_at_door": bool(parsed.get("person_at_door", False)),
                            "summary": str(parsed.get("summary", "")).strip(),
                            "model": model_name,
                        }
                    gemini_err = _format_gemini_http_error(resp)
                    if resp.status_code in transient_codes:
                        saw_transient = True
                    if idx < len(endpoints) - 1 and resp.status_code in (400, 401, 403, 404):
                        continue
                    if m_idx < len(models_to_try) - 1 and resp.status_code in fallback_codes:
                        print(
                            f"[AI FALLBACK] Model {model_name} trả về HTTP {resp.status_code}, "
                            f"tự chuyển sang {models_to_try[m_idx + 1]}..."
                        )
                        try_next_model = True
                        break
                    break
                if not try_next_model and m_idx < len(models_to_try) - 1 and not saw_transient:
                    break
            if retry_round == 0 and saw_transient:
                print(
                    f"[AI RETRY] Tất cả model Gemini đang quá tải tạm thời, "
                    f"đợi {GEMINI_RETRY_DELAY_SECONDS:g}s rồi thử lại..."
                )
                time.sleep(GEMINI_RETRY_DELAY_SECONDS)
                continue
            break

    if OPENROUTER_API_KEY:
        if gemini_err:
            print(
                f"[AI FALLBACK] Google Gemini không khả dụng ({gemini_err[:100]}), "
                "tự chuyển sang OpenRouter (free)..."
            )
        try:
            return _analyze_with_openrouter(mime_type, img_b64)
        except Exception as or_exc:
            or_err = _sanitize_error_text(str(or_exc) or type(or_exc).__name__)
            if gemini_err:
                raise RuntimeError(
                    _sanitize_error_text(f"Gemini: {gemini_err} | OpenRouter: {or_err}", max_len=280)
                )
            raise RuntimeError(or_err)

    raise RuntimeError(gemini_err or "AI API không phản hồi thành công")


def evaluate_state_events(
    prev_state: dict[str, Any],
    detected: dict[str, Any],
    car_zone_sig: list[int] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    events: list[str] = []
    prev_pending = prev_state.get("pending_counts") or {}
    new_pending: dict[str, int] = {}
    confirmed: dict[str, bool] = {}

    prev_sig = prev_state.get("car_zone_signature")
    has_valid_sigs = (
        CAR_STATIC_LOCK_ENABLED
        and isinstance(car_zone_sig, list)
        and len(car_zone_sig) == CAR_ZONE_SIG_LEN
        and isinstance(prev_sig, list)
        and len(prev_sig) == CAR_ZONE_SIG_LEN
    )
    car_static_locked = False
    if has_valid_sigs and bool(detected.get("car_parked", False)) != bool(prev_state.get("car_parked", False)):
        ncc, top15_diff = _compare_car_zone_signatures(prev_sig, car_zone_sig)
        if ncc >= CAR_STATIC_NCC_THRESHOLD and top15_diff <= CAR_STATIC_TOP15_THRESHOLD:
            car_static_locked = True
            prev_car = bool(prev_state.get("car_parked", False))
            print(
                f"[AI STATIC LOCK] Vùng đậu xe không dịch chuyển "
                f"(NCC={ncc:.4f}, top15={top15_diff:.1f}) -> giữ nguyên car_parked={prev_car}, bỏ qua đổi ý AI."
            )

    rules = (
        ("car_parked", CAR_CONFIRM_COUNT, "🚗 Có xe ô tô đậu trước cửa.", "🚗 Xe ô tô đã rời đi."),
        ("door_open", DOOR_CONFIRM_COUNT, "🚪 Phát hiện cửa đang mở.", "🚪 Cửa đã đóng lại."),
        ("person_at_door", PERSON_CONFIRM_COUNT, "👤 Có người đứng trước cửa.", "👤 Người trước cửa đã rời đi."),
    )
    for key, threshold, msg_on, msg_off in rules:
        prev_val = bool(prev_state.get(key, False))
        det_val = prev_val if (key == "car_parked" and car_static_locked) else bool(detected.get(key, False))
        if det_val == prev_val:
            confirmed[key] = prev_val
            new_pending[key] = 0
        else:
            count = int(prev_pending.get(key, 0)) + 1
            if count >= threshold:
                confirmed[key] = det_val
                new_pending[key] = 0
                events.append(msg_on if det_val else msg_off)
            else:
                confirmed[key] = prev_val
                new_pending[key] = count
                print(
                    f"[AI DEBOUNCE] Chờ xác nhận {key} -> {det_val} ({count}/{threshold}), chưa gửi Zalo."
                )

    next_sig: list[int] = list(prev_sig) if isinstance(prev_sig, list) and len(prev_sig) == CAR_ZONE_SIG_LEN else []
    if (
        isinstance(car_zone_sig, list)
        and len(car_zone_sig) == CAR_ZONE_SIG_LEN
        and not car_static_locked
        and new_pending["car_parked"] == 0
    ):
        next_sig = list(car_zone_sig)

    now_str = now_camera().strftime("%Y-%m-%d %H:%M:%S")
    new_state = {
        "car_parked": confirmed["car_parked"],
        "door_open": confirmed["door_open"],
        "person_at_door": confirmed["person_at_door"],
        "pending_counts": new_pending,
        "car_zone_signature": next_sig,
        "last_updated": now_str,
        "last_ai_scan": now_str,
    }
    return events, new_state


def _normalize_image_bytes(data: bytes) -> tuple[bytes | None, str]:
    if len(data) < 64:
        return None, "dữ liệu quá nhỏ"
    if data.startswith(b"\xff\xd8\xff"):
        eoi = data.rfind(b"\xff\xd9")
        if eoi != -1:
            data = data[: eoi + 2]
        return data, "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return data, "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return data, "image/webp"
    if data.startswith(b"DHAV"):
        return None, "DHAV_ENCRYPTED"
    return None, "định dạng không phải JPEG/PNG/WebP"


def _detect_image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


_PIC_DECODER: Any = None
_PIC_DECODER_INIT_DONE = False


def _get_pic_decoder() -> Any | None:
    """Tải lazy LCOpenPicDecoder (chỉ hoạt động trên Linux x86-64 có đủ 2 file .so Imou)."""
    global _PIC_DECODER, _PIC_DECODER_INIT_DONE
    if _PIC_DECODER_INIT_DONE:
        return _PIC_DECODER
    _PIC_DECODER_INIT_DONE = True
    if not sys.platform.startswith("linux"):
        return None
    client_so = IMOU_NATIVE_DIR / "libLCOpenApiClient.so"
    sdk_so = IMOU_NATIVE_DIR / "libLCOpenSDK.so"
    if not (client_so.exists() and sdk_so.exists()):
        return None
    try:
        from pyimouapi2.pic_decode import LCOpenPicDecoder

        decoder = LCOpenPicDecoder(IMOU_NATIVE_DIR)
        decoder.load()
        _PIC_DECODER = decoder
        print("[DECRYPT] Đã nạp thư viện giải mã ảnh DHAV chính chủ Imou.")
    except Exception as exc:
        print(f"[DECRYPT WARN] Không nạp được thư viện giải mã DHAV ({type(exc).__name__}).")
        _PIC_DECODER = None
    return _PIC_DECODER


def _try_decrypt_dhav(data: bytes) -> tuple[bytes | None, str]:
    """Giải mã ảnh cảnh báo DHAV sang JPEG chuẩn nếu đang chạy trên Linux có đủ thư viện .so."""
    decoder = _get_pic_decoder()
    if decoder is None:
        return None, "DHAV_NO_NATIVE"
    try:
        from pyimouapi2.pic_decode import PicDecodeError

        raw = decoder.decrypt_bytes(
            data,
            device_id=DEVICE_ID,
            encrypt_key=(IMOU_SAFETY_CODE or DEVICE_ID),
            use_tcm=True,
        )
        normalized, norm_reason = _normalize_image_bytes(raw)
        if normalized is not None:
            return normalized, norm_reason
        return None, f"DHAV_INVALID_OUTPUT ({norm_reason})"
    except PicDecodeError as exc:
        if getattr(exc, "code", None) == 2:
            return None, "DHAV_WRONG_KEY"
        return None, f"DHAV_SDK_CODE_{getattr(exc, 'code', 'ERR')}"
    except Exception as exc:
        return None, f"DHAV_ERR_{type(exc).__name__}"


def download_image(url: str, save_path: Path, retries: int = 6, delay: float = 2.0) -> bool:
    for attempt in range(1, retries + 1):
        resp = requests.get(url, timeout=30)
        if resp.status_code in (404, 403) and attempt < retries:
            print(f"  [WAIT] Ảnh đang được camera tải lên server (HTTP {resp.status_code}), thử lại lần {attempt}/{retries}...")
            time.sleep(delay)
            continue
        resp.raise_for_status()
        normalized, reason = _normalize_image_bytes(resp.content)
        if normalized is None:
            if reason == "DHAV_ENCRYPTED":
                decrypted, dec_reason = _try_decrypt_dhav(resp.content)
                if decrypted is not None:
                    save_path.write_bytes(decrypted)
                    print(f"[DECRYPT] Đã giải mã thành công ảnh cảnh báo gốc DHAV ({len(decrypted)} bytes).")
                    return True
                if dec_reason == "DHAV_WRONG_KEY":
                    print(
                        "[INFO] Ảnh DHAV cần mã an toàn IMOU_SAFETY_CODE đúng trong GitHub Secrets, "
                        "tạm chuyển sang chụp ảnh trực tiếp."
                    )
                elif dec_reason == "DHAV_NO_NATIVE":
                    print("[INFO] Ảnh cảnh báo từ Imou đang ở dạng mã hóa (DHAV), sẽ chuyển sang chụp ảnh trực tiếp không mã hóa.")
                else:
                    print(f"[INFO] Giải mã DHAV không thành công ({dec_reason}), sẽ chuyển sang chụp ảnh trực tiếp.")
            else:
                print(f"[WARN] Nội dung tải về không phải ảnh hợp lệ ({reason}).")
            return False
        save_path.write_bytes(normalized)
        return True
    return False


def send_photo_to_zalo(image_path: Path, caption: str) -> bool:
    if not ZALO_SEND_ENABLED:
        print("[ZALO] Đang tạm dừng gửi ảnh (ZALO_SEND_ENABLED=false), bỏ qua không gửi.")
        return False
    if not ZALO_BOT_TOKEN or not ZALO_CHAT_ID:
        return False
    url = f"{ZALO_API_BASE}/bot{ZALO_BOT_TOKEN}/sendPhoto"
    with image_path.open("rb") as f:
        resp = requests.post(
            url,
            data={"chat_id": ZALO_CHAT_ID, "caption": caption[:2000]},
            files={"photo": (image_path.name, f, "image/jpeg")},
            timeout=30,
        )
    resp.raise_for_status()
    body = resp.json()
    if body.get("ok") is False:
        raise RuntimeError(f"Zalo Bot sendPhoto failed: {body}")
    print(f"[ZALO] Đã gửi ảnh thành công.")
    return True


def on_new_image(
    image_path: Path,
    alarm: dict[str, Any],
    vision_state: dict[str, Any],
    stats: dict[str, Any] | None = None,
) -> None:
    alarm_time = alarm.get("localDate") or now_camera().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[SAVED] Đã lưu 1 ảnh cảnh báo mới | time={alarm_time}")

    if not (ZALO_BOT_TOKEN and ZALO_CHAT_ID):
        return

    if _ai_enabled():
        try:
            detected = analyze_image_with_gemini(image_path)
        except Exception as exc:
            err_detail = _sanitize_error_text(str(exc) or type(exc).__name__)
            print(f"[AI ERROR] Gemini phân tích lỗi: {err_detail}")
            if stats is not None:
                stats["ai_errors"] += 1
                stats["last_ai_error"] = err_detail
            return

        if not detected:
            print("[AI] Không nhận được kết quả hợp lệ từ Gemini.")
            if stats is not None:
                stats["ai_errors"] += 1
                stats["last_ai_error"] = "Không nhận được kết quả hợp lệ từ Gemini."
            return

        if stats is not None:
            stats["ai_checked"] += 1
            stats["ai_summary"] = (
                f"[{detected.get('model', GEMINI_MODEL)}] "
                f"xe={detected['car_parked']}, cửa={detected['door_open']}, "
                f"người={detected['person_at_door']} — {detected['summary']}"
            )

        car_zone_sig = _compute_car_zone_signature(image_path) if CAR_STATIC_LOCK_ENABLED else None
        events, new_state = evaluate_state_events(vision_state, detected, car_zone_sig=car_zone_sig)
        vision_state.update(new_state)
        save_vision_state(vision_state)
        print(
            f"[AI] car_parked={detected['car_parked']} | door_open={detected['door_open']} | "
            f"person_at_door={detected['person_at_door']} | events={len(events)}"
        )

        if not events:
            print("[AI] Không có thay đổi trạng thái (xe/cửa/người), bỏ qua không gửi Zalo.")
            if stats is not None:
                stats["skipped"] += 1
            return

        if stats is not None:
            stats["matched_events"] += len(events)

        summary_line = f"\nMô tả: {detected['summary']}" if detected.get("summary") else ""
        caption = "\n".join(events) + f"\nThời gian: {alarm_time}{summary_line}"
    else:
        caption = f"Cảnh báo Imou\nThời gian: {alarm_time}"

    try:
        if send_photo_to_zalo(image_path, caption) and stats is not None:
            stats["sent_zalo"] += 1
    except Exception as exc:
        print(f"[ZALO ERROR] Không gửi được ảnh về Zalo: {_sanitize_error_text(str(exc) or type(exc).__name__)}")


def write_run_summary(stats: dict[str, Any], vision_state: dict[str, Any]) -> None:
    car_status = "Đang có xe đậu" if vision_state.get("car_parked") else "Không có xe"
    if int((vision_state.get("pending_counts") or {}).get("car_parked", 0)) > 0:
        car_status += " (đang chờ xác nhận đổi trạng thái)"
    door_status = "Đang mở" if vision_state.get("door_open") else "Đang đóng"
    person_status = "Đang có người đứng" if vision_state.get("person_at_door") else "Không có người"
    print(
        f"[SUMMARY] Cảnh báo mới: {stats['new_alarms']} | "
        f"AI kiểm tra: {stats['ai_checked']} | "
        f"Đạt yêu cầu: {stats['matched_events']} | "
        f"Bỏ qua: {stats['skipped']} | "
        f"Lỗi AI: {stats['ai_errors']} | "
        f"Đã gửi Zalo: {stats['sent_zalo']}"
    )
    summary_path = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        scan_window = str(stats.get("scan_window", "")).strip()
        scan_row = ""
        if scan_window:
            scan_row = f"| Khung giờ quét (UTC{CAMERA_TZ_OFFSET:+g}) | `{scan_window}` |\n"
        last_ai_error = _sanitize_error_text(str(stats.get("last_ai_error", "")).strip(), max_len=280)
        error_row = ""
        if last_ai_error:
            safe_err = last_ai_error.replace("|", "/").replace("`", "'")
            error_row = f"| Chi tiết lỗi AI gần nhất | `{safe_err}` |\n"
        ai_summary = _sanitize_error_text(str(stats.get("ai_summary", "")).strip(), max_len=280)
        ai_summary_row = ""
        if ai_summary:
            safe_summary = ai_summary.replace("|", "/").replace("`", "'")
            ai_summary_row = f"| Kết quả AI gần nhất | `{safe_summary}` |\n"
        md = (
            "### Báo cáo quét Imou\n\n"
            "| Mục | Số lượng / Trạng thái |\n"
            "| :--- | :--- |\n"
            f"{scan_row}"
            f"| Cảnh báo mới từ Imou | **{stats['new_alarms']}** |\n"
            f"| Đã kiểm tra bằng Gemini AI | **{stats['ai_checked']}** |\n"
            f"{ai_summary_row}"
            f"| Đạt yêu cầu (xe/cửa/người đổi trạng thái) | **{stats['matched_events']}** |\n"
            f"| Bỏ qua (không liên quan) | **{stats['skipped']}** |\n"
            f"| Lỗi AI | **{stats['ai_errors']}** |\n"
            f"{error_row}"
            f"| Ảnh đã gửi về Zalo | **{stats['sent_zalo']}** |\n"
            f"| Trạng thái xe hiện tại | **{car_status}** |\n"
            f"| Trạng thái cửa hiện tại | **{door_status}** |\n"
            f"| Trạng thái người trước cửa | **{person_status}** |\n"
        )
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(md + "\n")


def validate_config() -> None:
    missing = [
        name
        for name, val in [
            ("IMOU_APP_ID", APP_ID),
            ("IMOU_APP_SECRET", APP_SECRET),
            ("IMOU_DEVICE_ID", DEVICE_ID),
        ]
        if not val
    ]
    if missing:
        raise SystemExit(
            f"Thiếu cấu hình trong file .env: {', '.join(missing)}\n"
            "Hãy copy .env.example thành .env và điền thông tin từ Imou Open Platform."
        )


def _should_run_idle_ai_scan(
    vision_state: dict[str, Any], now: datetime, run_once: bool = False
) -> tuple[bool, str]:
    if not (_ai_enabled() and CHECK_STATE_WHEN_IDLE):
        return False, ""
    if any(int(v or 0) > 0 for v in (vision_state.get("pending_counts") or {}).values()):
        return True, "Đang có trạng thái chờ xác nhận chống nhiễu, chụp 1 ảnh kiểm tra lại..."
    if IDLE_SCAN_MINUTES <= 0:
        return False, ""
    last_str = str(vision_state.get("last_ai_scan") or vision_state.get("last_updated") or "").strip()
    if not last_str:
        return (
            True,
            f"Chưa có mốc quét AI trước đó, tự chụp 1 ảnh quét AI định kỳ ({IDLE_SCAN_MINUTES} phút)...",
        )
    try:
        last_dt = datetime.strptime(last_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=CAMERA_TZ)
    except ValueError:
        return True, "Mốc quét AI cũ không hợp lệ, tự chụp 1 ảnh quét AI định kỳ..."
    elapsed = (now - last_dt).total_seconds()
    threshold = max(0, IDLE_SCAN_MINUTES * 60 - (30 if run_once and IDLE_SCAN_MINUTES >= 2 else 0))
    if elapsed >= threshold:
        if (
            vision_state.get("car_parked")
            or vision_state.get("door_open")
            or vision_state.get("person_at_door")
        ):
            return (
                True,
                f"Đã đủ {IDLE_SCAN_MINUTES} phút không có cảnh báo mới, tự chụp 1 ảnh kiểm tra lại trạng thái...",
            )
        return (
            True,
            f"Đã quá {IDLE_SCAN_MINUTES} phút không có cảnh báo mới, tự chụp 1 ảnh quét AI định kỳ...",
        )
    return False, ""


def poll_once(
    client: ImouClient,
    seen: set[str],
    vision_state: dict[str, Any],
    stats: dict[str, Any] | None = None,
    run_once: bool = False,
) -> int:
    now = now_camera()
    begin_dt = now - timedelta(minutes=LOOKBACK_MINUTES)
    end_dt = now + timedelta(minutes=2)
    begin_str = begin_dt.strftime("%Y-%m-%d %H:%M:%S")
    end_str = end_dt.strftime("%Y-%m-%d %H:%M:%S")
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")

    alarms = client.get_alarm_messages(DEVICE_ID, CHANNEL_ID, begin_str, end_str, count=30)
    if stats is not None:
        stats["scan_window"] = f"{begin_str} -> {end_str}"
    print(f"[SCAN] Khung giờ camera (UTC{CAMERA_TZ_OFFSET:+g}): {begin_str} -> {end_str} | Tìm thấy: {len(alarms)} bản ghi")
    new_count = 0
    need_live_snap = False
    latest_alarm_for_snap: dict[str, Any] | None = None

    unseen_alarms = [
        alarm
        for alarm in sorted(alarms, key=lambda a: str(a.get("time", "")))
        if str(alarm.get("alarmId", "")) and str(alarm.get("alarmId", "")) not in seen
    ]
    if _ai_enabled() and len(unseen_alarms) > MAX_ALARM_AI_PER_RUN:
        skipped_old = unseen_alarms[:-MAX_ALARM_AI_PER_RUN]
        for old_alarm in skipped_old:
            seen.add(str(old_alarm.get("alarmId", "")))
            new_count += 1
        print(
            f"[INFO] Có {len(unseen_alarms)} cảnh báo mới cùng lúc, "
            f"chỉ phân tích AI {MAX_ALARM_AI_PER_RUN} cảnh báo mới nhất để bảo vệ quota."
        )
        unseen_alarms = unseen_alarms[-MAX_ALARM_AI_PER_RUN:]

    for alarm in unseen_alarms:
        alarm_id = str(alarm.get("alarmId", ""))

        new_count += 1
        if stats is not None:
            stats["new_alarms"] += 1
        urls: list[str] = []
        pic_array = alarm.get("picurlArray") or []
        if isinstance(pic_array, list):
            urls.extend(u for u in pic_array if isinstance(u, str) and u.startswith("http"))
        thumb_url = alarm.get("thumbUrl")
        if isinstance(thumb_url, str) and thumb_url.startswith("http") and thumb_url not in urls:
            urls.append(thumb_url)

        ts_label = str(alarm.get("localDate") or now_str)
        ts_safe = ts_label.replace(":", "-").replace(" ", "_")

        got_valid_image = False
        if not urls:
            print(f"[WARN] Cảnh báo ({ts_label}) không lấy được URL ảnh.")
        else:
            for idx, url in enumerate(urls, start=1):
                out_file = OUTPUT_DIR / f"{ts_safe}_{alarm_id}_{idx}.jpg"
                try:
                    if download_image(url, out_file):
                        print(f"[ALARM IMG] Đã dùng ảnh gốc không mã hóa đúng thời điểm cảnh báo ({ts_label}).")
                        on_new_image(out_file, alarm, vision_state, stats)
                        got_valid_image = True
                        if _ai_enabled():
                            break
                except Exception as exc:
                    print(f"[ERROR] Tải ảnh thất bại: {type(exc).__name__}")

        if not got_valid_image:
            need_live_snap = True
            latest_alarm_for_snap = alarm

        seen.add(alarm_id)

    if need_live_snap and USE_SNAP_FALLBACK and latest_alarm_for_snap is not None:
        print("[INFO] Đang chụp 1 ảnh trực tiếp không mã hóa từ camera để phân tích...")
        try:
            snap_url = client.capture_snapshot(DEVICE_ID, CHANNEL_ID)
            if snap_url:
                out_file = OUTPUT_DIR / f"live_snap_{now.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
                if download_image(snap_url, out_file):
                    on_new_image(out_file, latest_alarm_for_snap, vision_state, stats)
        except Exception as exc:
            print(f"[ERROR] Chụp ảnh trực tiếp thất bại: {type(exc).__name__}")

    if new_count > 0:
        save_seen_ids(seen)
    else:
        should_scan, idle_reason = _should_run_idle_ai_scan(vision_state, now, run_once=run_once)
        if should_scan:
            print(f"[INFO] {idle_reason}")
            try:
                snap_url = client.capture_snapshot(DEVICE_ID, CHANNEL_ID)
                if snap_url:
                    out_file = OUTPUT_DIR / f"idle_scan_{now.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
                    if download_image(snap_url, out_file):
                        on_new_image(out_file, {"localDate": now_str}, vision_state, stats)
            except Exception as exc:
                print(f"[ERROR] Quét AI định kỳ bằng snapshot lỗi: {type(exc).__name__}")

    return new_count


def test_ai_once(client: ImouClient, vision_state: dict[str, Any]) -> None:
    now = now_camera()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")
    stats: dict[str, Any] = {
        "scan_window": f"test_ai @ {now_str}",
        "new_alarms": 1,
        "ai_checked": 0,
        "ai_summary": "",
        "matched_events": 0,
        "skipped": 0,
        "ai_errors": 0,
        "last_ai_error": "",
        "sent_zalo": 0,
    }
    print("[INFO] Đang chụp 1 ảnh trực tiếp không mã hóa từ camera để test AI...")
    try:
        snap_url = client.capture_snapshot(DEVICE_ID, CHANNEL_ID)
        if not snap_url:
            raise RuntimeError("Không lấy được URL ảnh snapshot từ Imou.")
        out_file = OUTPUT_DIR / f"test_ai_{now.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
        if not download_image(snap_url, out_file):
            raise RuntimeError("Ảnh chụp trực tiếp không hợp lệ.")
    except Exception as exc:
        err_detail = _sanitize_error_text(str(exc) or type(exc).__name__)
        stats["ai_errors"] = 1
        stats["last_ai_error"] = err_detail
        print(f"[AI ERROR] Không lấy được ảnh test AI: {err_detail}")
        write_run_summary(stats, vision_state)
        return

    if _ai_enabled():
        try:
            detected = analyze_image_with_gemini(out_file)
            if not detected:
                raise RuntimeError("Không nhận được kết quả hợp lệ từ AI.")
            stats["ai_checked"] = 1
            stats["ai_summary"] = (
                f"[{detected.get('model', GEMINI_MODEL)}] "
                f"xe={detected['car_parked']}, cửa={detected['door_open']}, "
                f"người={detected['person_at_door']} — {detected['summary']}"
            )
            print(f"[AI TEST] {stats['ai_summary']}")
        except Exception as exc:
            err_detail = _sanitize_error_text(str(exc) or type(exc).__name__)
            stats["ai_errors"] = 1
            stats["last_ai_error"] = err_detail
            print(f"[AI ERROR] AI phân tích lỗi: {err_detail}")
    else:
        stats["ai_errors"] = 1
        stats["last_ai_error"] = "Thiếu GEMINI_API_KEY và OPENROUTER_API_KEY"
        print("[AI ERROR] Thiếu GEMINI_API_KEY và OPENROUTER_API_KEY")

    write_run_summary(stats, vision_state)


def test_decrypt_once(client: ImouClient, vision_state: dict[str, Any]) -> None:
    now = now_camera()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")
    begin_str = (now - timedelta(hours=6)).strftime("%Y-%m-%d %H:%M:%S")
    end_str = (now + timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M:%S")
    stats: dict[str, Any] = {
        "scan_window": f"test_decrypt ({begin_str} -> {end_str})",
        "new_alarms": 0,
        "ai_checked": 0,
        "ai_summary": "",
        "matched_events": 0,
        "skipped": 0,
        "ai_errors": 0,
        "last_ai_error": "",
        "sent_zalo": 0,
    }
    print(f"[INFO] Đang lấy cảnh báo Imou gần nhất trong 6 giờ qua để thử giải mã DHAV...")
    alarms = client.get_alarm_messages(DEVICE_ID, CHANNEL_ID, begin_str, end_str, count=10)
    if not alarms:
        print("[INFO] Không tìm thấy cảnh báo nào trong 6 giờ qua.")
        write_run_summary(stats, vision_state)
        return
    latest = sorted(alarms, key=lambda a: str(a.get("time", "")))[-1]
    stats["new_alarms"] = 1
    ts_label = str(latest.get("localDate") or now_str)
    urls = [u for u in (latest.get("picurlArray") or []) if isinstance(u, str) and u.startswith("http")]
    thumb = latest.get("thumbUrl")
    if isinstance(thumb, str) and thumb.startswith("http") and thumb not in urls:
        urls.append(thumb)
    if not urls:
        stats["ai_errors"] = 1
        stats["last_ai_error"] = "Cảnh báo gần nhất không có URL ảnh"
        write_run_summary(stats, vision_state)
        return

    out_file = OUTPUT_DIR / f"test_decrypt_{now.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
    print(f"[INFO] Đang thử tải & giải mã ảnh cảnh báo lúc {ts_label} (có IMOU_SAFETY_CODE: {bool(IMOU_SAFETY_CODE)})...")
    if not download_image(urls[0], out_file):
        stats["ai_errors"] = 1
        stats["last_ai_error"] = "Chưa giải mã được ảnh DHAV (xem log [INFO]/[DECRYPT] phía trên)"
        write_run_summary(stats, vision_state)
        return

    try:
        from PIL import Image

        with Image.open(out_file) as im:
            print(f"[DECRYPT OK] Ảnh giải mã hợp lệ: {im.size[0]}x{im.size[1]} ({im.mode}) | time={ts_label}")
    except Exception as exc:
        print(f"[DECRYPT WARN] Không đọc được kích thước ảnh sau giải mã: {type(exc).__name__}")

    if _ai_enabled():
        try:
            detected = analyze_image_with_gemini(out_file)
            if not detected:
                raise RuntimeError("Không nhận được kết quả hợp lệ từ AI.")
            stats["ai_checked"] = 1
            stats["ai_summary"] = (
                f"[{detected.get('model', GEMINI_MODEL)}] "
                f"xe={detected['car_parked']}, cửa={detected['door_open']}, "
                f"người={detected['person_at_door']} — {detected['summary']}"
            )
            print(f"[AI TEST DECRYPT] {stats['ai_summary']}")
        except Exception as exc:
            err_detail = _sanitize_error_text(str(exc) or type(exc).__name__)
            stats["ai_errors"] = 1
            stats["last_ai_error"] = err_detail
            print(f"[AI ERROR] AI phân tích ảnh giải mã lỗi: {err_detail}")

    write_run_summary(stats, vision_state)


def main() -> None:
    validate_config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = ImouClient(API_BASE, APP_ID, APP_SECRET)
    seen = load_seen_ids()
    vision_state = load_vision_state()
    run_once = os.getenv("RUN_ONCE", "false").lower() == "true"
    test_ai = os.getenv("TEST_AI_SNAP", "false").lower() == "true"
    test_decrypt = os.getenv("TEST_DECRYPT_ALARM", "false").lower() == "true"

    print(f"[START] Đang theo dõi cảnh báo camera (channel {CHANNEL_ID})")
    ai_label = "TẮT"
    if GEMINI_API_KEY and OPENROUTER_API_KEY:
        ai_label = f"BẬT ({GEMINI_MODEL} + OpenRouter)"
    elif GEMINI_API_KEY:
        ai_label = f"BẬT ({GEMINI_MODEL})"
    elif OPENROUTER_API_KEY:
        ai_label = "BẬT (OpenRouter)"
    mode_label = (
        "test giải mã DHAV"
        if test_decrypt
        else ("test AI" if test_ai else ("1 lần (GitHub Actions)" if run_once else f"lặp mỗi {POLL_INTERVAL}s"))
    )
    print(f"[START] AI lọc: {ai_label} | Chế độ: {mode_label}")

    if test_decrypt:
        test_decrypt_once(client, vision_state)
        return

    if test_ai:
        test_ai_once(client, vision_state)
        return

    if run_once:
        stats: dict[str, Any] = {
            "scan_window": "",
            "new_alarms": 0,
            "ai_checked": 0,
            "ai_summary": "",
            "matched_events": 0,
            "skipped": 0,
            "ai_errors": 0,
            "last_ai_error": "",
            "sent_zalo": 0,
        }
        count = poll_once(client, seen, vision_state, stats, run_once=True)
        write_run_summary(stats, vision_state)
        print(f"[DONE] Đã xử lý {count} cảnh báo mới.")
        return

    while True:
        try:
            stats = {
                "scan_window": "",
                "new_alarms": 0,
                "ai_checked": 0,
                "ai_summary": "",
                "matched_events": 0,
                "skipped": 0,
                "ai_errors": 0,
                "last_ai_error": "",
                "sent_zalo": 0,
            }
            count = poll_once(client, seen, vision_state, stats)
            if count == 0:
                print(f"[{now_camera().strftime('%H:%M:%S')}] Không có cảnh báo mới.")
            else:
                write_run_summary(stats, vision_state)
        except Exception as exc:
            print(f"[ERROR] {_sanitize_error_text(str(exc) or type(exc).__name__)}")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
