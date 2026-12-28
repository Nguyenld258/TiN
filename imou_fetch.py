import base64
import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timedelta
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
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL_SECONDS", "15"))
LOOKBACK_MINUTES = int(os.getenv("LOOKBACK_MINUTES", "10"))
USE_SNAP_FALLBACK = os.getenv("USE_SNAP_FALLBACK", "true").lower() == "true"

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "alarm_images"))
STATE_FILE = Path("seen_alarms.json")
VISION_STATE_FILE = Path("vision_state.json")

ZALO_BOT_TOKEN = os.getenv("ZALO_BOT_TOKEN", "").strip()
ZALO_CHAT_ID = os.getenv("ZALO_CHAT_ID", "").strip()
ZALO_API_BASE = "https://bot-api.zaloplatforms.com"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
CHECK_STATE_WHEN_IDLE = os.getenv("CHECK_STATE_WHEN_IDLE", "true").lower() == "true"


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
    default_state = {
        "car_parked": False,
        "door_open": False,
        "person_at_door": False,
        "last_updated": "",
    }
    if not VISION_STATE_FILE.exists():
        return default_state
    try:
        data = json.loads(VISION_STATE_FILE.read_text(encoding="utf-8"))
        return {
            "car_parked": bool(data.get("car_parked", False)),
            "door_open": bool(data.get("door_open", False)),
            "person_at_door": bool(data.get("person_at_door", False)),
            "last_updated": str(data.get("last_updated", "")),
        }
    except Exception:
        return default_state


def save_vision_state(state: dict[str, Any]) -> None:
    VISION_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def analyze_image_with_gemini(image_path: Path) -> dict[str, Any] | None:
    if not GEMINI_API_KEY:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    prompt = (
        "Hãy phân tích ảnh camera an ninh trước cửa nhà này và chỉ trả về JSON đúng cấu trúc:\n"
        '{"car_parked": true/false, "door_open": true/false, "person_at_door": true/false, "summary": "mô tả ngắn gọn 1 câu tiếng Việt"}\n'
        "Quy tắc:\n"
        "- car_parked = true nếu có xe ô tô đang đậu/dừng trước cửa hoặc trong sân (không tính xe máy/xe đạp).\n"
        "- door_open = true nếu cửa chính/cổng trước nhà đang mở (có thể nhìn thấy khoảng mở hoặc cánh cửa mở ra).\n"
        "- person_at_door = true nếu có người đang đứng, dừng lại hoặc tiếp cận ngay trước cửa/cổng nhà (không tính người đi bộ/chạy xe thoáng qua ngoài đường xa).\n"
        "- Nếu không chắc chắn, chọn false."
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                ]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.1,
        },
    }
    resp = requests.post(
        url,
        headers={"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"},
        json=payload,
        timeout=30,
    )
    resp.raise_for_status()
    body = resp.json()
    text = (
        body.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "")
        .strip()
    )
    if not text:
        return None
    parsed = json.loads(text)
    return {
        "car_parked": bool(parsed.get("car_parked", False)),
        "door_open": bool(parsed.get("door_open", False)),
        "person_at_door": bool(parsed.get("person_at_door", False)),
        "summary": str(parsed.get("summary", "")).strip(),
    }


def evaluate_state_events(
    prev_state: dict[str, Any], detected: dict[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    events: list[str] = []
    if detected["car_parked"] and not prev_state["car_parked"]:
        events.append("🚗 Có xe ô tô đậu trước cửa.")
    elif not detected["car_parked"] and prev_state["car_parked"]:
        events.append("🚗 Xe ô tô đã rời đi.")

    if detected["door_open"] and not prev_state["door_open"]:
        events.append("🚪 Phát hiện cửa đang mở.")
    elif not detected["door_open"] and prev_state["door_open"]:
        events.append("🚪 Cửa đã đóng lại.")

    if detected["person_at_door"] and not prev_state.get("person_at_door", False):
        events.append("👤 Có người đứng trước cửa.")
    elif not detected["person_at_door"] and prev_state.get("person_at_door", False):
        events.append("👤 Người trước cửa đã rời đi.")

    new_state = {
        "car_parked": detected["car_parked"],
        "door_open": detected["door_open"],
        "person_at_door": detected["person_at_door"],
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return events, new_state


def download_image(url: str, save_path: Path, retries: int = 6, delay: float = 2.0) -> bool:
    for attempt in range(1, retries + 1):
        resp = requests.get(url, timeout=30)
        if resp.status_code in (404, 403) and attempt < retries:
            print(f"  [WAIT] Ảnh đang được camera tải lên server (HTTP {resp.status_code}), thử lại lần {attempt}/{retries}...")
            time.sleep(delay)
            continue
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "image" not in content_type and len(resp.content) < 500:
            print(f"[WARN] Nội dung tải về không giống ảnh ({content_type}): {url}")
            return False
        save_path.write_bytes(resp.content)
        return True
    return False


def send_photo_to_zalo(image_path: Path, caption: str) -> bool:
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
    stats: dict[str, int] | None = None,
) -> None:
    alarm_time = alarm.get("localDate") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[SAVED] Đã lưu 1 ảnh cảnh báo mới | time={alarm_time}")

    if not (ZALO_BOT_TOKEN and ZALO_CHAT_ID):
        return

    if GEMINI_API_KEY:
        try:
            detected = analyze_image_with_gemini(image_path)
        except Exception as exc:
            print(f"[AI ERROR] Gemini phân tích lỗi: {type(exc).__name__}")
            if stats is not None:
                stats["ai_errors"] += 1
            return

        if not detected:
            print("[AI] Không nhận được kết quả hợp lệ từ Gemini.")
            if stats is not None:
                stats["ai_errors"] += 1
            return

        if stats is not None:
            stats["ai_checked"] += 1

        events, new_state = evaluate_state_events(vision_state, detected)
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
        print(f"[ZALO ERROR] Không gửi được ảnh về Zalo: {exc}")


def write_run_summary(stats: dict[str, int], vision_state: dict[str, Any]) -> None:
    car_status = "Đang có xe đậu" if vision_state.get("car_parked") else "Không có xe"
    door_status = "Đang mở" if vision_state.get("door_open") else "Đang đóng"
    person_status = "Đang có người đứng" if vision_state.get("person_at_door") else "Không có người"
    print(
        f"[SUMMARY] Cảnh báo mới: {stats['new_alarms']} | "
        f"AI kiểm tra: {stats['ai_checked']} | "
        f"Đạt yêu cầu: {stats['matched_events']} | "
        f"Bỏ qua: {stats['skipped']} | "
        f"Đã gửi Zalo: {stats['sent_zalo']}"
    )
    summary_path = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        md = (
            "### Báo cáo quét Imou\n\n"
            "| Mục | Số lượng / Trạng thái |\n"
            "| :--- | :--- |\n"
            f"| Cảnh báo mới từ Imou | **{stats['new_alarms']}** |\n"
            f"| Đã kiểm tra bằng Gemini AI | **{stats['ai_checked']}** |\n"
            f"| Đạt yêu cầu (xe/cửa/người đổi trạng thái) | **{stats['matched_events']}** |\n"
            f"| Bỏ qua (không liên quan) | **{stats['skipped']}** |\n"
            f"| Lỗi AI | **{stats['ai_errors']}** |\n"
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


def poll_once(
    client: ImouClient,
    seen: set[str],
    vision_state: dict[str, Any],
    stats: dict[str, int] | None = None,
) -> int:
    now = datetime.now()
    begin_dt = now - timedelta(minutes=LOOKBACK_MINUTES)
    begin_str = begin_dt.strftime("%Y-%m-%d %H:%M:%S")
    end_str = now.strftime("%Y-%m-%d %H:%M:%S")

    alarms = client.get_alarm_messages(DEVICE_ID, CHANNEL_ID, begin_str, end_str, count=30)
    new_count = 0

    for alarm in sorted(alarms, key=lambda a: str(a.get("time", ""))):
        alarm_id = str(alarm.get("alarmId", ""))
        if not alarm_id or alarm_id in seen:
            continue

        new_count += 1
        if stats is not None:
            stats["new_alarms"] += 1
        urls: list[str] = []
        pic_array = alarm.get("picurlArray") or []
        if isinstance(pic_array, list):
            urls.extend(u for u in pic_array if isinstance(u, str) and u.startswith("http"))
        thumb_url = alarm.get("thumbUrl")
        if not urls and isinstance(thumb_url, str) and thumb_url.startswith("http"):
            urls.append(thumb_url)

        if not urls and USE_SNAP_FALLBACK:
            print("[INFO] Cảnh báo không có ảnh đính kèm, thử chụp trực tiếp...")
            snap_url = client.capture_snapshot(DEVICE_ID, CHANNEL_ID)
            if snap_url:
                urls.append(snap_url)

        ts_label = str(alarm.get("localDate") or now.strftime("%Y-%m-%d %H:%M:%S"))
        ts_safe = ts_label.replace(":", "-").replace(" ", "_")

        if not urls:
            print(f"[WARN] Cảnh báo ({ts_label}) không lấy được URL ảnh.")
        else:
            # Nếu bật AI thì chỉ cần kiểm tra 1 ảnh đại diện cho mỗi cảnh báo để tiết kiệm quota
            selected_urls = urls[:1] if GEMINI_API_KEY else urls
            for idx, url in enumerate(selected_urls, start=1):
                out_file = OUTPUT_DIR / f"{ts_safe}_{alarm_id}_{idx}.jpg"
                try:
                    if download_image(url, out_file):
                        on_new_image(out_file, alarm, vision_state, stats)
                except Exception as exc:
                    print(f"[ERROR] Tải ảnh thất bại: {type(exc).__name__}")

        seen.add(alarm_id)

    if new_count > 0:
        save_seen_ids(seen)
    elif (
        GEMINI_API_KEY
        and CHECK_STATE_WHEN_IDLE
        and (
            vision_state.get("car_parked")
            or vision_state.get("door_open")
            or vision_state.get("person_at_door")
        )
    ):
        # Không có cảnh báo mới nhưng trước đó đang thấy xe đậu / cửa mở / có người -> chụp 1 ảnh kiểm tra lại
        print("[INFO] Đang có trạng thái xe đậu/cửa mở/có người, chụp 1 ảnh kiểm tra lại...")
        try:
            snap_url = client.capture_snapshot(DEVICE_ID, CHANNEL_ID)
            if snap_url:
                out_file = OUTPUT_DIR / f"state_check_{now.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
                if download_image(snap_url, out_file):
                    on_new_image(out_file, {"localDate": end_str}, vision_state, stats)
        except Exception as exc:
            print(f"[ERROR] Kiểm tra trạng thái bằng snapshot lỗi: {type(exc).__name__}")

    return new_count


def main() -> None:
    validate_config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = ImouClient(API_BASE, APP_ID, APP_SECRET)
    seen = load_seen_ids()
    vision_state = load_vision_state()
    run_once = os.getenv("RUN_ONCE", "false").lower() == "true"

    print(f"[START] Đang theo dõi cảnh báo camera (channel {CHANNEL_ID})")
    print(
        f"[START] AI lọc: {'BẬT (' + GEMINI_MODEL + ')' if GEMINI_API_KEY else 'TẮT'} | "
        f"Chế độ: {'1 lần (GitHub Actions)' if run_once else f'lặp mỗi {POLL_INTERVAL}s'}"
    )

    if run_once:
        stats = {
            "new_alarms": 0,
            "ai_checked": 0,
            "matched_events": 0,
            "skipped": 0,
            "ai_errors": 0,
            "sent_zalo": 0,
        }
        count = poll_once(client, seen, vision_state, stats)
        write_run_summary(stats, vision_state)
        print(f"[DONE] Đã xử lý {count} cảnh báo mới.")
        return

    while True:
        try:
            stats = {
                "new_alarms": 0,
                "ai_checked": 0,
                "matched_events": 0,
                "skipped": 0,
                "ai_errors": 0,
                "sent_zalo": 0,
            }
            count = poll_once(client, seen, vision_state, stats)
            if count == 0:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Không có cảnh báo mới.")
            else:
                write_run_summary(stats, vision_state)
        except Exception as exc:
            print(f"[ERROR] {exc}")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
