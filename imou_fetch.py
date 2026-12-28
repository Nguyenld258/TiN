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

ZALO_BOT_TOKEN = os.getenv("ZALO_BOT_TOKEN", "").strip()
ZALO_CHAT_ID = os.getenv("ZALO_CHAT_ID", "").strip()
ZALO_API_BASE = "https://bot-api.zaloplatforms.com"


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
    print(f"[ZALO] Đã gửi ảnh thành công: {image_path.name}")
    return True


def on_new_image(image_path: Path, alarm: dict[str, Any]) -> None:
    alarm_id = alarm.get("alarmId")
    alarm_time = alarm.get("localDate") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[SAVED] {image_path} | alarmId={alarm_id} | time={alarm_time}")

    if ZALO_BOT_TOKEN and ZALO_CHAT_ID:
        caption = f"Cảnh báo Imou ({DEVICE_ID})\nThời gian: {alarm_time}\nMã cảnh báo: {alarm_id}"
        try:
            send_photo_to_zalo(image_path, caption)
        except Exception as exc:
            print(f"[ZALO ERROR] Không gửi được ảnh về Zalo: {exc}")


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


def poll_once(client: ImouClient, seen: set[str]) -> int:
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
        urls: list[str] = []
        pic_array = alarm.get("picurlArray") or []
        if isinstance(pic_array, list):
            urls.extend(u for u in pic_array if isinstance(u, str) and u.startswith("http"))
        thumb_url = alarm.get("thumbUrl")
        if not urls and isinstance(thumb_url, str) and thumb_url.startswith("http"):
            urls.append(thumb_url)

        if not urls and USE_SNAP_FALLBACK:
            print(f"[INFO] alarmId={alarm_id} không có ảnh đính kèm, thử chụp trực tiếp...")
            snap_url = client.capture_snapshot(DEVICE_ID, CHANNEL_ID)
            if snap_url:
                urls.append(snap_url)

        ts_label = str(alarm.get("localDate") or now.strftime("%Y-%m-%d %H:%M:%S"))
        ts_safe = ts_label.replace(":", "-").replace(" ", "_")

        if not urls:
            print(f"[WARN] alarmId={alarm_id} ({ts_label}) không lấy được URL ảnh.")
        else:
            for idx, url in enumerate(urls, start=1):
                out_file = OUTPUT_DIR / f"{ts_safe}_{alarm_id}_{idx}.jpg"
                try:
                    if download_image(url, out_file):
                        on_new_image(out_file, alarm)
                except Exception as exc:
                    print(f"[ERROR] Tải ảnh thất bại ({url}): {exc}")

        seen.add(alarm_id)

    if new_count > 0:
        save_seen_ids(seen)
    return new_count


def main() -> None:
    validate_config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = ImouClient(API_BASE, APP_ID, APP_SECRET)
    seen = load_seen_ids()
    run_once = os.getenv("RUN_ONCE", "false").lower() == "true"

    print(f"[START] Đang theo dõi cảnh báo camera {DEVICE_ID} (channel {CHANNEL_ID})")
    print(f"[START] API Base: {API_BASE} | Chế độ: {'1 lần (GitHub Actions)' if run_once else f'lặp mỗi {POLL_INTERVAL}s'}")

    if run_once:
        count = poll_once(client, seen)
        print(f"[DONE] Đã xử lý {count} cảnh báo mới.")
        return

    while True:
        try:
            count = poll_once(client, seen)
            if count == 0:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Không có cảnh báo mới.")
        except Exception as exc:
            print(f"[ERROR] {exc}")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
