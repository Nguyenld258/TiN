import json
import os
import sys

import requests
from dotenv import load_dotenv

load_dotenv()

ZALO_BOT_TOKEN = os.getenv("ZALO_BOT_TOKEN", "").strip()
ZALO_API_BASE = "https://bot-api.zaloplatforms.com"


def _call_zalo(method: str, payload: dict | None = None) -> dict:
    url = f"{ZALO_API_BASE}/bot{ZALO_BOT_TOKEN}/{method}"
    resp = requests.post(url, json=payload or {}, timeout=20)
    resp.raise_for_status()
    return resp.json()


def _sanitize_output(data: dict, secret: str = "") -> str:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if ZALO_BOT_TOKEN:
        text = text.replace(ZALO_BOT_TOKEN, "***")
    if secret:
        text = text.replace(secret, "***")
    return text


def main() -> None:
    if not ZALO_BOT_TOKEN:
        raise SystemExit(
            "Thiếu ZALO_BOT_TOKEN trong file .env.\n"
            "Hãy điền ZALO_BOT_TOKEN vào file .env trước khi chạy."
        )

    args = sys.argv[1:]
    if args == ["--info"]:
        res = _call_zalo("getWebhookInfo")
        print(_sanitize_output(res))
        return

    if args == ["--delete"]:
        res = _call_zalo("deleteWebhook")
        print(_sanitize_output(res))
        return

    if len(args) >= 2:
        webhook_url, secret_token = args[0].strip(), args[1].strip()
    elif len(args) == 0:
        webhook_url = os.getenv("ZALO_WEBHOOK_URL", "").strip()
        secret_token = os.getenv("ZALO_WEBHOOK_SECRET", "").strip()
    else:
        raise SystemExit(
            "Cách dùng:\n"
            "  python set_zalo_webhook.py <webhook_url> <secret_token>\n"
            "  python set_zalo_webhook.py              (đọc từ .env)\n"
            "  python set_zalo_webhook.py --info       (xem cấu hình hiện tại)\n"
            "  python set_zalo_webhook.py --delete     (xóa webhook)"
        )

    if not webhook_url.startswith("https://"):
        raise SystemExit("webhook_url phải bắt đầu bằng https://")
    if len(secret_token) < 8:
        raise SystemExit("secret_token nên dài tối thiểu 8 ký tự.")

    res = _call_zalo("setWebhook", {"url": webhook_url, "secret_token": secret_token})
    print(_sanitize_output(res, secret=secret_token))
    if res.get("ok") is True:
        print("\n=== ĐÃ CÀI WEBHOOK THÀNH CÔNG! ===")


if __name__ == "__main__":
    main()
