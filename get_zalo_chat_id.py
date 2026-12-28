import json
import os
import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("ZALO_BOT_TOKEN", "").strip()
if not TOKEN:
    raise SystemExit(
        "Chưa có ZALO_BOT_TOKEN trong file .env.\n"
        "Hãy thêm dòng ZALO_BOT_TOKEN=<token_của_bạn> vào file .env rồi chạy lại."
    )

url = f"https://bot-api.zaloplatforms.com/bot{TOKEN}/getUpdates"
print("Đang chờ tin nhắn từ Zalo Bot (tối đa ~60 giây)...")
print("=> Bây giờ bạn mở Zalo trên điện thoại và nhắn 'hi' cho bot nhé!")

data = {}
for attempt in range(1, 7):
    resp = requests.post(url, json={"timeout": 10}, timeout=20)
    data = resp.json()
    if data.get("ok") is True and data.get("result"):
        break
    if data.get("error_code") == 408:
        print(f"  [Lần {attempt}/6] Chưa thấy tin nhắn mới, đang chờ tiếp...")
        continue
    print(f"HTTP {resp.status_code}")
    break

print("\n--- Phản hồi từ Zalo ---")
print(json.dumps(data, ensure_ascii=False, indent=2))

# Tự tìm chat_id phổ biến trong response
chat_ids = set()


def find_chat_ids(obj):
    if isinstance(obj, dict):
        if "chat" in obj and isinstance(obj["chat"], dict) and obj["chat"].get("id"):
            chat_ids.add(str(obj["chat"]["id"]))
        if "chat_id" in obj and obj["chat_id"]:
            chat_ids.add(str(obj["chat_id"]))
        for v in obj.values():
            find_chat_ids(v)
    elif isinstance(obj, list):
        for item in obj:
            find_chat_ids(item)


find_chat_ids(data)
if chat_ids:
    print("\n=== CHAT ID TÌM THẤY ===")
    for cid in sorted(chat_ids):
        print(f"ZALO_CHAT_ID={cid}")
    print("Hãy copy dòng trên dán vào file .env!")
else:
    print("\nChưa thấy chat_id. Hãy nhắn thêm 1 tin cho bot trên Zalo rồi chạy lại: python get_zalo_chat_id.py")
