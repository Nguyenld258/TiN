from datetime import datetime
from pathlib import Path

from imou_fetch import (
    API_BASE,
    APP_ID,
    APP_SECRET,
    CHANNEL_ID,
    DEVICE_ID,
    OUTPUT_DIR,
    ZALO_BOT_TOKEN,
    ZALO_CHAT_ID,
    ImouClient,
    download_image,
    send_photo_to_zalo,
    validate_config,
)


def main() -> None:
    validate_config()
    if not ZALO_BOT_TOKEN or not ZALO_CHAT_ID:
        raise SystemExit("Thiếu ZALO_BOT_TOKEN hoặc ZALO_CHAT_ID trong file .env!")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = ImouClient(API_BASE, APP_ID, APP_SECRET)

    print(f"[1/3] Đang chụp thử 1 ảnh từ camera {DEVICE_ID}...")
    snap_url = client.capture_snapshot(DEVICE_ID, CHANNEL_ID)
    if not snap_url:
        raise SystemExit("Không lấy được URL ảnh snapshot từ Imou.")

    out_file = OUTPUT_DIR / "test_snap.jpg"
    print(f"[2/3] Đang tải ảnh về {out_file}...")
    download_image(snap_url, out_file)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    caption = f"[TEST] Ảnh chụp thử từ camera Imou ({DEVICE_ID})\nThời gian: {now_str}"
    print("[3/3] Đang gửi ảnh về Zalo...")
    send_photo_to_zalo(out_file, caption)
    print("\n=== THÀNH CÔNG! Mở Zalo trên điện thoại kiểm tra nhé! ===")


if __name__ == "__main__":
    main()
