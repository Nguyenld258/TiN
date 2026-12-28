import json
from imou_fetch import API_BASE, APP_ID, APP_SECRET, CHANNEL_ID, DEVICE_ID, ImouClient


def main() -> None:
    print(f"API Base: {API_BASE}")
    print(f"Device ID in .env: {DEVICE_ID} (channel {CHANNEL_ID})")
    client = ImouClient(API_BASE, APP_ID, APP_SECRET)
    token = client.get_access_token()
    print(f"Token OK: {token[:10]}...")

    # 1. Thử liệt kê tất cả thiết bị thuộc tài khoản này
    print("\n--- 1. Danh sách thiết bị (deviceBaseList) ---")
    try:
        data = client.call_with_token(
            "deviceBaseList",
            {"bindId": -1, "limit": 20, "type": "bindAndShare", "needApInfo": "false"},
        )
        devices = data.get("deviceList") or []
        print(f"Tìm thấy {len(devices)} thiết bị:")
        for d in devices:
            print(f"  - deviceId={d.get('deviceId')} | name={d.get('name')} | status={d.get('status')}")
    except Exception as exc:
        print(f"Lỗi deviceBaseList: {exc}")

    # 2. Thử liệt kê theo deviceList (API cũ)
    print("\n--- 2. Danh sách thiết bị (deviceList) ---")
    try:
        data = client.call_with_token("deviceList", {"queryRange": "1-20"})
        devices = data.get("devices") or []
        print(f"Tìm thấy {len(devices)} thiết bị:")
        for d in devices:
            print(f"  - deviceId={d.get('deviceId')} | name={d.get('name')} | status={d.get('status')}")
    except Exception as exc:
        print(f"Lỗi deviceList: {exc}")

    # 3. Thử chụp ảnh trực tiếp (setDeviceSnapEnhanced)
    print(f"\n--- 3. Test chụp ảnh trực tiếp ({DEVICE_ID}) ---")
    try:
        url = client.capture_snapshot(DEVICE_ID, CHANNEL_ID)
        print(f"CHỤP THÀNH CÔNG! URL: {url}")
    except Exception as exc:
        print(f"Lỗi setDeviceSnapEnhanced: {exc}")


if __name__ == "__main__":
    main()
