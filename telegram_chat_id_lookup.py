import argparse
import json
import os
import sys
import urllib.parse
import urllib.request


def parse_args():
    parser = argparse.ArgumentParser(description="Print recent Telegram chat IDs for your bot")
    parser.add_argument(
        "--token-env",
        default="TELEGRAM_BOT_TOKEN",
        help="Environment variable containing the Telegram bot token",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="How many recent updates to inspect",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    token = os.environ.get(args.token_env)
    if not token:
        print(f"Set {args.token_env} first.", file=sys.stderr)
        return 2

    payload = urllib.parse.urlencode({"timeout": 0, "limit": max(1, args.limit)}).encode("utf-8")
    request = urllib.request.Request(f"https://api.telegram.org/bot{token}/getUpdates", data=payload)

    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read().decode("utf-8")
    except Exception as exc:
        print(f"Telegram request failed: {exc}", file=sys.stderr)
        return 1

    parsed = json.loads(body)
    if not parsed.get("ok"):
        print(body, file=sys.stderr)
        return 1

    updates = parsed.get("result", [])
    if not updates:
        print("No recent updates found. Send a message to your bot from Telegram first.")
        return 0

    seen = set()
    for update in updates:
        message = update.get("message") or update.get("callback_query", {}).get("message")
        if not message:
            continue
        chat = message.get("chat", {})
        chat_id = chat.get("id")
        title = chat.get("title") or chat.get("username") or chat.get("first_name") or "unknown"
        key = (chat_id, title)
        if key in seen:
            continue
        seen.add(key)
        print(f"chat_id={chat_id} title={title}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
