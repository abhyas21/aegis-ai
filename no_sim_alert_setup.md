# No-SIM Emergency Alert Setup

This setup uses the Raspberry Pi's internet connection instead of `SIM800L`.

What it does:

- `detect.py` watches for real danger events.
- When danger is detected, the Pi sends a Telegram alert to the protected user's phone.
- The user gets two buttons: `I am safe` or `Need help`.
- If the user does not respond before the timeout, the Pi escalates to the guardian.
- The guardian can receive a Telegram alert and an optional internet-based phone call.
- A local live-view link is included in the alert message.

## 1. Connect The Pi To The Internet

Use one of these:

- Wi-Fi
- phone hotspot
- ethernet

Without internet, this no-SIM flow cannot send notifications.

## 2. Create A Telegram Bot

1. Open Telegram and talk to `@BotFather`.
2. Create a new bot.
3. Copy the bot token.
4. On the Pi:

```bash
export TELEGRAM_BOT_TOKEN="paste_your_bot_token_here"
```

## 3. Find The Telegram Chat IDs

1. Send any message from the protected user's phone to the bot.
2. Send any message from the guardian's phone to the bot.
3. On the Pi, run:

```bash
python3 /home/abhyas/yolo/telegram_chat_id_lookup.py
```

4. Note the `chat_id` values for:

- the protected user
- the guardian

## 4. Optional Guardian Call Without SIM800L

If you want an actual phone call without `SIM800L`, use an internet call provider such as Twilio.

Set these environment variables:

```bash
export TWILIO_ACCOUNT_SID="your_account_sid"
export TWILIO_AUTH_TOKEN="your_auth_token"
export TWILIO_FROM_NUMBER="+15551234567"
```

The project includes:

- [twilio_voice_call.py](/home/abhyas/yolo/twilio_voice_call.py)

## 5. Run The Project

Replace the chat IDs and guardian phone number with your own values:

```bash
python3 /home/abhyas/yolo/detect.py \
  --model /home/abhyas/yolo/yolov8n-seg.pt \
  --danger-motor-pin 17 \
  --user-alert-chat-id 111111111 \
  --guardian-alert-chat-id 222222222 \
  --guardian-phone +911234567890 \
  --guardian-call-command "python3 /home/abhyas/yolo/twilio_voice_call.py --to {guardian_phone} --message Emergency for {subject_name}. {escalation_reason}. Open {stream_url}" \
  --ack-timeout 30 \
  --incident-cooldown 90 \
  --stream-port 8081 \
  --gps-port /dev/ttyS0 \
  --gps-baud 9600 \
  --gps-timeout 4 \
  --subject-name Abhyas
```

## 6. What Happens During A Real Incident

1. `detect.py` detects a real danger event.
2. The motor runs if `GPIO17` is configured.
3. The Pi reads GPS if available.
4. The Pi starts or updates the live-view server.
5. The Pi sends a Telegram message to the protected user.
6. The user presses:

- `I am safe` to close the incident
- `Need help` to escalate immediately

7. If the user does not respond before `--ack-timeout`, the Pi escalates.
8. The guardian receives:

- a Telegram alert
- a live-view link
- a map link if GPS is available
- an optional phone call if `--guardian-call-command` is configured

## 7. Live Video Link

The live-view link is local to the Pi's network, for example:

```text
http://192.168.29.10:8081/
```

This works best when:

- the Pi and the phone are on the same Wi-Fi or hotspot

If you need the live video outside the local network, you will need a tunnel, VPN, or public streaming service.

## 8. Stop The Project

Press `q` in the camera window.
