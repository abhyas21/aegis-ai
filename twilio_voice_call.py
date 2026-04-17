import argparse
import base64
import json
import os
import sys
import urllib.parse
import urllib.request


def parse_args():
    parser = argparse.ArgumentParser(description="Place a guardian voice call through the Twilio Calls API")
    parser.add_argument("--to", required=True, help="Destination phone number in E.164 format")
    parser.add_argument(
        "--message",
        required=True,
        help="Short spoken message read to the guardian when the call connects",
    )
    parser.add_argument(
        "--time-limit",
        type=int,
        default=30,
        help="Maximum call duration in seconds",
    )
    parser.add_argument(
        "--account-sid-env",
        default="TWILIO_ACCOUNT_SID",
        help="Environment variable containing the Twilio account SID",
    )
    parser.add_argument(
        "--auth-token-env",
        default="TWILIO_AUTH_TOKEN",
        help="Environment variable containing the Twilio auth token",
    )
    parser.add_argument(
        "--from-number-env",
        default="TWILIO_FROM_NUMBER",
        help="Environment variable containing the Twilio caller ID number",
    )
    return parser.parse_args()


def xml_escape(text):
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def main():
    args = parse_args()
    account_sid = os.environ.get(args.account_sid_env)
    auth_token = os.environ.get(args.auth_token_env)
    from_number = os.environ.get(args.from_number_env)

    if not account_sid or not auth_token or not from_number:
        print(
            "Missing Twilio configuration. Set the environment variables "
            f"{args.account_sid_env}, {args.auth_token_env}, and {args.from_number_env}.",
            file=sys.stderr,
        )
        return 2

    twiml = (
        "<Response><Say voice=\"alice\">"
        f"{xml_escape(args.message)}"
        "</Say></Response>"
    )
    payload = urllib.parse.urlencode(
        {
            "To": args.to,
            "From": from_number,
            "Twiml": twiml,
            "TimeLimit": str(max(5, args.time_limit)),
        }
    ).encode("utf-8")

    auth_value = base64.b64encode(f"{account_sid}:{auth_token}".encode("utf-8")).decode("ascii")
    request = urllib.request.Request(
        f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Calls.json",
        data=payload,
        headers={
            "Authorization": f"Basic {auth_value}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8")
    except Exception as exc:
        print(f"Twilio call request failed: {exc}", file=sys.stderr)
        return 1

    parsed = json.loads(body)
    sid = parsed.get("sid")
    status = parsed.get("status")
    if not sid:
        print(body, file=sys.stderr)
        return 1

    print(f"Twilio call created: sid={sid} status={status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
