"""Sends the report to your phone through your Telegram bot."""
import datetime

import pandas as pd
import requests

import config


def format_report(top, model_metrics=None):
    lines = [f"Top {len(top)} NSE stocks for next day - {datetime.date.today():%d-%m-%Y}", ""]
    for i, r in top.iterrows():
        up = f"P(up) {r['UpProb%']:.0f}%" if pd.notna(r["UpProb%"]) else "P(up) n/a"
        pats = f" | {r['Patterns']}" if r["Patterns"] else ""
        lines.append(f"{i + 1}. {r['Symbol']}  Rs {r['Close']}  ({r['Change%']:+.2f}%)  "
                     f"score {r['Score']}  {up}{pats}")
    if model_metrics:
        lines += ["", f"Model test accuracy: {model_metrics['accuracy'] * 100:.1f}% "
                      f"(AUC {model_metrics['auc']:.3f})"]
    lines += ["", "Probabilities are estimates with small edges. Not investment advice."]
    return "\n".join(lines)


def send_message(text):
    token, chat = config.TELEGRAM_BOT_TOKEN, config.TELEGRAM_CHAT_ID
    if "PASTE" in token or "PASTE" in chat:
        print("Telegram not set up yet. Add your token and chat id in config.py.")
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat, "text": text}, timeout=30,
        )
        if not r.ok:
            print(f"Telegram error: {r.text}")
        return r.ok
    except Exception as e:
        print(f"Telegram failed: {e}")
        return False
