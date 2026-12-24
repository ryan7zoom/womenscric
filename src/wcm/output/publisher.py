"""Private mobile-friendly output publisher: static HTML/JSON + optional Telegram bot push."""

from __future__ import annotations

import html
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


def write_static_bundle(payload: dict[str, Any], dist_dir: Path | str) -> tuple[Path, Path]:
    """Write `latest.json` and mobile-first `index.html` into `dist_dir`."""
    out_dir = Path(dist_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "latest.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    title = html.escape(str(payload.get("match_label", "WCM Projection")))
    fmt = html.escape(str(payload.get("match_format", "t20i")).upper())
    mean = payload.get("innings1_mean", "-")
    sd = payload.get("innings1_sd", "-")
    venue = html.escape(str(payload.get("venue", "-")))
    weather = html.escape(str(payload.get("weather_label", "Sunny/Dry")))
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    phases_rows = ""
    for phase, val in (payload.get("phase_projections") or {}).items():
        phases_rows += f"<tr><td>{html.escape(str(phase))}</td><td><strong>{html.escape(str(val))}</strong></td></tr>\n"

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 16px; background: #0f172a; color: #f1f5f9; }}
    .card {{ max-width: 520px; margin: 0 auto; background: #1e293b; border-radius: 14px; padding: 18px; box-shadow: 0 8px 24px rgba(0,0,0,.35); }}
    .badge {{ display: inline-block; background: #38bdf8; color: #0f172a; font-weight: 700; font-size: 12px; padding: 3px 8px; border-radius: 999px; }}
    h1 {{ font-size: 20px; margin: 10px 0 6px; }}
    .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 14px; }}
    .kpi {{ display: flex; gap: 12px; margin-bottom: 14px; }}
    .kpi div {{ flex: 1; background: #0f172a; padding: 12px; border-radius: 10px; text-align: center; }}
    .kpi .val {{ font-size: 24px; font-weight: 700; color: #38bdf8; }}
    .kpi .lbl {{ font-size: 11px; color: #94a3b8; margin-top: 2px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 8px 6px; border-bottom: 1px solid #334155; text-align: left; }}
    .footer {{ margin-top: 12px; font-size: 11px; color: #64748b; text-align: right; }}
  </style>
</head>
<body>
  <main class="card">
    <span class="badge">{fmt}</span>
    <h1>{title}</h1>
    <div class="meta">{venue} &bull; {weather}</div>
    <div class="kpi">
      <div><div class="val">{html.escape(str(mean))}</div><div class="lbl">Proj 1st Inn Total</div></div>
      <div><div class="val">&plusmn;{html.escape(str(sd))}</div><div class="lbl">Std Dev</div></div>
    </div>
    <table>
      <thead><tr><th>Phase</th><th>Projected Runs</th></tr></thead>
      <tbody>{phases_rows}</tbody>
    </table>
    <div class="footer">Updated {generated_at}</div>
  </main>
</body>
</html>
"""
    html_path = out_dir / "index.html"
    html_path.write_text(html_doc, encoding="utf-8")
    return json_path, html_path


def send_telegram_message(text: str, timeout_seconds: int = 10) -> bool:
    """Send a concise message to a private Telegram chat if secrets are configured."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        return True
    except requests.RequestException:
        return False
