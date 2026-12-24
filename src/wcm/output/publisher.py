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
    elapsed_ms = payload.get("elapsed_ms", "")
    fallback_note = html.escape(str(payload.get("venue_fallback_note", "")))
    confidence = str(payload.get("confidence_level", "high")).lower()
    confidence_flags = payload.get("confidence_flags") or []
    conf_color = {"high": "#22c55e", "medium": "#f59e0b", "low": "#ef4444"}.get(confidence, "#94a3b8")
    conf_badge = f"<span class='badge' style='background:{conf_color};margin-left:6px;'>CONF: {html.escape(confidence.upper())}</span>"
    flags_line = ""
    if confidence_flags:
        joined = ", ".join(html.escape(str(f)) for f in confidence_flags)
        flags_line = f"<div class='meta' style='margin-top:6px;color:#fcd34d;'>Flags: {joined}</div>"
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    phases_rows = ""
    for phase, val in (payload.get("phase_projections") or {}).items():
        phases_rows += f"<tr><td>{html.escape(str(phase))}</td><td><strong>{html.escape(str(val))}</strong></td></tr>\n"

    ou_rows = ""
    for row in payload.get("ou_curve") or []:
        ou_rows += (
            f"<tr>"
            f"<td>{html.escape(str(row.get('line')))}</td>"
            f"<td>{row.get('over_prob', 0) * 100:.1f}% ({row.get('over_fair_odds', '-')})</td>"
            f"<td>{row.get('under_prob', 0) * 100:.1f}% ({row.get('under_fair_odds', '-')})</td>"
            f"</tr>\n"
        )

    ou_section = ""
    if ou_rows:
        ou_section = (
            "<h2>Over / Under Fair Odds</h2>"
            "<table><thead><tr><th>Line</th><th>Over (Fair)</th><th>Under (Fair)</th></tr></thead>"
            f"<tbody>{ou_rows}</tbody></table>"
        )

    market_section = ""
    m = payload.get("market_eval")
    if isinstance(m, dict):
        side = html.escape(str(m.get("recommended_side", "pass")).upper())
        stake_pct = float(m.get("recommended_stake_pct", 0.0)) * 100.0
        edge_pct = float(m.get("edge_pct", 0.0)) * 100.0
        market_section = (
            "<h2>Market Check (Vig Removed)</h2>"
            f"<div class='note'>Line <strong>{m.get('line')}</strong> &bull; "
            f"Fair Odds {m.get('novig_over_odds')} / {m.get('novig_under_odds')} "
            f"(vig {float(m.get('overround', 0)) * 100:.2f}%)<br>"
            f"Signal: <strong>{side}</strong> &bull; Edge {edge_pct:+.2f}% &bull; "
            f"Stake <strong>{stake_pct:.2f}%</strong> ({html.escape(str(m.get('staking_method', '')))})</div>"
        )

    notes_html = ""
    notes = payload.get("notes") or []
    if notes:
        items = "".join(f"<li>{html.escape(str(n))}</li>" for n in notes)
        notes_html = f"<ul class='notes'>{items}</ul>"

    runtime_note = f" &bull; {elapsed_ms} ms" if elapsed_ms != "" else ""

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 16px; background: #0f172a; color: #f1f5f9; }}
    .card {{ max-width: 560px; margin: 0 auto; background: #1e293b; border-radius: 14px; padding: 18px; box-shadow: 0 8px 24px rgba(0,0,0,.35); }}
    .badge {{ display: inline-block; background: #38bdf8; color: #0f172a; font-weight: 700; font-size: 12px; padding: 3px 8px; border-radius: 999px; }}
    h1 {{ font-size: 20px; margin: 10px 0 6px; }}
    h2 {{ font-size: 14px; text-transform: uppercase; letter-spacing: .04em; color: #94a3b8; margin: 16px 0 6px; }}
    .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 14px; }}
    .kpi {{ display: flex; gap: 12px; margin-bottom: 14px; }}
    .kpi div {{ flex: 1; background: #0f172a; padding: 12px; border-radius: 10px; text-align: center; }}
    .kpi .val {{ font-size: 24px; font-weight: 700; color: #38bdf8; }}
    .kpi .lbl {{ font-size: 11px; color: #94a3b8; margin-top: 2px; }}
    .note {{ background: #0f172a; padding: 10px 12px; border-radius: 8px; font-size: 13px; line-height: 1.5; }}
    .notes {{ font-size: 12px; color: #fcd34d; padding-left: 18px; margin: 12px 0 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 8px 6px; border-bottom: 1px solid #334155; text-align: left; }}
    .footer {{ margin-top: 14px; font-size: 11px; color: #64748b; text-align: right; }}
  </style>
</head>
<body>
  <main class="card">
    <span class="badge">{fmt}</span>{conf_badge}
    <h1>{title}</h1>
    <div class="meta">{venue} &bull; {weather}</div>
    {flags_line}
    <div class="kpi">
      <div><div class="val">{html.escape(str(mean))}</div><div class="lbl">Proj 1st Inn Total</div></div>
      <div><div class="val">&plusmn;{html.escape(str(sd))}</div><div class="lbl">Std Dev</div></div>
    </div>
    {f"<div class='meta'>{fallback_note}</div>" if fallback_note else ""}
    <h2>Phase Projections</h2>
    <table>
      <thead><tr><th>Phase</th><th>Projected Runs</th></tr></thead>
      <tbody>{phases_rows}</tbody>
    </table>
    {ou_section}
    {market_section}
    {notes_html}
    <div class="footer">Updated {generated_at}{runtime_note}</div>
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
