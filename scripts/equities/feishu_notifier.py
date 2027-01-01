"""Feishu (Lark) Custom Bot Webhook notifier for MyQuant daily live signals & execution reports.

Reads `FEISHU_WEBHOOK_URL` (and optional `FEISHU_WEBHOOK_SECRET` for HMAC-SHA256 signing)
strictly from environment variables or CLI flags; never hardcodes secrets.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import time
from typing import Any

import pandas as pd
import requests

BJT = timezone(timedelta(hours=8))

REGIME_CARD_COLORS: dict[str, str] = {
    "ALL_WEATHER_VOL_TARGET": "green",
    "ALL_WEATHER_HOLD": "blue",
    "STATIC_ALL_WEATHER": "green",
    "PARSIMONIOUS_EQUITY": "green",
    "NORMAL_EQUITY": "green",
    "BEAR_LIQ_FAST_EXIT": "blue",
    "FROZEN_LIQ_SHIELD": "orange",
    "FROZEN_LIQ_HALF": "orange",
    "BEAR_SHIELD": "orange",
    "APRIL_SHIELD": "orange",
    "ERROR": "red",
}


def compute_feishu_signature(timestamp_sec: int, secret: str) -> str:
    """Compute Feishu Custom Bot HMAC-SHA256 signature for `timestamp\\nsecret`."""
    string_to_sign = f"{timestamp_sec}\n{secret}".encode("utf-8")
    digest = hmac.new(string_to_sign, b"", digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def build_daily_signal_card(
    signal_summary: dict[str, Any],
    target_df: pd.DataFrame | None = None,
    *,
    execution_report: dict[str, Any] | None = None,
    title_prefix: str = "MyQuant A-Share Daily Report",
) -> dict[str, Any]:
    """Build a structured Feishu interactive card payload summarizing signals and execution."""
    sig_date = str(signal_summary.get("signal_date", "N/A"))
    regime = str(signal_summary.get("regime", "UNKNOWN"))
    liq_mode = str(signal_summary.get("effective_liquidity_mode", "N/A"))
    margin_fresh = bool(signal_summary.get("latest_margin_fresh", False))
    sel_mode = str(signal_summary.get("selection_mode", "N/A"))
    capital = float(signal_summary.get("effective_capital", 0.0))
    eq_w = float(signal_summary.get("equity_weight_sum", 0.0))
    sh_w = float(signal_summary.get("shield_weight_sum", 0.0))
    liq_warns = list(signal_summary.get("liquidity_warnings") or [])

    template_color = REGIME_CARD_COLORS.get(regime, "blue")
    now_bjt = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S BJT")

    md_lines: list[str] = [
        f"**Signal Date**: `{sig_date}`  |  **Regime**: `{regime}`",
        f"**Margin Mode**: `{liq_mode}` (fresh=`{margin_fresh}`)  |  **Selector**: `{sel_mode}`",
        f"**Capital**: `{capital:,.2f}` RMB  |  **Allocation**: Equity `{eq_w * 100:.1f}%` / Shield `{sh_w * 100:.1f}%`",
    ]
    if "is_rebalance_day" in signal_summary:
        rb_day = bool(signal_summary.get("is_rebalance_day"))
        rb_ev = int(signal_summary.get("rebalance_every_days", 1))
        eq_bud = float(signal_summary.get("equity_risk_budget", eq_w))
        md_lines.append(
            f"**Rebalance**: `{'ACTIVE' if rb_day else 'HOLD'}` (every `{rb_ev}d`)  |  "
            f"**Vol-Target Budget**: `{eq_bud * 100:.1f}%`"
        )

    if execution_report:
        dry_tag = "DRY-RUN" if execution_report.get("dry_run") else "LIVE-SIM"
        acct = execution_report.get("account_after") or execution_report.get("account_before") or {}
        if acct:
            nav = float(acct.get("nav", capital))
            avail = float(acct.get("available", 0.0))
            pnl = float(acct.get("pnl", 0.0))
            comm = float(acct.get("cum_commission", 0.0))
            md_lines.append(
                f"**gmtrade [{dry_tag}]**: NAV `{nav:,.2f}` | Cash `{avail:,.2f}` | "
                f"PnL `{pnl:+,.2f}` | CumFee `{comm:,.2f}`"
            )
        sells = execution_report.get("sell_orders") or []
        buys = execution_report.get("buy_orders") or []
        skips = execution_report.get("skipped") or []
        errors = execution_report.get("errors") or []
        if errors:
            template_color = "red"
        sell_txt = ", ".join(f"{o['symbol']}({o['volume']})" for o in sells) if sells else "None"
        buy_txt = ", ".join(f"{o['symbol']}({o['volume']})" for o in buys) if buys else "None"
        md_lines.append(f"**SELL ({len(sells)})**: {sell_txt}")
        md_lines.append(f"**BUY ({len(buys)})**: {buy_txt}")
        if skips:
            md_lines.append(f"**SKIPPED**: {'; '.join(str(x) for x in skips[:6])}")
        if errors:
            md_lines.append(f"**ERRORS**: {'; '.join(str(x) for x in errors[:5])}")
    else:
        diff = signal_summary.get("diff_vs_account") or signal_summary.get("diff_vs_prev_csv") or {}
        sells_l = diff.get("sell") or []
        buys_l = diff.get("buy") or []
        md_lines.append(f"**Diff SELL ({len(sells_l)})**: {', '.join(sells_l) if sells_l else 'None'}")
        md_lines.append(f"**Diff BUY ({len(buys_l)})**: {', '.join(buys_l) if buys_l else 'None'}")

    if liq_warns:
        md_lines.append(f"**ADV Warn (>5%)**: {', '.join(liq_warns)}")

    elements: list[dict[str, Any]] = [
        {"tag": "markdown", "content": "\n".join(md_lines)},
    ]

    if target_df is not None and not target_df.empty:
        # Always list defensive macro ETFs first so a 50-stock equity sleeve never truncates Bond/Gold ETFs
        if "asset_class" in target_df.columns:
            etf_df = target_df[target_df["asset_class"].astype(str) == "macro_etf"]
            eq_df = target_df[target_df["asset_class"].astype(str) != "macro_etf"]
            ordered_df = pd.concat([etf_df, eq_df], ignore_index=True)
        else:
            ordered_df = target_df
        rows_txt: list[str] = [f"**Target Portfolio ({len(ordered_df)} positions)**:"]
        max_show = 60
        for _, r in ordered_df.head(max_show).iterrows():
            sym = str(r.get("symbol", ""))
            cls = str(r.get("asset_class", ""))
            w = float(r.get("target_weight", 0.0)) * 100.0
            sh = int(r["est_shares"]) if ("est_shares" in r and pd.notna(r["est_shares"])) else 0
            rows_txt.append(f"- `{sym}` ({cls}): **{w:.2f}%** (~{sh} sh)")
        if len(ordered_df) > max_show:
            rows_txt.append(f"- ... (+{len(ordered_df) - max_show} more positions in CSV)")
        elements.append({"tag": "hr"})
        elements.append({"tag": "markdown", "content": "\n".join(rows_txt)})

    elements.append(
        {
            "tag": "note",
            "elements": [{"tag": "plain_text", "content": f"Generated at {now_bjt} | MyQuant Automated Pipeline"}],
        }
    )

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"{title_prefix} | {sig_date} [{regime}]"},
                "template": template_color,
            },
            "elements": elements,
        },
    }


def build_alert_card(title: str, message: str, *, color: str = "blue") -> dict[str, Any]:
    """Build a concise Feishu interactive alert card."""
    now_bjt = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S BJT")
    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": color,
            },
            "elements": [
                {"tag": "markdown", "content": message},
                {"tag": "note", "elements": [{"tag": "plain_text", "content": f"Sent at {now_bjt}"}]},
            ],
        },
    }


def send_feishu_payload(
    webhook_url: str,
    payload: dict[str, Any],
    *,
    secret: str = "",
    timeout: float = 10.0,
) -> dict[str, Any]:
    """POST a signed or unsigned Feishu webhook payload and return parsed response JSON."""
    url = str(webhook_url).strip()
    if not url:
        raise ValueError("Feishu webhook URL is empty.")
    body = dict(payload)
    if secret.strip():
        ts = int(time.time())
        body["timestamp"] = str(ts)
        body["sign"] = compute_feishu_signature(ts, secret.strip())

    resp = requests.post(url, json=body, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    code = data.get("code", data.get("StatusCode", 0))
    if code not in (0, "0", None):
        raise RuntimeError(f"Feishu webhook returned error code={code}: {data}")
    return data


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Send MyQuant daily signal & execution card to Feishu webhook.")
    p.add_argument("--webhook-url", default=os.environ.get("FEISHU_WEBHOOK_URL", ""))
    p.add_argument("--webhook-secret", default=os.environ.get("FEISHU_WEBHOOK_SECRET", ""))
    p.add_argument("--summary-json", type=Path, default=None, help="Path to latest_signal_summary.json")
    p.add_argument("--target-csv", type=Path, default=None, help="Path to latest_target_weights.csv")
    p.add_argument("--execution-json", type=Path, default=None, help="Optional path to gmtrade_execution_report.json")
    p.add_argument("--title", default=None, help="Custom alert title (when not using --summary-json)")
    p.add_argument("--message", default=None, help="Custom markdown message (when not using --summary-json)")
    p.add_argument("--color", default="blue", choices=("blue", "green", "orange", "red", "grey"))
    p.add_argument("--dry-run", action="store_true", help="Print payload JSON without sending HTTP request.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.summary_json is not None:
        summary = json.loads(args.summary_json.read_text(encoding="utf-8"))
        target_df = pd.read_csv(args.target_csv) if (args.target_csv and args.target_csv.exists()) else None
        exec_rep = (
            json.loads(args.execution_json.read_text(encoding="utf-8"))
            if (args.execution_json and args.execution_json.exists())
            else None
        )
        payload = build_daily_signal_card(summary, target_df, execution_report=exec_rep)
    elif args.title and args.message:
        payload = build_alert_card(args.title, args.message, color=args.color)
    else:
        raise SystemExit("Provide either --summary-json or both --title and --message.")

    if args.dry_run:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if not args.webhook_url.strip():
        print("[INFO] FEISHU_WEBHOOK_URL is not configured; skipping Feishu notification.", flush=True)
        return

    res = send_feishu_payload(args.webhook_url, payload, secret=args.webhook_secret)
    print(f"[FEISHU] Notification delivered successfully: {res}", flush=True)


if __name__ == "__main__":
    main()
