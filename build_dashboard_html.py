"""Assemble the self-contained interactive HTML dashboard.

Reads the prepared CSVs from ``datalens_data`` and injects a compact JSON
payload, an inline copy of Plotly.js and the application script into
``dashboard_template.html``.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "datalens_data"
TEMPLATE = HERE / "dashboard_template.html"
APP_JS = HERE / "dashboard_app.js"
OUT = DATA_DIR / "dashboard.html"


def clean(value):
    """Convert numpy/pandas scalars and NaN to JSON-safe Python values."""
    if value is None:
        return None
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 10)
    if hasattr(value, "item"):
        value = value.item()
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return value
    return value


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def build_payload() -> dict:
    sessions = pd.read_csv(DATA_DIR / "ab_sessions.csv", dtype={"session_date": str})
    sessions = sessions[sessions["ab_group"].isin(["A", "B"])].copy()
    sessions = sessions.sort_values(["session_date", "session_uid"], kind="stable").reset_index(drop=True)

    dates = sorted(sessions["session_date"].unique().tolist())
    cities = sorted(sessions["city"].dropna().unique().tolist())
    devices = sorted(sessions["device"].dropna().unique().tolist())
    ages = sorted(sessions["age_group"].dropna().unique().tolist())
    users = sorted(sessions["user_id"].dropna().unique().tolist())

    date_pos = {value: i for i, value in enumerate(dates)}
    city_pos = {value: i for i, value in enumerate(cities)}
    device_pos = {value: i for i, value in enumerate(devices)}
    age_pos = {value: i for i, value in enumerate(ages)}
    user_pos = {value: i for i, value in enumerate(users)}

    payload_sessions = {
        "d": sessions["session_date"].map(date_pos).astype(int).tolist(),
        "g": sessions["ab_group"].map({"A": 0, "B": 1}).astype(int).tolist(),
        "c": sessions["city"].map(city_pos).astype(int).tolist(),
        "v": sessions["device"].map(device_pos).astype(int).tolist(),
        "a": sessions["age_group"].map(age_pos).astype(int).tolist(),
        "t": sessions["has_transaction"].fillna(0).astype(int).tolist(),
        "u": sessions["user_id"].map(user_pos).astype(int).tolist(),
    }

    traffic = pd.read_csv(DATA_DIR / "traffic_daily_forecast.csv", dtype={"event_dt": str})
    traffic = traffic.sort_values("event_dt").reset_index(drop=True)
    forecast_rows = []
    for row in traffic.to_dict("records"):
        forecast_rows.append(
            {
                "d": row["event_dt"],
                "fact": clean(row.get("visits_fact")),
                "model": clean(row.get("visits_model")),
                "forecast": clean(row.get("forecast")),
                "lo": clean(row.get("ci_low")),
                "hi": clean(row.get("ci_high")),
                "is_forecast": bool(int(row.get("is_forecast") or 0)),
                "dow": int(row.get("day_of_week") or 1),
            }
        )

    tests = records(pd.read_csv(DATA_DIR / "stat_tests.csv"))
    models = records(pd.read_csv(DATA_DIR / "forecast_model_summary.csv"))

    start = pd.Timestamp(dates[0])
    end = pd.Timestamp(dates[-1])
    week1_end = min(start + pd.Timedelta(days=6), end)
    presets = [{"key": "all", "label": "Весь", "from": dates[0], "to": dates[-1]}]
    presets.append(
        {"key": "w1", "label": "1-я нед.", "from": dates[0], "to": week1_end.strftime("%Y-%m-%d")}
    )
    if week1_end < end:
        presets.append(
            {
                "key": "w2",
                "label": "2-я нед.",
                "from": (week1_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "to": dates[-1],
            }
        )

    meta = {
        "generated_at": datetime.now().strftime("%d.%m.%Y %H:%M"),
        "dates": dates,
        "cities": cities,
        "devices": devices,
        "ages": ages,
        "users": users,
        "groups": ["A", "B"],
        "test_period": {"from": dates[0], "to": dates[-1]},
        "period_presets": presets,
        "totals": {
            "users": int(sessions["user_id"].nunique()),
            "sessions": int(len(sessions)),
        },
        "model_name": "Holt-Winters, недельная сезонность",
        "tests": tests,
        "models": models,
        "forecast": forecast_rows,
    }
    return {"meta": meta, "sessions": payload_sessions}


def main() -> None:
    if not TEMPLATE.exists():
        raise SystemExit(f"Template not found: {TEMPLATE}")
    if not APP_JS.exists():
        raise SystemExit(f"App script not found: {APP_JS}")

    payload = build_payload()
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    import plotly

    plotly_js = (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text(encoding="utf-8")
    plotly_js = plotly_js.replace("</script", "<\\/script")
    app_js = APP_JS.read_text(encoding="utf-8")

    html = TEMPLATE.read_text(encoding="utf-8")
    replacements = {
        "__PLOTLY_JS__": plotly_js,
        "__DATA_JSON__": data_json,
        "__APP_JS__": app_js,
    }
    for key, value in replacements.items():
        if key not in html:
            raise SystemExit(f"Placeholder {key} not found in template")
        html = html.replace(key, value, 1)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    size_mb = OUT.stat().st_size / (1024 * 1024)
    print(f"Written: {OUT}")
    print(f"Size: {size_mb:.2f} MB")
    print(f"Sessions: {payload['meta']['totals']['sessions']:,}; users: {payload['meta']['totals']['users']:,}")


if __name__ == "__main__":
    main()
