#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Подготовка данных для дашборда Yandex DataLens:
  * A/B-тест: KPI, конверсия по группам, доверительные интервалы, p-value;
  * срезы city / device / age_group;
  * прогноз ежедневной посещаемости (Holt-Winters, выбор модели по CV);
  * готовые CSV для загрузки в DataLens, превью-графики и инструкция.

Запуск (из каталога ANAL):
    ..\.venv\Scripts\python.exe datalens_dashboard.py

Результаты складываются в ./datalens_data/
"""

from __future__ import annotations

import argparse
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

DEFAULT_DATA_DIR = Path(r"D:\down_google")
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "datalens_data"

FORECAST_HORIZON = 14          # горизонт прогноза, дней
CV_FOLDS = 3                   # число фолдов кросс-валидации
CV_HORIZON = 14                # длина тестового окна в CV
SIMULATIONS = 500              # число симуляций для интервала прогноза
RANDOM_SEED = 42
ALPHA = 0.05
Z_95 = 1.959963984540054

CITY_ORDER = [
    "Москва",
    "Санкт-Петербург",
    "Новосибирск",
    "Екатеринбург",
    "Другой",
    "Прочие",
    "Не указан",
]
DEVICE_ORDER = ["iOS", "Android", "Не указан"]
AGE_ORDER = ["18-25", "26-35", "36-45", "45+", "<18", "Не указан"]

COLOR_A = "#2E5BFF"
COLOR_B = "#FF7A45"
COLOR_NEUTRAL = "#6B7280"


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")
    return pd.read_csv(path, encoding="utf-8-sig", **kwargs)


def age_group_value(age) -> str:
    if pd.isna(age):
        return "Не указан"
    if age < 18:
        return "<18"
    if age < 26:
        return "18-25"
    if age < 36:
        return "26-35"
    if age < 45:
        return "36-45"
    return "45+"


def normalize_category(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip()
    values = values.replace(
        {
            "": "Не указан",
            "nan": "Не указан",
            "NaN": "Не указан",
            "None": "Не указан",
            "unknown": "Не указан",
            "Unknown": "Не указан",
            "неизвестно": "Не указан",
        }
    )
    return values.fillna("Не указан")


def wilson_ci(k: float, n: float, z: float = Z_95) -> tuple[float, float]:
    """Доверительный интервал Уилсона для доли (95 %)."""
    if n is None or n == 0 or pd.isna(n):
        return (np.nan, np.nan)
    p = k / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denominator
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_ci(values: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    """Доверительный интервал среднего (t-распределение)."""
    x = pd.Series(values).dropna()
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    mean = x.mean()
    sem = x.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.5 + confidence / 2.0, n - 1)
    return (mean - t_crit * sem, mean + t_crit * sem)


def two_prop_ztest(k1: float, n1: float, k2: float, n2: float) -> tuple[float, float]:
    """Z-тест для двух независимых долей. Возвращает (z, p-value)."""
    if min(n1, n2) == 0:
        return (np.nan, np.nan)
    p1, p2 = k1 / n1, k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se == 0:
        return (np.nan, np.nan)
    z = (p2 - p1) / se
    return (z, 2.0 * stats.norm.sf(abs(z)))


def newcombe_diff_ci(k1: float, n1: float, k2: float, n2: float) -> tuple[float, float, float]:
    """95 % ДИ разницы долей (метод Ньюкомба). Возвращает (diff, low, high)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_ci(k1, n1)
    l2, u2 = wilson_ci(k2, n2)
    diff = p2 - p1
    low = diff - np.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    high = diff + np.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return (diff, low, high)


def welch_diff_ci(a: pd.Series, b: pd.Series, confidence: float = 0.95):
    """Разница средних (b - a) и её ДИ Уэлча + p-value."""
    a = pd.Series(a).dropna()
    b = pd.Series(b).dropna()
    if len(a) < 2 or len(b) < 2:
        return (np.nan, np.nan, np.nan, np.nan)
    m1, m2 = a.mean(), b.mean()
    v1 = a.var(ddof=1) / len(a)
    v2 = b.var(ddof=1) / len(b)
    se = np.sqrt(v1 + v2)
    if se == 0:
        return (m2 - m1, np.nan, np.nan, np.nan)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(a) - 1) + v2 ** 2 / (len(b) - 1))
    t_crit = stats.t.ppf(0.5 + confidence / 2.0, df)
    diff = m2 - m1
    p_value = stats.ttest_ind(b, a, equal_var=False).pvalue
    return (diff, diff - t_crit * se, diff + t_crit * se, p_value)


def bh_fdr(p_values: list[float]) -> list[float]:
    """Поправка Бенджамини–Хохберга (FDR)."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        value = min(prev, ranked[i] * n / (i + 1))
        adjusted[order[i]] = min(1.0, value)
        prev = value
    return adjusted.tolist()


def fmt_pct(value: float, digits: int = 1) -> str:
    if pd.isna(value):
        return "—"
    return f"{value * 100:.{digits}f}".replace(".", ",") + " %"


def fmt_num(value: float, digits: int = 2) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def fmt_int(value: float) -> str:
    if pd.isna(value):
        return "—"
    return f"{int(round(value)):,}".replace(",", " ")


def fmt_p(p_value: float) -> str:
    if pd.isna(p_value):
        return "—"
    if p_value < 0.001:
        return "< 0,001"
    return f"{p_value:.3f}".replace(".", ",")


def p_label(p_value: float) -> str:
    """Подпись p-value: «p = 0,218» или «p < 0,001»."""
    if pd.isna(p_value):
        return "p = —"
    if p_value < 0.001:
        return "p < 0,001"
    return f"p = {fmt_p(p_value)}"


def p_scientific(p_value: float) -> str:
    if pd.isna(p_value):
        return "—"
    return f"{p_value:.2e}".replace(".", ",")


def fmt_p_auto(p_value: float) -> str:
    """p-value: обычная запись, для очень малых — научная."""
    if pd.isna(p_value):
        return "—"
    if p_value < 0.001:
        return p_scientific(p_value)
    return fmt_p(p_value)


def conclusion_text(diff: float, p_value: float, alpha: float = ALPHA) -> str:
    if pd.isna(p_value):
        return "Недостаточно данных для теста"
    if p_value >= alpha:
        return "Различия статистически не значимы (p ≥ 0,05)"
    direction = "B выше A" if diff > 0 else "B ниже A"
    return f"Различия значимы: {direction}"


# ---------------------------------------------------------------------------
# Загрузка и подготовка данных
# ---------------------------------------------------------------------------

def load_sources(data_dir: Path) -> dict[str, pd.DataFrame]:
    log(f"Чтение данных из {data_dir}")
    users_raw = read_csv(data_dir / "sessions_per_user.csv", dtype={"user_id": str})
    sessions_raw = read_csv(data_dir / "all_sessions.csv", dtype={"user_id": str})
    events = read_csv(
        data_dir / "events.csv",
        usecols=["user_id", "event_dt", "session_id"],
        dtype={"user_id": str},
    )
    traffic = read_csv(data_dir / "daily_metrics_visits.csv")
    meta_path = data_dir / "users_ab.csv"
    if meta_path.exists():
        users_meta = read_csv(
            meta_path, usecols=["user_id", "age", "reg_date"], dtype={"user_id": str}
        )
    else:
        log("ВНИМАНИЕ: users_ab.csv не найден — возраст будет «Не указан»")
        users_meta = pd.DataFrame(columns=["user_id", "age", "reg_date"])
    return {
        "users_raw": users_raw,
        "sessions_raw": sessions_raw,
        "events": events,
        "traffic": traffic,
        "users_meta": users_meta,
    }


def prepare_users(
    users_raw: pd.DataFrame, users_meta: pd.DataFrame, events: pd.DataFrame
) -> pd.DataFrame:
    meta = users_meta.drop_duplicates("user_id").copy()
    users = users_raw.merge(meta, on="user_id", how="left")

    users["ab_group"] = normalize_category(users["group"])
    users.loc[~users["ab_group"].isin(["A", "B"]), "ab_group"] = "Не указан"

    users["city"] = normalize_category(users["city"])
    users["device"] = normalize_category(users["device"])
    users["age"] = pd.to_numeric(users["age"], errors="coerce")
    users["age_group"] = users["age"].apply(age_group_value)
    users["reg_date"] = pd.to_datetime(users["reg_date"], errors="coerce")

    users["converted_user"] = (users["txn_sessions"] > 0).astype(int)
    users["sessions_count"] = pd.to_numeric(users["sessions_count"], errors="coerce").fillna(0).astype(int)
    users["txn_sessions"] = pd.to_numeric(users["txn_sessions"], errors="coerce").fillna(0).astype(int)
    users["conversion_rate"] = pd.to_numeric(users["conversion_rate"], errors="coerce")
    users["median_duration"] = pd.to_numeric(users["median_duration"], errors="coerce")
    users["events_per_session"] = pd.to_numeric(users["events_per_session"], errors="coerce")

    activity = (
        events.assign(event_dt=pd.to_datetime(events["event_dt"], errors="coerce"))
        .groupby("user_id")["event_dt"]
        .agg(first_event_dt="min", last_event_dt="max")
        .reset_index()
    )
    users = users.merge(activity, on="user_id", how="left")
    users["active_days"] = (
        users["last_event_dt"].dt.normalize() - users["first_event_dt"].dt.normalize()
    ).dt.days + 1
    users["active_days"] = users["active_days"].clip(lower=1).fillna(1).astype(int)
    users["sessions_per_active_day"] = users["sessions_count"] / users["active_days"]

    users_out = users[
        [
            "user_id",
            "ab_group",
            "city",
            "device",
            "age",
            "age_group",
            "reg_date",
            "sessions_count",
            "txn_sessions",
            "converted_user",
            "conversion_rate",
            "median_duration",
            "total_count_events",
            "events_per_session",
            "first_event_dt",
            "last_event_dt",
            "active_days",
            "sessions_per_active_day",
        ]
    ].rename(columns={"median_duration": "median_session_duration_min"})
    return users_out


def prepare_sessions(
    sessions_raw: pd.DataFrame, users: pd.DataFrame, events: pd.DataFrame
) -> pd.DataFrame:
    event_dates = (
        events.assign(event_dt=pd.to_datetime(events["event_dt"], errors="coerce"))
        .groupby(["user_id", "session_id"])["event_dt"]
        .min()
        .rename("session_dt")
        .reset_index()
    )

    sessions = sessions_raw.merge(
        event_dates, on=["user_id", "session_id"], how="left", validate="one_to_one"
    )
    sessions["session_dt"] = pd.to_datetime(sessions["session_dt"], errors="coerce")
    sessions["session_date"] = sessions["session_dt"].dt.normalize()
    sessions["session_uid"] = (
        sessions["user_id"].astype(str) + "_" + sessions["session_id"].astype(str)
    )

    attrs = users[
        [
            "user_id",
            "ab_group",
            "city",
            "device",
            "age",
            "age_group",
            "reg_date",
            "sessions_count",
            "txn_sessions",
            "converted_user",
            "conversion_rate",
            "median_session_duration_min",
            "events_per_session",
        ]
    ].rename(
        columns={
            "sessions_count": "user_sessions_complete",
            "txn_sessions": "user_txn_sessions",
            "converted_user": "user_converted",
            "conversion_rate": "user_conversion_rate",
            "median_session_duration_min": "user_median_duration_min",
            "events_per_session": "user_events_per_session",
        }
    )
    sessions = sessions.merge(attrs, on="user_id", how="left", validate="many_to_one")

    sessions_out = sessions[
        [
            "session_uid",
            "user_id",
            "session_id",
            "session_dt",
            "session_date",
            "ab_group",
            "city",
            "device",
            "age",
            "age_group",
            "reg_date",
            "is_complete",
            "has_transaction",
            "count_events",
            "duration_min",
            "user_sessions_complete",
            "user_txn_sessions",
            "user_converted",
            "user_conversion_rate",
            "user_median_duration_min",
            "user_events_per_session",
        ]
    ].copy()
    sessions_out["is_complete"] = sessions_out["is_complete"].fillna(0).astype(int)
    sessions_out["has_transaction"] = sessions_out["has_transaction"].fillna(0).astype(int)
    sessions_out["count_events"] = sessions_out["count_events"].fillna(0).astype(int)
    return sessions_out


# ---------------------------------------------------------------------------
# Расчёт метрик
# ---------------------------------------------------------------------------

def compute_group_metrics(users: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    valid_users = users[users["ab_group"].isin(["A", "B"])]
    valid_sessions = sessions[sessions["ab_group"].isin(["A", "B"])]
    total_valid = len(valid_users)

    rows = []
    for group in ["A", "B", "Все"]:
        if group == "Все":
            u = valid_users
            s = valid_sessions
        else:
            u = valid_users[valid_users["ab_group"] == group]
            s = valid_sessions[valid_sessions["ab_group"] == group]

        n_users = len(u)
        n_sessions = len(s)
        converted_users = int(u["converted_user"].sum())
        txn_sessions = int(s["has_transaction"].sum())

        user_conv = converted_users / n_users if n_users else np.nan
        user_lo, user_hi = wilson_ci(converted_users, n_users)
        sess_conv = txn_sessions / n_sessions if n_sessions else np.nan
        sess_lo, sess_hi = wilson_ci(txn_sessions, n_sessions)

        spu = u["sessions_count"].mean() if n_users else np.nan
        spu_lo, spu_hi = mean_ci(u["sessions_count"])
        avg_conv_rate = u["conversion_rate"].mean() if n_users else np.nan
        avg_median_duration = u["median_session_duration_min"].mean() if n_users else np.nan
        avg_events = s["count_events"].mean() if n_sessions else np.nan
        median_sessions = u["sessions_count"].median() if n_users else np.nan

        rows.append(
            {
                "ab_group": group,
                "users": n_users,
                "sessions": n_sessions,
                "share_users": n_users / total_valid if total_valid else np.nan,
                "converted_users": converted_users,
                "txn_sessions": txn_sessions,
                "user_conversion": user_conv,
                "user_conversion_ci_low": user_lo,
                "user_conversion_ci_high": user_hi,
                "session_conversion": sess_conv,
                "session_conversion_ci_low": sess_lo,
                "session_conversion_ci_high": sess_hi,
                "sessions_per_user": spu,
                "spu_ci_low": spu_lo,
                "spu_ci_high": spu_hi,
                "median_sessions_per_user": median_sessions,
                "avg_user_conversion_rate": avg_conv_rate,
                "avg_median_duration_min": avg_median_duration,
                "avg_events_per_session": avg_events,
                "conv_ci_text": f"{fmt_pct(sess_conv)} [{fmt_pct(sess_lo)}; {fmt_pct(sess_hi)}]",
                "user_conv_ci_text": f"{fmt_pct(user_conv)} [{fmt_pct(user_lo)}; {fmt_pct(user_hi)}]",
                "spu_ci_text": f"{fmt_num(spu)} [{fmt_num(spu_lo)}; {fmt_num(spu_hi)}]",
            }
        )
    return pd.DataFrame(rows)


def compute_stat_tests(users: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    a_users = users[users["ab_group"] == "A"]
    b_users = users[users["ab_group"] == "B"]
    a_sessions = sessions[sessions["ab_group"] == "A"]
    b_sessions = sessions[sessions["ab_group"] == "B"]

    rows = []

    # 1. Конверсия сессии в транзакцию
    k1, n1 = int(a_sessions["has_transaction"].sum()), len(a_sessions)
    k2, n2 = int(b_sessions["has_transaction"].sum()), len(b_sessions)
    p1, p2 = k1 / n1, k2 / n2
    z_value, p_value = two_prop_ztest(k1, n1, k2, n2)
    diff, diff_lo, diff_hi = newcombe_diff_ci(k1, n1, k2, n2)
    rows.append(
        {
            "metric": "session_conversion",
            "metric_name": "Конверсия сессии в транзакцию",
            "group_a": "A",
            "group_b": "B",
            "value_a": p1,
            "value_b": p2,
            "diff_abs": diff,
            "lift_pct": diff / p1 if p1 else np.nan,
            "ci_diff_low": diff_lo,
            "ci_diff_high": diff_hi,
            "test": "Z-тест для двух пропорций; ДИ разницы — Ньюкомб",
            "statistic": z_value,
            "p_value": p_value,
            "p_value_secondary": np.nan,
            "p_value_display": fmt_p(p_value),
            "significant": bool(p_value < ALPHA) if pd.notna(p_value) else False,
            "conclusion": conclusion_text(diff, p_value),
            "note": "Основная метрика A/B-теста на уровне сессий",
        }
    )

    # 2. Доля пользователей хотя бы с одной транзакцией
    k1u, n1u = int(a_users["converted_user"].sum()), len(a_users)
    k2u, n2u = int(b_users["converted_user"].sum()), len(b_users)
    p1u, p2u = k1u / n1u, k2u / n2u
    fisher = stats.fisher_exact([[k2u, n2u - k2u], [k1u, n1u - k1u]])
    diff_u, diff_u_lo, diff_u_hi = newcombe_diff_ci(k1u, n1u, k2u, n2u)
    p_value_u = fisher.pvalue
    rows.append(
        {
            "metric": "user_conversion",
            "metric_name": "Доля пользователей с транзакцией",
            "group_a": "A",
            "group_b": "B",
            "value_a": p1u,
            "value_b": p2u,
            "diff_abs": diff_u,
            "lift_pct": diff_u / p1u if p1u else np.nan,
            "ci_diff_low": diff_u_lo,
            "ci_diff_high": diff_u_hi,
            "test": "Точный тест Фишера; ДИ разницы — Ньюкомб",
            "statistic": fisher.statistic,
            "p_value": p_value_u,
            "p_value_secondary": np.nan,
            "p_value_display": fmt_p(p_value_u),
            "significant": bool(p_value_u < ALPHA) if pd.notna(p_value_u) else False,
            "conclusion": conclusion_text(diff_u, p_value_u),
            "note": "Эффект «потолка»: конверсия близка к 100 %",
        }
    )

    # 3. Сессий на пользователя
    mw = stats.mannwhitneyu(b_users["sessions_count"], a_users["sessions_count"], alternative="two-sided")
    diff_s, diff_s_lo, diff_s_hi, welch_p = welch_diff_ci(a_users["sessions_count"], b_users["sessions_count"])
    p_value_s = mw.pvalue
    rows.append(
        {
            "metric": "sessions_per_user",
            "metric_name": "Сессий на пользователя",
            "group_a": "A",
            "group_b": "B",
            "value_a": a_users["sessions_count"].mean(),
            "value_b": b_users["sessions_count"].mean(),
            "diff_abs": diff_s,
            "lift_pct": diff_s / a_users["sessions_count"].mean(),
            "ci_diff_low": diff_s_lo,
            "ci_diff_high": diff_s_hi,
            "test": "U-критерий Манна–Уитни; ДИ разницы — Уэлч",
            "statistic": mw.statistic,
            "p_value": p_value_s,
            "p_value_secondary": welch_p,
            "p_value_display": fmt_p(p_value_s),
            "significant": bool(p_value_s < ALPHA) if pd.notna(p_value_s) else False,
            "conclusion": conclusion_text(diff_s, p_value_s),
            "note": f"p-value t-теста Уэлча: {fmt_p(welch_p)}; распределение скошено",
        }
    )

    # 4. Средняя пользовательская конверсия (доля сессий с транзакцией)
    diff_c, diff_c_lo, diff_c_hi, welch_c = welch_diff_ci(
        a_users["conversion_rate"], b_users["conversion_rate"]
    )
    welch_t = stats.ttest_ind(
        b_users["conversion_rate"].dropna(),
        a_users["conversion_rate"].dropna(),
        equal_var=False,
    ).statistic
    mw_c = stats.mannwhitneyu(
        b_users["conversion_rate"].dropna(),
        a_users["conversion_rate"].dropna(),
        alternative="two-sided",
    )
    rows.append(
        {
            "metric": "avg_user_conversion_rate",
            "metric_name": "Средняя конверсия пользователя (доля его сессий с транзакцией)",
            "group_a": "A",
            "group_b": "B",
            "value_a": a_users["conversion_rate"].mean(),
            "value_b": b_users["conversion_rate"].mean(),
            "diff_abs": diff_c,
            "lift_pct": diff_c / a_users["conversion_rate"].mean(),
            "ci_diff_low": diff_c_lo,
            "ci_diff_high": diff_c_hi,
            "test": "t-тест Уэлча; U-критерий — дополнительно",
            "statistic": welch_t,
            "p_value": welch_c,
            "p_value_secondary": mw_c.pvalue,
            "p_value_display": fmt_p(welch_c),
            "significant": bool(welch_c < ALPHA) if pd.notna(welch_c) else False,
            "conclusion": conclusion_text(diff_c, welch_c),
            "note": "Дополнительная метрика, устойчивость проверена U-критерием",
        }
    )

    return pd.DataFrame(rows)


def compute_slice_metrics(users: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    dimensions = [
        ("city", "Город", CITY_ORDER),
        ("device", "Устройство", DEVICE_ORDER),
        ("age_group", "Возраст", AGE_ORDER),
    ]
    valid_users = users[users["ab_group"].isin(["A", "B"])]
    valid_sessions = sessions[sessions["ab_group"].isin(["A", "B"])]
    rows = []

    for dimension, dimension_name, preferred_order in dimensions:
        present = [value for value in preferred_order if value in set(valid_users[dimension])]
        extras = sorted(set(valid_users[dimension]) - set(present))
        values = present + extras

        p_values = []
        for value in values:
            u = valid_users[valid_users[dimension] == value]
            s = valid_sessions[valid_sessions[dimension] == value]
            a_u, b_u = u[u["ab_group"] == "A"], u[u["ab_group"] == "B"]
            a_s, b_s = s[s["ab_group"] == "A"], s[s["ab_group"] == "B"]
            k1, n1 = int(a_s["has_transaction"].sum()), len(a_s)
            k2, n2 = int(b_s["has_transaction"].sum()), len(b_s)
            if n1 > 0 and n2 > 0:
                _, p_value = two_prop_ztest(k1, n1, k2, n2)
            else:
                p_value = np.nan
            p_values.append(p_value)

        adjusted = bh_fdr([p if pd.notna(p) else 1.0 for p in p_values])

        for index, value in enumerate(values):
            u = valid_users[valid_users[dimension] == value]
            s = valid_sessions[valid_sessions[dimension] == value]
            if u.empty:
                continue
            p_value = p_values[index]
            p_adj = adjusted[index]
            diff_pp = np.nan
            lift_pct = np.nan
            if len(s[s["ab_group"] == "A"]) and len(s[s["ab_group"] == "B"]):
                conv_a = s[s["ab_group"] == "A"]["has_transaction"].mean()
                conv_b = s[s["ab_group"] == "B"]["has_transaction"].mean()
                diff_pp = (conv_b - conv_a) * 100.0
                lift_pct = (conv_b - conv_a) / conv_a if conv_a else np.nan

            reliable = (len(u) >= 30) and (len(s) >= 100)
            note = "" if reliable else "Мало данных: оценка ненадёжна"

            for group in ["A", "B"]:
                ug = u[u["ab_group"] == group]
                sg = s[s["ab_group"] == group]
                if ug.empty:
                    continue
                n_users = len(ug)
                n_sessions = len(sg)
                converted = int(ug["converted_user"].sum())
                txn = int(sg["has_transaction"].sum())

                user_conv = converted / n_users if n_users else np.nan
                user_lo, user_hi = wilson_ci(converted, n_users)
                sess_conv = txn / n_sessions if n_sessions else np.nan
                sess_lo, sess_hi = wilson_ci(txn, n_sessions)
                spu = ug["sessions_count"].mean() if n_users else np.nan
                spu_lo, spu_hi = mean_ci(ug["sessions_count"])

                rows.append(
                    {
                        "dimension": dimension,
                        "dimension_name": dimension_name,
                        "dimension_value": value,
                        "dimension_order": index + 1,
                        "ab_group": group,
                        "users": n_users,
                        "sessions": n_sessions,
                        "session_conversion": sess_conv,
                        "session_conversion_ci_low": sess_lo,
                        "session_conversion_ci_high": sess_hi,
                        "user_conversion": user_conv,
                        "user_conversion_ci_low": user_lo,
                        "user_conversion_ci_high": user_hi,
                        "sessions_per_user": spu,
                        "spu_ci_low": spu_lo,
                        "spu_ci_high": spu_hi,
                        "conv_ci_text": f"{fmt_pct(sess_conv)} [{fmt_pct(sess_lo)}; {fmt_pct(sess_hi)}]",
                        "spu_ci_text": f"{fmt_num(spu)} [{fmt_num(spu_lo)}; {fmt_num(spu_hi)}]",
                        "p_value": p_value,
                        "p_value_fdr": p_adj,
                        "diff_pp": diff_pp,
                        "lift_pct": lift_pct,
                        "significant_fdr": bool(p_adj < ALPHA) if pd.notna(p_adj) else False,
                        "reliable": int(reliable),
                        "note": note,
                    }
                )
    return pd.DataFrame(rows)


def build_kpi_cards(
    users: pd.DataFrame,
    sessions: pd.DataFrame,
    group_metrics: pd.DataFrame,
    stat_tests: pd.DataFrame,
) -> pd.DataFrame:
    valid_users = users[users["ab_group"].isin(["A", "B"])]
    tests = stat_tests.set_index("metric")
    gm = group_metrics.set_index(["ab_group"])

    rows = []

    def add(
        metric_key,
        metric_name,
        group,
        value,
        display_value,
        unit,
        ci_low=np.nan,
        ci_high=np.nan,
        p_value=np.nan,
        sample_size=np.nan,
        note="",
        sort_order=0,
    ):
        rows.append(
            {
                "metric_key": metric_key,
                "metric_name": metric_name,
                "ab_group": group,
                "value": value,
                "display_value": display_value,
                "unit": unit,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "p_value": p_value,
                "p_value_display": fmt_p(p_value),
                "sample_size": sample_size,
                "note": note,
                "sort_order": sort_order,
            }
        )

    add(
        "total_users",
        "Пользователей в тесте",
        "Все",
        len(users),
        fmt_int(len(users)),
        "чел.",
        sample_size=len(users),
        note=f"В анализе {fmt_int(len(valid_users))}; {fmt_int(len(users) - len(valid_users))} без группы",
        sort_order=1,
    )
    valid_sessions_count = int(gm.loc[("Все", "sessions")])
    add(
        "total_sessions",
        "Сессий в тесте",
        "Все",
        valid_sessions_count,
        fmt_int(valid_sessions_count),
        "шт.",
        sample_size=valid_sessions_count,
        note=f"Всего в файле {fmt_int(len(sessions))}; {fmt_int(len(sessions) - valid_sessions_count)} без группы",
        sort_order=2,
    )
    add(
        "sessions_per_user",
        "Сессий на пользователя",
        "Все",
        gm.loc[("Все", "sessions_per_user")],
        fmt_num(gm.loc[("Все", "sessions_per_user")]),
        "сессий/чел.",
        ci_low=gm.loc[("Все", "spu_ci_low")],
        ci_high=gm.loc[("Все", "spu_ci_high")],
        sample_size=len(valid_users),
        note="Учитываются завершённые сессии",
        sort_order=3,
    )

    order = 10
    for group in ["A", "B"]:
        add(
            "session_conversion",
            "Конверсия сессии в транзакцию",
            group,
            gm.loc[(group, "session_conversion")],
            fmt_pct(gm.loc[(group, "session_conversion")]),
            "%",
            ci_low=gm.loc[(group, "session_conversion_ci_low")],
            ci_high=gm.loc[(group, "session_conversion_ci_high")],
            p_value=tests.loc["session_conversion", "p_value"],
            sample_size=int(gm.loc[(group, "sessions")]),
            note=gm.loc[(group, "conv_ci_text")],
            sort_order=order,
        )
        order += 1

    for group in ["A", "B"]:
        add(
            "user_conversion",
            "Доля пользователей с транзакцией",
            group,
            gm.loc[(group, "user_conversion")],
            fmt_pct(gm.loc[(group, "user_conversion")]),
            "%",
            ci_low=gm.loc[(group, "user_conversion_ci_low")],
            ci_high=gm.loc[(group, "user_conversion_ci_high")],
            p_value=tests.loc["user_conversion", "p_value"],
            sample_size=int(gm.loc[(group, "users")]),
            note="Эффект потолка: значения близки к 100 %",
            sort_order=order,
        )
        order += 1

    for group in ["A", "B"]:
        add(
            "sessions_per_user_group",
            "Сессий на пользователя",
            group,
            gm.loc[(group, "sessions_per_user")],
            fmt_num(gm.loc[(group, "sessions_per_user")]),
            "сессий/чел.",
            ci_low=gm.loc[(group, "spu_ci_low")],
            ci_high=gm.loc[(group, "spu_ci_high")],
            p_value=tests.loc["sessions_per_user", "p_value"],
            sample_size=int(gm.loc[(group, "users")]),
            note=gm.loc[(group, "spu_ci_text")],
            sort_order=order,
        )
        order += 1

    add(
        "p_value_session_conversion",
        "p-value: конверсия сессий",
        "A vs B",
        tests.loc["session_conversion", "p_value"],
        fmt_p(tests.loc["session_conversion", "p_value"]),
        "p",
        p_value=tests.loc["session_conversion", "p_value"],
        sample_size=len(sessions),
        note=f"Точное значение: {fmt_p_auto(tests.loc['session_conversion', 'p_value'])}. Z-тест",
        sort_order=order,
    )
    order += 1
    add(
        "p_value_sessions_per_user",
        "p-value: сессии на пользователя",
        "A vs B",
        tests.loc["sessions_per_user", "p_value"],
        fmt_p(tests.loc["sessions_per_user", "p_value"]),
        "p",
        p_value=tests.loc["sessions_per_user", "p_value"],
        sample_size=len(valid_users),
        note=f"Точное значение: {fmt_p_auto(tests.loc['sessions_per_user', 'p_value'])}. U-критерий Манна–Уитни",
        sort_order=order,
    )
    order += 1
    add(
        "p_value_user_conversion",
        "p-value: доля конвертированных",
        "A vs B",
        tests.loc["user_conversion", "p_value"],
        fmt_p(tests.loc["user_conversion", "p_value"]),
        "p",
        p_value=tests.loc["user_conversion", "p_value"],
        sample_size=len(valid_users),
        note=f"Точное значение: {fmt_p_auto(tests.loc['user_conversion', 'p_value'])}. Точный тест Фишера",
        sort_order=order,
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Прогноз посещаемости
# ---------------------------------------------------------------------------

def prepare_traffic(traffic_raw: pd.DataFrame) -> pd.DataFrame:
    traffic = traffic_raw.copy()
    traffic["event_dt"] = pd.to_datetime(traffic["event_dt"], errors="coerce")
    traffic = traffic.dropna(subset=["event_dt"]).sort_values("event_dt")
    traffic["visits"] = pd.to_numeric(traffic["visits"], errors="coerce")

    full_index = pd.date_range(traffic["event_dt"].min(), traffic["event_dt"].max(), freq="D")
    traffic = traffic.set_index("event_dt").reindex(full_index)
    traffic.index.name = "event_dt"

    traffic["is_imputed"] = traffic["visits"].isna().astype(int)
    traffic["day_of_week"] = traffic.index.dayofweek + 1
    traffic["month"] = traffic.index.month
    traffic["is_weekend"] = (traffic.index.dayofweek >= 5).astype(int)
    traffic["holiday_flag"] = traffic["holiday_flag"].fillna(traffic["is_weekend"]).astype(int)

    # Пропущенные дни восстанавливаем по тому же дню недели (соседние недели).
    for date in traffic.index[traffic["visits"].isna()]:
        candidates = []
        for offset in (-14, -7, 7, 14):
            candidate = date + pd.Timedelta(days=offset)
            if candidate in traffic.index and pd.notna(traffic.loc[candidate, "visits"]):
                candidates.append(traffic.loc[candidate, "visits"])
        if candidates:
            traffic.loc[date, "visits"] = float(np.mean(candidates))
    traffic["visits"] = traffic["visits"].interpolate(method="linear").bfill().ffill()
    return traffic


def _fit_hw(series: pd.Series, damped: bool):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    return ExponentialSmoothing(
        series,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
        damped_trend=damped,
        initialization_method="estimated",
    ).fit()


def _forecast_values(series: pd.Series, horizon: int, model_name: str) -> np.ndarray:
    if model_name == "HW damped":
        model = _fit_hw(series, damped=True)
        return np.asarray(model.forecast(horizon), dtype=float)
    if model_name == "HW additive":
        model = _fit_hw(series, damped=False)
        return np.asarray(model.forecast(horizon), dtype=float)
    if model_name == "Naive weekly":
        last_week = np.asarray(series.iloc[-7:], dtype=float)
        return np.resize(last_week, horizon)
    raise ValueError(f"Неизвестная модель: {model_name}")


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[mask], predicted[mask]
    if len(actual) == 0:
        return {"mape": np.nan, "mae": np.nan, "rmse": np.nan}
    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mape = float(np.mean(np.abs((actual - predicted) / np.maximum(np.abs(actual), 1e-9))) * 100)
    return {"mape": mape, "mae": mae, "rmse": rmse}


def validate_forecast_models(traffic: pd.DataFrame, horizon: int = CV_HORIZON, folds: int = CV_FOLDS):
    y = traffic["visits"]
    n = len(y)
    candidates = ["HW damped", "HW additive", "Naive weekly"]
    rows = []

    for fold in range(1, folds + 1):
        test_end = n - horizon * (fold - 1)
        test_start = test_end - horizon
        train = y.iloc[:test_start]
        test = y.iloc[test_start:test_end]
        for candidate in candidates:
            try:
                predicted = _forecast_values(train, horizon, candidate)
                metrics = _metrics(test.values, predicted)
                error = ""
            except Exception as exc:  # noqa: BLE001
                metrics = {"mape": np.nan, "mae": np.nan, "rmse": np.nan}
                error = str(exc)
            rows.append(
                {
                    "model": candidate,
                    "fold": fold,
                    "train_end": train.index[-1].date().isoformat(),
                    "test_start": test.index[0].date().isoformat(),
                    "test_end": test.index[-1].date().isoformat(),
                    "mape": metrics["mape"],
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "error": error,
                }
            )

    validation = pd.DataFrame(rows)
    summary = (
        validation.groupby("model", as_index=False)
        .agg(mape_mean=("mape", "mean"), mae_mean=("mae", "mean"), rmse_mean=("rmse", "mean"))
        .sort_values("mape_mean", ascending=True)
        .reset_index(drop=True)
    )
    summary["is_selected"] = (summary.index == 0).astype(int)
    return validation, summary


def build_forecast(
    traffic: pd.DataFrame,
    horizon: int = FORECAST_HORIZON,
    simulations: int = SIMULATIONS,
):
    y = traffic["visits"]
    validation, summary = validate_forecast_models(traffic)
    model_name = str(summary.loc[0, "model"])
    log(
        f"Выбрана модель прогноза: {model_name} "
        f"(CV MAPE = {summary.loc[0, 'mape_mean']:.2f} %, MAE = {summary.loc[0, 'mae_mean']:.1f})"
    )

    np.random.seed(RANDOM_SEED)
    forecast = np.asarray(_forecast_values(y, horizon, model_name), dtype=float)
    forecast = np.maximum(forecast, 0.0)

    if model_name.startswith("HW"):
        try:
            model = _fit_hw(y, damped=(model_name == "HW damped"))
            simulated = model.simulate(horizon, repetitions=simulations, error="add")
            simulated = np.asarray(simulated, dtype=float)
            ci_low = np.nanpercentile(simulated, 5, axis=1)
            ci_high = np.nanpercentile(simulated, 95, axis=1)
            fitted = np.asarray(model.fittedvalues, dtype=float)
        except Exception as exc:  # noqa: BLE001
            log(f"Не удалось построить симуляционный интервал ({exc}); используется остаточный.")
            model = _fit_hw(y, damped=(model_name == "HW damped"))
            fitted = np.asarray(model.fittedvalues, dtype=float)
            sigma = float(np.nanstd(model.resid))
            steps = np.arange(1, horizon + 1)
            ci_low = forecast - 1.645 * sigma * np.sqrt(1 + steps / 7.0)
            ci_high = forecast + 1.645 * sigma * np.sqrt(1 + steps / 7.0)
    else:
        naive_resid = (y - y.shift(7)).dropna()
        sigma = float(naive_resid.std())
        steps = np.arange(1, horizon + 1)
        ci_low = forecast - 1.645 * sigma * np.sqrt(1 + steps / 7.0)
        ci_high = forecast + 1.645 * sigma * np.sqrt(1 + steps / 7.0)
        fitted = np.asarray(y.shift(7), dtype=float)

    fitted = pd.Series(fitted, index=y.index).ffill().bfill().values
    ci_low = np.maximum(ci_low, 0.0)
    ci_high = np.maximum(ci_high, ci_low)

    history = pd.DataFrame(
        {
            "event_dt": y.index,
            "visits_fact": y.values,
            "visits_model": fitted,
            "forecast": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "is_forecast": 0,
            "horizon_day": 0,
        }
    )
    future_index = pd.date_range(
        y.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    future = pd.DataFrame(
        {
            "event_dt": future_index,
            "visits_fact": np.nan,
            "visits_model": forecast,
            "forecast": forecast,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "is_forecast": 1,
            "horizon_day": np.arange(1, horizon + 1),
        }
    )
    result = pd.concat([history, future], ignore_index=True)
    result["holiday_flag"] = np.where(
        result["event_dt"].dt.dayofweek >= 5, 1, 0
    )
    # Для исторических дат сохраняем исходный флаг праздника.
    holiday_map = traffic["holiday_flag"].to_dict()
    result["holiday_flag"] = [
        int(holiday_map.get(date, holiday)) for date, holiday in zip(result["event_dt"], result["holiday_flag"])
    ]
    result["day_of_week"] = result["event_dt"].dt.dayofweek + 1
    result["month"] = result["event_dt"].dt.month
    result["is_weekend"] = (result["event_dt"].dt.dayofweek >= 5).astype(int)
    result["is_imputed"] = [
        int(traffic["is_imputed"].get(date, 0)) for date in result["event_dt"]
    ]
    result["model"] = model_name

    last_fold = validation[validation["fold"] == 1]
    last_metrics = last_fold[last_fold["model"] == model_name].iloc[0]
    summary_row = summary[summary["model"] == model_name].iloc[0]
    meta = {
        "model": model_name,
        "cv_mape": float(summary_row["mape_mean"]),
        "cv_mae": float(summary_row["mae_mean"]),
        "cv_rmse": float(summary_row["rmse_mean"]),
        "holdout_mape": float(last_metrics["mape"]),
        "holdout_mae": float(last_metrics["mae"]),
        "holdout_start": str(last_metrics["test_start"]),
        "holdout_end": str(last_metrics["test_end"]),
        "forecast_start": future_index.min().date().isoformat(),
        "forecast_end": future_index.max().date().isoformat(),
        "forecast_sum": float(np.sum(forecast)),
        "forecast_mean": float(np.mean(forecast)),
        "forecast_min": float(np.min(forecast)),
        "forecast_max": float(np.max(forecast)),
        "imputed_days": int(traffic["is_imputed"].sum()),
    }
    return result, validation, summary, meta


# ---------------------------------------------------------------------------
# Экспорт
# ---------------------------------------------------------------------------

def format_date_columns(df: pd.DataFrame, date_only: tuple[str, ...] = (), datetime_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    result = df.copy()
    for column in date_only:
        if column in result.columns:
            result[column] = pd.to_datetime(result[column], errors="coerce").dt.strftime("%Y-%m-%d")
    for column in datetime_cols:
        if column in result.columns:
            result[column] = pd.to_datetime(result[column], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
    return result


def export_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8")
    log(f"  {path.name}: {len(df):,} строк".replace(",", " "))


def export_all(
    out_dir: Path,
    users: pd.DataFrame,
    sessions: pd.DataFrame,
    group_metrics: pd.DataFrame,
    stat_tests: pd.DataFrame,
    slice_metrics: pd.DataFrame,
    kpi_cards: pd.DataFrame,
    forecast_df: pd.DataFrame,
    validation: pd.DataFrame,
    model_summary: pd.DataFrame,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Экспорт CSV в {out_dir}")

    users_out = format_date_columns(
        users,
        date_only=("reg_date",),
        datetime_cols=("first_event_dt", "last_event_dt"),
    )
    export_csv(users_out, out_dir / "ab_users.csv")

    sessions_out = format_date_columns(
        sessions,
        date_only=("session_date", "reg_date"),
        datetime_cols=("session_dt",),
    )
    export_csv(sessions_out, out_dir / "ab_sessions.csv")

    export_csv(group_metrics, out_dir / "group_metrics.csv")
    export_csv(stat_tests, out_dir / "stat_tests.csv")
    export_csv(slice_metrics, out_dir / "slice_metrics.csv")
    export_csv(kpi_cards, out_dir / "kpi_cards.csv")

    forecast_out = format_date_columns(forecast_df, date_only=("event_dt",))
    export_csv(forecast_out, out_dir / "traffic_daily_forecast.csv")
    export_csv(validation, out_dir / "forecast_validation.csv")
    export_csv(model_summary, out_dir / "forecast_model_summary.csv")


# ---------------------------------------------------------------------------
# Превью-графики (matplotlib)
# ---------------------------------------------------------------------------

def _style_axes(ax) -> None:
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#9CA3AF")
    ax.spines["bottom"].set_color("#9CA3AF")


def plot_group_metrics(group_metrics: pd.DataFrame, stat_tests: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    gm = group_metrics.set_index("ab_group")
    tests = stat_tests.set_index("metric")
    panels = [
        ("session_conversion", "Конверсия сессии\nв транзакцию", "session_conversion", "Доля, %"),
        ("user_conversion", "Доля пользователей\nс транзакцией", "user_conversion", "Доля, %"),
        ("sessions_per_user", "Сессий на пользователя", "sessions_per_user", "Сессий"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.patch.set_facecolor("white")

    for ax, (column, title, test_key, unit) in zip(axes, panels):
        values, lows, highs = [], [], []
        for group in ["A", "B"]:
            values.append(gm.loc[group, column])
            low_col = {
                "session_conversion": "session_conversion_ci_low",
                "user_conversion": "user_conversion_ci_low",
                "sessions_per_user": "spu_ci_low",
            }[column]
            high_col = {
                "session_conversion": "session_conversion_ci_high",
                "user_conversion": "user_conversion_ci_high",
                "sessions_per_user": "spu_ci_high",
            }[column]
            lows.append(gm.loc[group, low_col])
            highs.append(gm.loc[group, high_col])

        x = np.arange(2)
        colors = [COLOR_A, COLOR_B]
        bars = ax.bar(x, values, width=0.56, color=colors, zorder=3)
        errors = [
            [max(0.0, values[i] - lows[i]) for i in range(2)],
            [max(0.0, highs[i] - values[i]) for i in range(2)],
        ]
        ax.errorbar(
            x, values, yerr=errors, fmt="none", ecolor="#374151", elinewidth=1.2,
            capsize=9, capthick=1.2, zorder=4,
        )

        for i, bar in enumerate(bars):
            label = f"{values[i] * 100:.1f} %" if unit == "Доля, %" else f"{values[i]:.2f}"
            ax.annotate(
                label,
                xy=(bar.get_x() + bar.get_width() / 2, highs[i]),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#111827",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(["Группа A", "Группа B"], fontsize=10)
        ax.set_title(title, fontsize=12.5, fontweight="bold", color="#111827", pad=12)
        ax.set_ylabel(unit, fontsize=9.5, color="#4B5563")
        _style_axes(ax)

        low_limit = min(lows)
        high_limit = max(highs)
        span = max(high_limit - low_limit, 1e-6)
        if unit == "Доля, %":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:.1f} %"))
            ax.set_ylim(max(0.0, low_limit - span * 0.30), min(1.0, high_limit + span * 0.55))
        else:
            ax.set_ylim(max(0.0, low_limit - span * 0.35), high_limit + span * 0.55)

        p_value = tests.loc[test_key, "p_value"] if test_key in tests.index else np.nan
        ax.text(
            0.02, 0.97, p_label(p_value),
            transform=ax.transAxes, ha="left", va="top", fontsize=10, color="#4B5563",
        )

    fig.suptitle(
        "A/B-тест: конверсия и вовлечённость (95 % доверительные интервалы)",
        fontsize=14.5, fontweight="bold", color="#111827", y=1.02,
    )
    fig.text(
        0.5, -0.03,
        f"{fmt_int(gm.loc['Все', 'users'])} пользователей, {fmt_int(gm.loc['Все', 'sessions'])} сессий; 27.10–10.11.2025",
        ha="center", fontsize=9.5, color="#6B7280",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  {path.name}")


def plot_slice_metrics(slice_metrics: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from matplotlib.patches import Patch

    dimensions = [
        ("city", "Город"),
        ("device", "Устройство"),
        ("age_group", "Возраст"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    fig.patch.set_facecolor("white")

    for col, (dimension, dimension_name) in enumerate(dimensions):
        data_all = slice_metrics[slice_metrics["dimension"] == dimension]
        data = data_all[data_all["reliable"] == 1]
        if data.empty:
            data = data_all
        values = (
            data[["dimension_value", "dimension_order"]]
            .drop_duplicates()
            .sort_values("dimension_order")["dimension_value"]
            .tolist()
        )
        x = np.arange(len(values))
        width = 0.38
        for row, (metric, low_col, high_col, title, unit) in enumerate(
            [
                ("session_conversion", "session_conversion_ci_low", "session_conversion_ci_high",
                 "Конверсия сессии в транзакцию", "Доля, %"),
                ("sessions_per_user", "spu_ci_low", "spu_ci_high",
                 "Сессий на пользователя", "Сессий"),
            ]
        ):
            ax = axes[row, col]
            for offset, group, color in [(-width / 2, "A", COLOR_A), (width / 2, "B", COLOR_B)]:
                subset = data[data["ab_group"] == group].set_index("dimension_value").reindex(values)
                metric_values = subset[metric].values
                lows = subset[low_col].values
                highs = subset[high_col].values
                errors = [
                    np.maximum(0.0, metric_values - lows),
                    np.maximum(0.0, highs - metric_values),
                ]
                ax.bar(x + offset, metric_values, width=width, color=color, label=f"Группа {group}", zorder=3)
                ax.errorbar(
                    x + offset, metric_values, yerr=errors, fmt="none", ecolor="#374151",
                    elinewidth=0.9, capsize=4, capthick=0.9, zorder=4,
                )

            ax.set_xticks(x)
            ax.set_xticklabels(
                values,
                rotation=25 if dimension == "city" else 0,
                ha="right" if dimension == "city" else "center",
                fontsize=9,
            )
            ax.set_title(f"{dimension_name}: {title.lower()}", fontsize=11.3, fontweight="bold", color="#111827", pad=8)
            ax.set_ylabel(unit, fontsize=9)
            _style_axes(ax)
            if unit == "Доля, %":
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:.0f} %"))
                conv_lows = data["session_conversion_ci_low"].dropna()
                conv_highs = data["session_conversion_ci_high"].dropna()
                if not conv_lows.empty:
                    ax.set_ylim(
                        max(0.0, float(conv_lows.min()) - 0.02),
                        min(1.0, float(conv_highs.max()) + 0.02),
                    )
            else:
                ax.set_ylim(0, max(10.0, float(np.nanmax(data["sessions_per_user"])) * 1.15))

    handles = [Patch(color=COLOR_A, label="Группа A"), Patch(color=COLOR_B, label="Группа B")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=10.5, bbox_to_anchor=(0.995, 1.005))
    fig.suptitle(
        "Метрики A/B-теста по срезам (95 % доверительные интервалы)",
        fontsize=14.5, fontweight="bold", color="#111827", y=1.02,
    )
    fig.text(
        0.5, -0.015,
        "Показаны только ячейки с ≥ 30 пользователями и ≥ 100 сессиями. ДИ — Уилсон / t-интервал.",
        ha="center", fontsize=9, color="#6B7280",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  {path.name}")


def plot_forecast(forecast_df: pd.DataFrame, meta: dict, path: Path) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    data = forecast_df.copy()
    data["event_dt"] = pd.to_datetime(data["event_dt"])
    last_date = data.loc[data["is_forecast"] == 0, "event_dt"].max()
    window_start = last_date - pd.Timedelta(days=95)
    plot_data = data[data["event_dt"] >= window_start].copy()
    history = plot_data[plot_data["is_forecast"] == 0]
    future = plot_data[plot_data["is_forecast"] == 1]

    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    fig.patch.set_facecolor("white")
    ax.plot(history["event_dt"], history["visits_fact"], color="#111827", linewidth=1.5, label="Факт")
    ax.plot(
        history["event_dt"], history["visits_model"], color="#2E5BFF", linewidth=1.1,
        linestyle="--", alpha=0.75, label="Модель (fitted)",
    )
    ax.plot(future["event_dt"], future["forecast"], color=COLOR_B, linewidth=2.4, label="Прогноз")
    ax.fill_between(
        future["event_dt"], future["ci_low"], future["ci_high"],
        color=COLOR_B, alpha=0.18, label="90 % ДИ",
    )
    ax.axvline(last_date, color="#9CA3AF", linestyle=":", linewidth=1.4)
    ax.annotate(
        f"Прогноз на {len(future)} дн.: {meta['forecast_start']} — {meta['forecast_end']}",
        xy=(last_date, ax.get_ylim()[1]), xytext=(8, -14), textcoords="offset points",
        fontsize=9.5, color="#6B7280", va="top",
    )
    ax.set_title(
        "Ежедневная посещаемость: факт и прогноз",
        fontsize=14.5, fontweight="bold", color="#111827", pad=14,
    )
    ax.set_ylabel("Визиты в день", fontsize=10, color="#4B5563")
    ax.set_xlabel("")
    _style_axes(ax)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " ")))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, ncol=4)
    ax.text(
        0.995, 0.03,
        f"Модель: {meta['model']}  ·  CV MAPE {meta['cv_mape']:.1f} %  ·  MAE {meta['cv_mae']:.0f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="#6B7280",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  {path.name}")


# ---------------------------------------------------------------------------
# Отчёт и инструкция
# ---------------------------------------------------------------------------

def build_report(
    users: pd.DataFrame,
    sessions: pd.DataFrame,
    group_metrics: pd.DataFrame,
    stat_tests: pd.DataFrame,
    slice_metrics: pd.DataFrame,
    forecast_meta: dict,
    forecast_df: pd.DataFrame,
) -> str:
    gm = group_metrics.set_index("ab_group")
    tests = stat_tests.set_index("metric")
    valid_users = users[users["ab_group"].isin(["A", "B"])]
    sessions_min = sessions["session_dt"].min()
    sessions_max = sessions["session_dt"].max()

    lines = []
    lines.append("# A/B-тест и прогноз посещаемости: итоги расчёта")
    lines.append("")
    lines.append(f"Дата расчёта: {datetime.now():%d.%m.%Y %H:%M}")
    lines.append("")
    lines.append("## 1. Данные")
    lines.append("")
    lines.append(f"- Пользователей загружено: **{fmt_int(len(users))}**; в A/B-анализе: **{fmt_int(len(valid_users))}** "
                 f"(группа A — {fmt_int(gm.loc['A', 'users'])}, группа B — {fmt_int(gm.loc['B', 'users'])}).")
    lines.append(
        f"- Сессий: **{fmt_int(len(sessions))}** (в A/B — {fmt_int(gm.loc['Все', 'sessions'])}); "
        f"период событий: **{sessions_min:%d.%m.%Y} — {sessions_max:%d.%m.%Y}**."
    )
    lines.append(f"- Источники: `sessions_per_user.csv`, `all_sessions.csv`, `events.csv`, `daily_metrics_visits.csv`, "
                 f"`users_ab.csv` (возраст).")
    lines.append("")
    lines.append("## 2. Ключевые метрики")
    lines.append("")
    lines.append("| Метрика | Группа A | Группа B | Разница B−A | p-value | Вывод |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for metric in ["session_conversion", "user_conversion", "sessions_per_user", "avg_user_conversion_rate"]:
        row = tests.loc[metric]
        if metric in ("session_conversion", "user_conversion", "avg_user_conversion_rate"):
            a_text, b_text = fmt_pct(row["value_a"]), fmt_pct(row["value_b"])
            diff_number = f"{(row['value_b'] - row['value_a']) * 100:+.2f}".replace(".", ",")
            diff_text = f"{diff_number} п.п."
        else:
            a_text, b_text = fmt_num(row["value_a"]), fmt_num(row["value_b"])
            diff_text = f"{row['diff_abs']:+.2f}".replace(".", ",")
        lines.append(
            f"| {row['metric_name']} | {a_text} | {b_text} | {diff_text} | {fmt_p(row['p_value'])} | {row['conclusion']} |"
        )
    lines.append("")
    lines.append(
        f"**Главный вывод.** Конверсия в транзакцию статистически не различается "
        f"(сессии: {fmt_pct(gm.loc['A', 'session_conversion'])} против {fmt_pct(gm.loc['B', 'session_conversion'])}, "
        f"{p_label(tests.loc['session_conversion', 'p_value'])}). "
        f"При этом группа B значимо вовлекает пользователей интенсивнее: "
        f"{fmt_num(gm.loc['A', 'sessions_per_user'])} против {fmt_num(gm.loc['B', 'sessions_per_user'])} сессий на пользователя "
        f"(+{fmt_pct(tests.loc['sessions_per_user', 'lift_pct'])}), {p_label(tests.loc['sessions_per_user', 'p_value'])}."
    )
    active = users[users["ab_group"].isin(["A", "B"])].groupby("ab_group")[
        ["active_days", "sessions_per_active_day"]
    ].mean()
    lines.append("")
    lines.append(
        f"**Нюанс интерпретации.** Пользователи B активны дольше "
        f"({fmt_num(active.loc['B', 'active_days'], 1)} дня против {fmt_num(active.loc['A', 'active_days'], 1)}) "
        f"и делают больше сессий в активный день "
        f"({fmt_num(active.loc['B', 'sessions_per_active_day'])} против {fmt_num(active.loc['A', 'sessions_per_active_day'])}). "
        f"То есть прирост сессий на пользователя связан и с длительностью участия, и с интенсивностью."
    )
    lines.append("")
    lines.append("## 3. Статистические тесты")
    lines.append("")
    lines.append("| Метрика | Тест | Статистика | p-value | 95 % ДИ разницы |")
    lines.append("|---|---|---:|---:|---|")
    for _, row in stat_tests.iterrows():
        ci_text = f"{row['ci_diff_low']:.4f}; {row['ci_diff_high']:.4f}".replace(".", ",")
        statistic_text = f"{row['statistic']:,.3f}".replace(",", " ").replace(".", ",")
        lines.append(
            f"| {row['metric_name']} | {row['test']} | {statistic_text} | "
            f"{fmt_p_auto(row['p_value'])} | {ci_text} |"
        )
    lines.append("")
    lines.append("## 4. Срезы")
    lines.append("")
    reliable = slice_metrics[(slice_metrics["reliable"] == 1) & (slice_metrics["significant_fdr"] == True)]  # noqa: E712
    if reliable.empty:
        lines.append("После поправки Бенджамини–Хохберга значимых различий внутри срезов не обнаружено.")
    else:
        lines.append("Значимые после FDR-поправки различия (только надёжные ячейки):")
        lines.append("")
        lines.append("| Срез | Значение | Разница B−A, п.п. | p-value (FDR) |")
        lines.append("|---|---|---:|---:|")
        for _, row in reliable.drop_duplicates(["dimension", "dimension_value"]).iterrows():
            lines.append(
                f"| {row['dimension_name']} | {row['dimension_value']} | {row['diff_pp']:+.2f} | {fmt_p_auto(row['p_value_fdr'])} |"
            )
    lines.append("")
    lines.append("Полные результаты по city / device / age_group — в `slice_metrics.csv` "
                 "(включая доверительные интервалы, размеры выборок и флаг надёжности).")
    lines.append("")
    lines.append("## 5. Прогноз посещаемости")
    lines.append("")
    lines.append(f"- Модель: **{forecast_meta['model']}** (выбрана по кросс-валидации, {CV_FOLDS} фолда по {CV_HORIZON} дней).")
    lines.append(f"- Качество: CV MAPE **{forecast_meta['cv_mape']:.2f} %**, MAE **{forecast_meta['cv_mae']:.0f}** визитов; "
                 f"на последнем hold-out ({forecast_meta['holdout_start']} — {forecast_meta['holdout_end']}) "
                 f"MAPE {forecast_meta['holdout_mape']:.2f} %.")
    lines.append(f"- Горизонт: **{forecast_meta['forecast_start']} — {forecast_meta['forecast_end']}**; "
                 f"суммарно **{fmt_int(forecast_meta['forecast_sum'])}** визитов, в среднем "
                 f"**{fmt_int(forecast_meta['forecast_mean'])}** в день (90 % ДИ на графике).")
    lines.append(f"- Восстановлено пропущенных дней в истории: {forecast_meta['imputed_days']}.")
    lines.append("")
    lines.append("## 6. Ограничения")
    lines.append("")
    lines.append("- p-value и доверительные интервалы рассчитаны на полной выборке; в DataLens они выводятся из готовых таблиц "
                 "и не пересчитываются при интерактивных фильтрах.")
    lines.append("- Доля пользователей с транзакцией близка к 100 % (эффект потолка), поэтому основной метрикой конверсии "
                 "выбрана конверсия на уровне сессий.")
    lines.append("- Период A/B-событий — 15 дней (27.10–10.11.2025); дневной ряд посещаемости охватывает 21.05–17.11.2025.")
    lines.append("- `holiday_flag` в данных практически совпадает с выходными (52 из 57 дней), поэтому прогноз учитывает "
                 "недельную сезонность, а не отдельный эффект праздников.")
    lines.append("")
    lines.append("## 7. Файлы")
    lines.append("")
    for name, description in [
        ("ab_users.csv", "пользовательский факт: группа, город, устройство, возраст, конверсия, активность"),
        ("ab_sessions.csv", "сессионный факт: дата, группа, срезы, транзакция, длительность (основной датасет)"),
        ("group_metrics.csv", "KPI по группам + 95 % ДИ"),
        ("stat_tests.csv", "проверки гипотез и p-value"),
        ("slice_metrics.csv", "метрики по city / device / age_group + ДИ и FDR"),
        ("kpi_cards.csv", "готовые значения для карточек KPI"),
        ("traffic_daily_forecast.csv", "факт, fitted, прогноз и 90 % ДИ по дням"),
        ("forecast_validation.csv", "метрики моделей по фолдам"),
        ("forecast_model_summary.csv", "средние метрики моделей и выбранная модель"),
    ]:
        lines.append(f"- `{name}` — {description}.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Инструкция по сборке дашборда в DataLens
# ---------------------------------------------------------------------------

def build_datalens_guide(
    users: pd.DataFrame,
    sessions: pd.DataFrame,
    group_metrics: pd.DataFrame,
    stat_tests: pd.DataFrame,
    slice_metrics: pd.DataFrame,
    kpi_cards: pd.DataFrame,
    forecast_df: pd.DataFrame,
    forecast_meta: dict,
) -> str:
    gm = group_metrics.set_index("ab_group")
    tests = stat_tests.set_index("metric")
    n_users = len(users)
    n_valid = int(users["ab_group"].isin(["A", "B"]).sum())
    n_sessions = len(sessions)
    p_conv = tests.loc["session_conversion", "p_value"]
    p_spu = tests.loc["sessions_per_user", "p_value"]
    guide = []
    guide.append("# Дашборд DataLens: A/B-тест и прогноз посещаемости")
    guide.append("")
    guide.append("Инструкция описывает сборку панели из CSV, которые создаёт `datalens_dashboard.py`.")
    guide.append("")
    guide.append("> Готовый интерактивный дашборд без арендатора DataLens уже собран: `dashboard.html` (открывается в браузере). Эта инструкция — для публикации в самом DataLens.")
    guide.append("")
    guide.append("## 0. Кратко о результатах")
    guide.append("")
    guide.append(
        f"- Пользователей: **{fmt_int(n_users)}**, в A/B-анализе **{fmt_int(n_valid)}**; "
        f"сессий **{fmt_int(n_sessions)}** (в A/B — {fmt_int(gm.loc['Все', 'sessions'])})."
    )
    guide.append(f"- Конверсия сессии: A — **{fmt_pct(gm.loc['A', 'session_conversion'])}**, B — **{fmt_pct(gm.loc['B', 'session_conversion'])}**, **{p_label(p_conv)}**.")
    guide.append(f"- Сессий на пользователя: A — **{fmt_num(gm.loc['A', 'sessions_per_user'])}**, B — **{fmt_num(gm.loc['B', 'sessions_per_user'])}**, **{p_label(p_spu)}**.")
    guide.append(f"- Прогноз: **{forecast_meta['forecast_start']} — {forecast_meta['forecast_end']}**, модель {forecast_meta['model']}, CV MAPE {forecast_meta['cv_mape']:.1f} %.")
    guide.append("")
    guide.append("## 1. Файлы для загрузки")
    guide.append("")
    guide.append("Все файлы лежат в `datalens_data/`. Кодировка UTF-8, разделитель — запятая, десятичная точка.")
    guide.append("")
    guide.append("| Файл | Зерно | Строк | Назначение |")
    guide.append("|---|---|---:|---|")
    guide.append(f"| `ab_sessions.csv` | сессия | {fmt_int(n_sessions)} | основной факт A/B: дата, группа, срезы, транзакция |")
    guide.append(f"| `ab_users.csv` | пользователь | {fmt_int(n_users)} | демография, конверсия пользователя, активность |")
    guide.append(f"| `group_metrics.csv` | группа | {len(group_metrics)} | KPI и 95 % ДИ для столбчатых диаграмм |")
    guide.append(f"| `stat_tests.csv` | метрика | {len(stat_tests)} | p-value, тесты, выводы |")
    guide.append(f"| `slice_metrics.csv` | срез × группа | {len(slice_metrics)} | city / device / age_group, ДИ, FDR |")
    guide.append(f"| `kpi_cards.csv` | KPI × группа | {len(kpi_cards)} | значения для карточек-индикаторов |")
    guide.append(f"| `traffic_daily_forecast.csv` | день | {len(forecast_df)} | факт, fitted, прогноз, 90 % ДИ |")
    guide.append(f"| `forecast_validation.csv` | модель × фолд | {CV_FOLDS * 3} | качество моделей |")
    guide.append("| `forecast_model_summary.csv` | модель | 3 | средние метрики и выбор модели |")
    guide.append("| `dashboard.html` | страница | — | готовый интерактивный дашборд в стиле DataLens |")
    guide.append("")
    guide.append("## 2. Подключение")
    guide.append("")
    guide.append("1. Откройте DataLens → **Создать воркбук**.")
    guide.append("2. **Подключения → Создать → Файлы**.")
    guide.append("3. Загрузите все CSV из `datalens_data/` (каждый станет таблицей подключения).")
    guide.append("4. Для каждой таблицы создайте датасет: **Создать датасет → выберите таблицу**.")
    guide.append("5. Проверьте типы: `session_dt`, `session_date`, `reg_date`, `event_dt`, `first_event_dt`, `last_event_dt` — **Дата/Дата и время**;")
    guide.append("   `has_transaction`, `is_complete`, `converted_user`, `user_converted`, `is_forecast` — **Целое число**;")
    guide.append("   `session_conversion`, `sessions_per_user`, `p_value` — **Дробное число**.")
    guide.append("")
    guide.append("> `ab_sessions.csv` — главный датасет: в нём уже есть и группа, и город, и устройство, и возраст, и дата сессии. Поэтому один набор фильтров работает для всех графиков A/B.")
    guide.append("")
    guide.append("## 3. Поля и вычисляемые показатели")
    guide.append("")
    guide.append("### ab_sessions.csv")
    guide.append("")
    guide.append("| Поле | Смысл |")
    guide.append("|---|---|")
    guide.append("| `session_uid` | уникальный ключ сессии (`user_id_session_id`) |")
    guide.append("| `session_dt`, `session_date` | дата и время / дата начала сессии |")
    guide.append("| `ab_group` | A или B (`Не указан` — 19 пользователей без группы) |")
    guide.append("| `city`, `device`, `age_group` | срезы; `age_group`: 18-25, 26-35, 36-45, 45+, <18, Не указан |")
    guide.append("| `has_transaction` | 1, если в сессии была транзакция |")
    guide.append("| `is_complete` | 1, если сессия завершена |")
    guide.append("| `user_converted` | 1, если у пользователя есть хотя бы одна транзакция |")
    guide.append("| `user_sessions_complete` | число завершённых сессий пользователя (для справки) |")
    guide.append("")
    guide.append("Вычисляемые поля (создаются в датасете `ab_sessions`):")
    guide.append("")
    guide.append("| Поле | Формула DataLens | Формат |")
    guide.append("|---|---|---|")
    guide.append("| `Пользователи` | `COUNTD([user_id])` | Целое |")
    guide.append("| `Сессии` | `COUNTD([session_uid])` | Целое |")
    guide.append("| `Конверсия сессий` | `AVG([has_transaction])` | Проценты, 1 знак |")
    guide.append("| `Доля конвертированных` | `COUNTD_IF([user_id], [user_converted] = 1) / COUNTD([user_id])` | Проценты, 1 знак |")
    guide.append("| `Сессий на пользователя` | `COUNTD_IF([session_uid], [is_complete] = 1) / COUNTD([user_id])` | Число, 2 знака |")
    guide.append("")
    guide.append("> Если в вашей версии DataLens нет `COUNTD_IF`, замените на `COUNTD([user_id])` с фильтром `user_converted = 1` на уровне чарта или посчитайте показатель в `group_metrics.csv`.")
    guide.append("")
    guide.append("### ab_users.csv")
    guide.append("")
    guide.append("Поля: `user_id`, `ab_group`, `city`, `device`, `age`, `age_group`, `reg_date`, `sessions_count`, `txn_sessions`, `converted_user`, `conversion_rate`, `median_session_duration_min`, `events_per_session`, `first_event_dt`, `last_event_dt`, `active_days`, `sessions_per_active_day`.")
    guide.append("")
    guide.append("Показатели: `COUNT([user_id])`, `AVG([converted_user])`, `AVG([sessions_count])`, `AVG([conversion_rate])`.")
    guide.append("")
    guide.append("> Фильтр по дате в `ab_users` логичнее строить по `reg_date` или `first_event_dt`; для фильтра по дате теста используйте `ab_sessions.session_date`.")
    guide.append("")
    guide.append("### group_metrics.csv и slice_metrics.csv")
    guide.append("")
    guide.append("Это уже агрегаты: одна строка = группа (или срез × группа). В них есть точечная оценка и готовые границы ДИ, поэтому их удобно выводить без пересчёта.")
    guide.append("")
    guide.append("Ключевые поля: `session_conversion`, `session_conversion_ci_low`, `session_conversion_ci_high`, `sessions_per_user`, `spu_ci_low`, `spu_ci_high`, `conv_ci_text`, `spu_ci_text`, `users`, `sessions`, `p_value`, `p_value_fdr`, `reliable`.")
    guide.append("")
    guide.append("### traffic_daily_forecast.csv")
    guide.append("")
    guide.append("`event_dt` — дата; `visits_fact` — факт (пусто в будущем); `visits_model` — fitted + прогноз; `forecast` — только прогноз; `ci_low`, `ci_high` — 90 % ДИ; `is_forecast` — 0/1; `is_imputed` — восстановленный день.")
    guide.append("")
    guide.append("## 4. Макет дашборда")
    guide.append("")
    guide.append("```")
    guide.append("+----------------------------------------------------------------------------------+")
    guide.append("|  ФИЛЬТРЫ: [Период] [Город] [Устройство] [Возраст] [Группа A/B]                   |")
    guide.append("+----------------------------------------------------------------------------------+")
    guide.append("|  KPI: пользователи | конверсия A/B | p-value | сессий на пользователя            |")
    guide.append("+----------------------------------------------------------------------------------+")
    guide.append("|  Столбцы: конверсия по A/B    |  Столбцы: сессии на пользователя по A/B            |")
    guide.append("+----------------------------------------------------------------------------------+")
    guide.append("|  Срезы: город                 |  Срезы: устройство      |  Срезы: возраст          |")
    guide.append("+----------------------------------------------------------------------------------+")
    guide.append("|  Временной ряд: факт посещаемости + прогноз + 90 % ДИ                             |")
    guide.append("+----------------------------------------------------------------------------------+")
    guide.append("|  Таблица: статистические тесты (p-value, ДИ, вывод)                              |")
    guide.append("+----------------------------------------------------------------------------------+")
    guide.append("```")
    guide.append("")
    guide.append("Рекомендуется сделать две вкладки: **A/B-результаты** (KPI, группы, срезы) и **Прогноз** (временной ряд). Так фильтры дат не конфликтуют: у A/B окно 27.10–10.11.2025, у прогноза — 21.05–17.11.2025.")
    guide.append("")
    guide.append("## 5. Настройка графиков")
    guide.append("")
    guide.append("### 5.1. KPI-карточки")
    guide.append("")
    guide.append("Создайте 4 индикатора:")
    guide.append("")
    guide.append("1. **Пользователи** — датасет `ab_sessions`, мера `COUNTD([user_id])`, формат «Целое».")
    guide.append("2. **Конверсия сессий** — датасет `ab_sessions`, мера `AVG([has_transaction])`, формат «Проценты», 1 знак.")
    guide.append("3. **Сессий на пользователя** — датасет `ab_sessions`, вычисляемое поле `COUNTD_IF([session_uid], [is_complete] = 1) / COUNTD([user_id])`, 2 знака.")
    guide.append("4. **p-value** — датасет `stat_tests` (или `kpi_cards`), мера `AVG([p_value])`, фильтр чарта `metric = session_conversion`; формат «Число», 3 знака. Рядом подпись «Z-тест, A vs B».")
    guide.append("")
    guide.append("Для сравнения A/B добавьте на карточку конверсии группировку `ab_group` или сделайте две карточки с фильтром `ab_group = A` и `ab_group = B`.")
    guide.append("")
    guide.append("### 5.2. Конверсия по группам с 95 % ДИ")
    guide.append("")
    guide.append("Датасет `group_metrics`:")
    guide.append("")
    guide.append("- Тип: **Линейчатая диаграмма** (столбцы).")
    guide.append("- Ось X: `ab_group`; мера: `session_conversion`; цвет: `ab_group`.")
    guide.append("- Сортировка: A, B (по `ab_group`).")
    guide.append("- Подсказка: `conv_ci_text` — покажет «76,7 % [75,9 %; 77,4 %]».")
    guide.append("- Подписи значений: включить, формат «Проценты», 1 знак.")
    guide.append("")
    guide.append("**Как показать сами интервалы.** В стандартной столбчатой диаграмме DataLens нет «усов» погрешности. Рабочие варианты:")
    guide.append("")
    guide.append("1. **Комбинированная диаграмма**: столбцы `session_conversion` + линии `session_conversion_ci_low` и `session_conversion_ci_high`. Линии показывают границы интервала (отключите маркеры).")
    guide.append("2. **Таблица** «Группа / Конверсия / 95 % ДИ» рядом с диаграммой — точные значения.")
    guide.append("3. Если в вашем тенанте доступна **«Диаграмма с интервалами»**, выберите нижнюю и верхнюю границы (`*_ci_low`, `*_ci_high`).")
    guide.append("")
    guide.append("В комплекте уже есть превью `preview_groups.png` с усами — его можно использовать как эталон вида.")
    guide.append("")
    guide.append("### 5.3. Сессии на пользователя по группам")
    guide.append("")
    guide.append("Датасет `group_metrics`, тип «Линейчатая», X — `ab_group`, мера — `sessions_per_user`, подсказка — `spu_ci_text`, цвет — `ab_group`. Формат числа 2 знака.")
    guide.append("")
    guide.append("### 5.4. Срезы city / device / age_group")
    guide.append("")
    guide.append("Создайте три столбчатые диаграммы на датасете `slice_metrics`:")
    guide.append("")
    guide.append("| Диаграмма | Фильтр чарта | X | Цвет | Мера | Подсказка |")
    guide.append("|---|---|---|---|---|---|")
    guide.append("| Город | `dimension = city` | `dimension_value` | `ab_group` | `session_conversion` | `conv_ci_text`, `users`, `p_value_fdr` |")
    guide.append("| Устройство | `dimension = device` | `dimension_value` | `ab_group` | `session_conversion` | то же |")
    guide.append("| Возраст | `dimension = age_group` | `dimension_value` | `ab_group` | `session_conversion` | то же |")
    guide.append("")
    guide.append("Сортировка — по `dimension_order`. Фильтр `reliable = 1` скроет ячейки с < 30 пользователями. Для метрики «сессии на пользователя» продублируйте диаграммы с мерой `sessions_per_user` (или сделайте вторую строку дашборда).")
    guide.append("")
    guide.append("### 5.5. Временной ряд и прогноз")
    guide.append("")
    guide.append("Датасет `traffic_daily_forecast`:")
    guide.append("")
    guide.append("- Тип: **Линейная диаграмма**; X — `event_dt`.")
    guide.append("- Меры: `visits_fact` (факт), `forecast` (прогноз), `visits_model` (линия модели, пунктир).")
    guide.append("- Дополнительно: `ci_low` и `ci_high` пунктиром или областью — границы 90 % ДИ.")
    guide.append("- Вертикальная линия на дату окончания факта (`2025-11-17`) — через «Линии»/«Пороги» или аннотацию.")
    guide.append("- Формат X: `dd.MM`; Y: целое с разделителем тысяч.")
    guide.append("- Подпись: «Модель: " + forecast_meta["model"] + ", CV MAPE " + f"{forecast_meta['cv_mape']:.1f}" + " %».")
    guide.append("")
    guide.append("Если DataLens разрывает линию на пустых `visits_fact`, включите «Соединять пропуски» или используйте `visits_model` как непрерывную линию.")
    guide.append("")
    guide.append("### 5.6. Таблица статистических тестов")
    guide.append("")
    guide.append("Датасет `stat_tests`, тип «Таблица»: `metric_name`, `value_a`, `value_b`, `diff_abs`, `ci_diff_low`, `ci_diff_high`, `p_value`, `conclusion`. Форматы: значения — проценты/числа, p-value — 3 знака.")
    guide.append("")
    guide.append("## 6. Фильтры и интерактивность")
    guide.append("")
    guide.append("Добавьте контролы (виджет «Селектор»/«Период»):")
    guide.append("")
    guide.append("| Контрол | Поле | Датасет |")
    guide.append("|---|---|---|")
    guide.append("| Период | `session_date` | `ab_sessions` |")
    guide.append("| Город | `city` | `ab_sessions` |")
    guide.append("| Устройство | `device` | `ab_sessions` |")
    guide.append("| Возраст | `age_group` | `ab_sessions` |")
    guide.append("| Группа | `ab_group` | `ab_sessions` |")
    guide.append("")
    guide.append("Все графики на `ab_sessions` будут реагировать на эти фильтры. Графики на `group_metrics`/`slice_metrics` — статические агрегаты: фильтр по городу/устройству можно эмулировать, оставив в `slice_metrics` только нужные строки, но ДИ и p-value не пересчитываются. Это осознанный компромисс: p-value нельзя корректно посчитать формулой DataLens.")
    guide.append("")
    guide.append("Для графика прогноза сделайте отдельный селектор периода, привязанный к `traffic_daily_forecast.event_dt`: у него другой временной диапазон.")
    guide.append("")
    guide.append("## 7. Публикация")
    guide.append("")
    guide.append("1. Проверьте, что у каждого чарта задан датасет и формат осей.")
    guide.append("2. **Сохранить** → **Опубликовать**.")
    guide.append("3. Настройте доступ: команда/отдельные пользователи, режим «Просмотр».")
    guide.append("4. Ссылку на опубликованный дашборд добавьте в тикет/презентацию.")
    guide.append("")
    guide.append("## 8. Ограничения и как их трактовать")
    guide.append("")
    guide.append("- **p-value статично.** Оно рассчитано на полной выборке A/B (27.10–10.11.2025). При фильтрации в DataLens карточка p-value не пересчитывается — это ожидаемо.")
    guide.append("- **ДИ статичны** по той же причине. Для срезов city/device/age_group они посчитаны заранее и лежат в `slice_metrics.csv`.")
    guide.append("- **Конверсия пользователей ≈ 99,6 %** — эффект потолка. Основная метрика — конверсия сессий.")
    guide.append("- **Дата A/B** — это дата начала сессии; у пользователя может быть несколько сессий в разные дни.")
    guide.append("- **Возраст**: 150 пользователей без возраста (в срезах — «Не указан»), 22 пользователя младше 18 (категория «<18»). Границы: 18-25 = 18–25, 26-35 = 26–35, 36-45 = 36–44, 45+ = 45 и старше.")
    guide.append("- **Пропуски в дневном ряду**: 4 дня восстановлены по тому же дню недели; в CSV есть флаг `is_imputed`.")
    guide.append("- **Праздники**: `holiday_flag` почти дублирует выходные, поэтому модель использует недельную сезонность; отдельный коэффициент праздника нестабилен.")
    guide.append("")
    guide.append("## 9. Перезапуск расчёта")
    guide.append("")
    guide.append("```powershell")
    guide.append("cd C:/Users/Пользователь/PycharmProjects/PythonProject4/ANAL")
    guide.append("..\\.venv\\Scripts\\python.exe datalens_dashboard.py")
    guide.append("```")
    guide.append("")
    guide.append("Параметры: `--data-dir`, `--out-dir`, `--horizon`, `--simulations`, `--skip-plots`.")
    guide.append("")
    guide.append("## 10. Что смотреть в первую очередь")
    guide.append("")
    guide.append(f"1. Конверсия сессий: A {fmt_pct(gm.loc['A', 'session_conversion'])} vs B {fmt_pct(gm.loc['B', 'session_conversion'])}, {p_label(p_conv)} — различий нет.")
    guide.append(f"2. Сессии на пользователя: A {fmt_num(gm.loc['A', 'sessions_per_user'])} vs B {fmt_num(gm.loc['B', 'sessions_per_user'])}, {p_label(p_spu)} — B значимо вовлекает сильнее.")
    guide.append(f"3. Прогноз на {forecast_meta['forecast_start']} — {forecast_meta['forecast_end']}: около {fmt_int(forecast_meta['forecast_mean'])} визитов в день, CV MAPE {forecast_meta['cv_mape']:.1f} %.")
    guide.append("")
    guide.append("Полные таблицы и превью — в той же папке `datalens_data/`.")
    guide.append("")
    return "\n".join(guide)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Расчёт A/B-метрик и прогноза посещаемости, экспорт для DataLens"
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="каталог с исходными CSV")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="каталог для результатов")
    parser.add_argument("--horizon", type=int, default=FORECAST_HORIZON, help="горизонт прогноза, дней")
    parser.add_argument("--simulations", type=int, default=SIMULATIONS, help="число симуляций для ДИ")
    parser.add_argument("--skip-plots", action="store_true", help="не строить превью-графики")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 72)
    log("DataLens: A/B-тест + прогноз посещаемости")
    log("=" * 72)

    sources = load_sources(data_dir)
    users = prepare_users(sources["users_raw"], sources["users_meta"], sources["events"])
    sessions = prepare_sessions(sources["sessions_raw"], users, sources["events"])

    if not users["ab_group"].isin(["A", "B"]).any():
        raise ValueError("В данных нет пользователей с группами A/B — проверьте sessions_per_user.csv")

    log(
        f"Подготовлено: {fmt_int(len(users))} пользователей, {fmt_int(len(sessions))} сессий; "
        f"период сессий {sessions['session_dt'].min():%d.%m.%Y} — {sessions['session_dt'].max():%d.%m.%Y}"
    )

    log("Расчёт KPI, тестов и срезов")
    group_metrics = compute_group_metrics(users, sessions)
    stat_tests = compute_stat_tests(users, sessions)
    slice_metrics = compute_slice_metrics(users, sessions)
    kpi_cards = build_kpi_cards(users, sessions, group_metrics, stat_tests)

    log("Прогноз посещаемости")
    traffic = prepare_traffic(sources["traffic"])
    forecast_df, validation, model_summary, forecast_meta = build_forecast(
        traffic, horizon=args.horizon, simulations=args.simulations
    )

    export_all(
        out_dir,
        users,
        sessions,
        group_metrics,
        stat_tests,
        slice_metrics,
        kpi_cards,
        forecast_df,
        validation,
        model_summary,
    )

    if not args.skip_plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "axes.unicode_minus": False,
                "figure.facecolor": "white",
                "axes.facecolor": "white",
            }
        )
        log("Построение превью-графиков")
        plot_group_metrics(group_metrics, stat_tests, out_dir / "preview_groups.png")
        plot_slice_metrics(slice_metrics, out_dir / "preview_slices.png")
        plot_forecast(forecast_df, forecast_meta, out_dir / "preview_forecast.png")

    log("Формирование отчёта и инструкции DataLens")
    report = build_report(
        users, sessions, group_metrics, stat_tests, slice_metrics, forecast_meta, forecast_df
    )
    (out_dir / "report_summary.md").write_text(report, encoding="utf-8")

    guide = build_datalens_guide(
        users,
        sessions,
        group_metrics,
        stat_tests,
        slice_metrics,
        kpi_cards,
        forecast_df,
        forecast_meta,
    )
    (out_dir / "DATALENS_GUIDE.md").write_text(guide, encoding="utf-8")

    gm = group_metrics.set_index("ab_group")
    tests = stat_tests.set_index("metric")
    print()
    print("=" * 72)
    print("ИТОГИ")
    print("=" * 72)
    print(f"Пользователей: {fmt_int(len(users))} (в A/B: {fmt_int(gm.loc['Все', 'users'])})")
    print(
        f"Сессий: {fmt_int(len(sessions))} "
        f"(в A/B: {fmt_int(gm.loc['Все', 'sessions'])})"
    )
    print(
        f"Конверсия сессии: A {fmt_pct(gm.loc['A', 'session_conversion'])} | "
        f"B {fmt_pct(gm.loc['B', 'session_conversion'])} | "
        f"{p_label(tests.loc['session_conversion', 'p_value'])}"
    )
    print(
        f"Сессий на пользователя: A {fmt_num(gm.loc['A', 'sessions_per_user'])} | "
        f"B {fmt_num(gm.loc['B', 'sessions_per_user'])} | "
        f"{p_label(tests.loc['sessions_per_user', 'p_value'])} "
        f"(+{fmt_pct(tests.loc['sessions_per_user', 'lift_pct'])})"
    )
    print(
        f"Прогноз: {forecast_meta['forecast_start']} — {forecast_meta['forecast_end']}, "
        f"{forecast_meta['model']}, CV MAPE {forecast_meta['cv_mape']:.1f} %, "
        f"суммарно {fmt_int(forecast_meta['forecast_sum'])} визитов"
    )
    print()
    print(f"Результаты: {out_dir}")
    print(f"  report_summary.md, DATALENS_GUIDE.md, CSV, preview_*.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
