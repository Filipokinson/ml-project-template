"""Общие чистые функции загрузки и предобработки данных (без кастомных sklearn-классов).

Зачем этот модуль:
1. Чтобы `model.joblib` содержал ТОЛЬКО стандартный sklearn/xgboost/lightgbm/catboost/imblearn Pipeline
   и гарантированно загружался через `joblib.load()` в Streamlit, Dash или любом другом скрипте.
2. Чтобы при инференсе (единичная форма или загруженный CSV/Excel) данные проходили
   ровно ту же базовую очистку (пропуски, даты, типы, клиппинг), что и при обучении.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

MISSING_TOKENS = ["", " ", "NA", "N/A", "na", "n/a", "NULL", "null", "None", "none", "NaN", "nan", "?", "-"]


def _detect_csv_format(raw_bytes: bytes) -> tuple[str, str]:
    """Определяет кодировку (utf-8-sig / utf-8 / cp1251) и разделитель (,/;/\\t)."""
    sample = raw_bytes[:16384]
    encoding = "utf-8"
    for enc in ("utf-8-sig", "utf-8", "cp1251", "latin1"):
        try:
            text = sample.decode(enc)
            encoding = enc
            break
        except UnicodeDecodeError:
            continue
    else:
        text = sample.decode("utf-8", errors="ignore")

    lines = [line for line in text.splitlines() if line.strip()][:20]
    joined = "\n".join(lines)
    counts = {
        ",": joined.count(","),
        ";": joined.count(";"),
        "\t": joined.count("\t"),
    }
    sep = max(counts, key=counts.get)
    if counts[sep] == 0:
        sep = ","
    return encoding, sep


def load_dataset(path_or_buffer: str | Path | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    """Универсальная загрузка CSV (с автоподбором кодировки и разделителя), Excel, Parquet или JSON."""
    if isinstance(path_or_buffer, (str, Path)):
        path = Path(path_or_buffer)
        ext = path.suffix.lower()
        if ext == ".csv":
            raw = path.read_bytes()
            enc, sep = _detect_csv_format(raw)
            return pd.read_csv(io.BytesIO(raw), sep=sep, encoding=enc)
        if ext in (".xlsx", ".xls", ".xlsm"):
            return pd.read_excel(path)
        if ext == ".parquet":
            return pd.read_parquet(path)
        if ext == ".json":
            return pd.read_json(path)
        # Fallback: пробуем как CSV
        raw = path.read_bytes()
        enc, sep = _detect_csv_format(raw)
        return pd.read_csv(io.BytesIO(raw), sep=sep, encoding=enc)

    # Поток из st.file_uploader / BytesIO
    name = (filename or getattr(path_or_buffer, "name", "") or "").lower()
    ext = Path(name).suffix.lower()
    raw = path_or_buffer.read()
    if hasattr(path_or_buffer, "seek"):
        try:
            path_or_buffer.seek(0)
        except Exception:
            pass

    if ext in (".xlsx", ".xls", ".xlsm"):
        return pd.read_excel(io.BytesIO(raw))
    if ext == ".parquet":
        return pd.read_parquet(io.BytesIO(raw))
    if ext == ".json":
        return pd.read_json(io.BytesIO(raw))
    enc, sep = _detect_csv_format(raw)
    return pd.read_csv(io.BytesIO(raw), sep=sep, encoding=enc)


def clean_missing_tokens(df: pd.DataFrame, extra_tokens: list[str] | None = None) -> pd.DataFrame:
    """Заменяет строковые обозначения пропусков ('?', 'NA', 'null', '' и т.д.) на np.nan."""
    out = df.copy()
    tokens = set(MISSING_TOKENS)
    if extra_tokens:
        tokens.update(extra_tokens)

    str_cols = out.select_dtypes(include=["object", "string", "category"]).columns
    for col in str_cols:
        series = out[col]
        is_cat = isinstance(series.dtype, pd.CategoricalDtype)
        if is_cat:
            series = series.astype(object)
        mask_str = series.notna()
        if mask_str.any():
            stripped = series[mask_str].astype(str).str.strip()
            replace_mask = stripped.isin(tokens)
            if replace_mask.any():
                idx = stripped.index[replace_mask]
                series = series.astype(object)
                series.loc[idx] = np.nan
            else:
                series = series.where(~series.isna(), np.nan)
        out[col] = series.astype("category") if is_cat else series
    return out


def extract_date_features(
    df: pd.DataFrame,
    date_cols: list[str] | None,
    drop_original: bool = True,
) -> pd.DataFrame:
    """Извлекает календарные и циклические признаки из столбцов дат и удаляет исходный столбец."""
    out = df.copy()
    if not date_cols:
        return out

    for col in date_cols:
        if col not in out.columns:
            continue
        dt = pd.to_datetime(out[col], errors="coerce")
        out[f"{col}_year"] = dt.dt.year.astype("float64")
        out[f"{col}_month"] = dt.dt.month.astype("float64")
        out[f"{col}_day"] = dt.dt.day.astype("float64")
        out[f"{col}_dayofweek"] = dt.dt.dayofweek.astype("float64")
        out[f"{col}_quarter"] = dt.dt.quarter.astype("float64")
        out[f"{col}_is_weekend"] = np.where(dt.dt.dayofweek.notna(), (dt.dt.dayofweek >= 5).astype(float), np.nan)
        out[f"{col}_month_sin"] = np.sin(2 * np.pi * out[f"{col}_month"] / 12.0)
        out[f"{col}_month_cos"] = np.cos(2 * np.pi * out[f"{col}_month"] / 12.0)
        if drop_original:
            out = out.drop(columns=[col])
    return out


def normalize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит bool/boolean к float64/int и nullable string/category к object (с np.nan),
    чтобы SimpleImputer / OneHotEncoder / XGBoost / CatBoost не падали в pandas 2.x/3.x.
    """
    out = df.copy()
    for col in out.columns:
        dtype = out[col].dtype
        if pd.api.types.is_bool_dtype(dtype):
            # Сохраняем пропуски, если это nullable boolean
            if out[col].isna().any():
                out[col] = out[col].astype("float64")
            else:
                out[col] = out[col].astype("int64")
        elif isinstance(dtype, pd.CategoricalDtype):
            s = out[col].astype(object)
            out[col] = s.where(pd.notna(s), np.nan)
        elif pd.api.types.is_string_dtype(dtype) or dtype == object:
            s = out[col].astype(object)
            out[col] = s.where(pd.notna(s), np.nan)
        elif pd.api.types.is_extension_array_dtype(dtype) and pd.api.types.is_numeric_dtype(dtype):
            out[col] = out[col].astype("float64")
    return out


def apply_clip_bounds(df: pd.DataFrame, clip_bounds: dict[str, list[float]] | None) -> pd.DataFrame:
    """Аккуратно ограничивает (clip) числовые колонки по границам, рассчитанным строго на X_train."""
    out = df.copy()
    if not clip_bounds:
        return out
    for col, bounds in clip_bounds.items():
        if col in out.columns and len(bounds) == 2:
            low, high = bounds
            out[col] = pd.to_numeric(out[col], errors="coerce").clip(lower=low, upper=high)
    return out


def prepare_inference_features(df: pd.DataFrame, metadata: dict[str, Any] | None = None) -> pd.DataFrame:
    """Единая подготовка сырого DataFrame к вызову model.predict() / predict_proba()."""
    out = df.copy()
    meta = metadata or {}

    target_col = meta.get("target")
    if target_col and target_col in out.columns:
        out = out.drop(columns=[target_col])

    drop_cols = [c for c in meta.get("drop_cols", []) if c in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)

    out = clean_missing_tokens(out)

    date_cols = meta.get("date_cols", [])
    if date_cols:
        out = extract_date_features(out, date_cols, drop_original=True)

    # Приводим числовые признаки к float64 (на случай строк из форм/CSV)
    num_cols_expected = meta.get("numeric_cols", [])
    for col in num_cols_expected:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out = normalize_dtypes(out)

    # Клиппинг по границам X_train (только если при обучении использовался режим 'clip')
    clip_bounds = meta.get("clip_bounds")
    if clip_bounds:
        out = apply_clip_bounds(out, clip_bounds)

    # Выравниваем набор и порядок колонок под модель
    expected_cols = meta.get("model_feature_cols")
    if expected_cols:
        for col in expected_cols:
            if col not in out.columns:
                out[col] = np.nan
        out = out[expected_cols]

    return out
