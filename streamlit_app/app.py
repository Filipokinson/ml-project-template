"""Универсальное веб-приложение Streamlit для демонстрации результатов демоэкзамена (Этап 3).

Запуск:
    streamlit run streamlit_app/app.py

Ожидаемые файлы в папке `streamlit_app/artifacts/` (создаются автоматически в Разделе 6 ноутбука):
    - model.joblib
    - metadata.json
    - data_sample.csv
    - label_encoder.joblib (для классификации)
    - plots/*.png (сохранённые графики из ноутбука)

Также работает в запасном режиме (если просто положить `.joblib` и `.csv` рядом с app.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = APP_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from preprocess import load_dataset, prepare_inference_features

try:
    from streamlit_option_menu import option_menu

    HAS_OPTION_MENU = True
except Exception:
    HAS_OPTION_MENU = False

# ============================================================
# ⚙️ ЗАПАСНОЙ ПАСПОРТ (используется, если metadata.json не найден)
# ============================================================
FALLBACK_TITLE = "Демоэкзамен по машинному обучению"
FALLBACK_SUBTITLE = "Универсальный шаблон презентации и прогнозирования"
FALLBACK_AUTHOR = "Фамилия Имя Отчество"
FALLBACK_GROUP = "Группа"
FALLBACK_TEACHER = "Преподаватель"
FALLBACK_DATE = "2026"
FALLBACK_DESCRIPTION = "Запустите ноутбук до Раздела 6 — паспорт, метрики и графики подгрузятся автоматически."


# ------------------------------------------------------------
# Кэшированные загрузчики
# ------------------------------------------------------------
@st.cache_resource
def load_model(path_str: str):
    return joblib.load(path_str)


@st.cache_data
def load_metadata(path_str: str) -> dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data
def load_sample_df(path_str: str) -> pd.DataFrame:
    return load_dataset(path_str)


def find_artifact_files() -> dict[str, Path | None]:
    meta_path = ARTIFACTS_DIR / "metadata.json"
    model_path = ARTIFACTS_DIR / "model.joblib"
    le_path = ARTIFACTS_DIR / "label_encoder.joblib"
    data_path = ARTIFACTS_DIR / "data_sample.csv"

    if not model_path.exists():
        # Запасной поиск рядом с app.py
        candidates = sorted(APP_DIR.glob("*.joblib"))
        model_path = candidates[0] if candidates else None
    if not data_path.exists():
        csv_candidates = sorted(APP_DIR.glob("*.csv"))
        data_path = csv_candidates[0] if csv_candidates else None

    return {
        "meta": meta_path if meta_path.exists() else None,
        "model": model_path if model_path and model_path.exists() else None,
        "le": le_path if le_path.exists() else None,
        "data": data_path if data_path and data_path.exists() else None,
    }


def decode_predictions(preds: np.ndarray, label_encoder, meta: dict[str, Any]) -> np.ndarray:
    arr = np.asarray(preds).ravel()
    if meta.get("task_type") == "classification":
        if label_encoder is not None:
            try:
                return label_encoder.inverse_transform(arr.astype(int))
            except Exception:
                return arr
        class_names = meta.get("class_names", [])
        if class_names:
            try:
                return np.array([class_names[int(i)] if 0 <= int(i) < len(class_names) else str(i) for i in arr])
            except Exception:
                return arr
    return arr


def get_class_labels(label_encoder, meta: dict[str, Any], n_cols: int) -> list[str]:
    if meta.get("class_names") and len(meta["class_names"]) == n_cols:
        return [str(c) for c in meta["class_names"]]
    if label_encoder is not None and len(label_encoder.classes_) == n_cols:
        return [str(c) for c in label_encoder.classes_]
    return [f"Класс {i}" for i in range(n_cols)]


# ------------------------------------------------------------
# Инициализация страницы и загрузка артефактов
# ------------------------------------------------------------
files = find_artifact_files()
meta = load_metadata(str(files["meta"])) if files["meta"] else {}
df = load_sample_df(str(files["data"])) if files["data"] else None
model = load_model(str(files["model"])) if files["model"] else None
label_encoder = load_model(str(files["le"])) if files["le"] else None

TITLE = meta.get("title", FALLBACK_TITLE)
SUBTITLE = meta.get("subtitle", FALLBACK_SUBTITLE)
AUTHOR = meta.get("author", FALLBACK_AUTHOR)
GROUP = meta.get("group", FALLBACK_GROUP)
TEACHER = meta.get("teacher", FALLBACK_TEACHER)
DATE = meta.get("date", FALLBACK_DATE)
DESCRIPTION = meta.get("description", FALLBACK_DESCRIPTION)
TASK_TYPE = meta.get("task_type", "unknown")
TARGET = meta.get("target", "target")

st.set_page_config(
    page_title=TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Стили для аккуратного презентационного вида
st.markdown(
    """
    <style>
    .hero-box {
        padding: 2rem 2rem 1.5rem 2rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #f4f7fb 0%, #e9eef7 100%);
        border: 1px solid #d7e0ef;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #16243e;
        margin-bottom: 0.4rem;
    }
    .hero-sub {
        font-size: 1.15rem;
        color: #465b7d;
        margin-bottom: 1rem;
    }
    .hero-meta {
        font-size: 1.02rem;
        color: #1f2e47;
        line-height: 1.85;
    }
    .pred-card {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        background: #eef6f0;
        border: 1px solid #b7dfc0;
        margin: 0.8rem 0;
    }
    .pred-label {
        font-size: 0.92rem;
        color: #2f5e3b;
        margin-bottom: 0.25rem;
    }
    .pred-value {
        font-size: 1.9rem;
        font-weight: 700;
        color: #184a27;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.35rem !important;
        white-space: normal !important;
        word-break: break-word !important;
    }
    [data-testid="stMetricLabel"] {
        white-space: normal !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = ["Титульный лист", "Датасет и EDA", "Модели и метрики", "Предсказание"]

with st.sidebar:
    st.markdown(f"### 📊 ML-Дашборд")
    if TASK_TYPE == "classification":
        st.caption("Задача: классификация")
    elif TASK_TYPE == "regression":
        st.caption("Задача: регрессия")

    if HAS_OPTION_MENU:
        page = option_menu(
            menu_title="Навигация",
            options=PAGES,
            icons=["house", "bar-chart-line", "trophy", "magic"],
            default_index=0,
        )
    else:
        page = st.radio("Навигация", PAGES)

    st.divider()
    if model is not None:
        st.success(f"Модель: {meta.get('best_model_name', type(model).__name__)}")
    else:
        st.warning("Модель не найдена")
    if df is not None:
        st.caption(f"Сэмпл: {len(df)} строк × {df.shape[1]} кол.")


# ============================================================
# СТРАНИЦА 1: ТИТУЛЬНЫЙ ЛИСТ
# ============================================================
if page == "Титульный лист":
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-title">{TITLE}</div>
            <div class="hero-sub">{SUBTITLE}</div>
            <hr style="border:none; border-top:1px solid #cbd6e6; margin: 1rem auto; width: 60%;">
            <div class="hero-meta">
                <b>Автор:</b> {AUTHOR}<br>
                <b>Группа:</b> {GROUP}<br>
                <b>Преподаватель:</b> {TEACHER}<br>
                <b>Дата:</b> {DATE}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Описание проекта")
    st.write(DESCRIPTION)

    # KPI-карточки
    st.subheader("Ключевые показатели")
    ds_info = meta.get("dataset_info", {})
    metrics = meta.get("test_metrics", {})
    primary_key = meta.get("primary_metric", "")
    primary_val = metrics.get(primary_key)
    if primary_val is None and metrics:
        primary_key, primary_val = next(iter(metrics.items()))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        task_ru = "Классификация" if TASK_TYPE == "classification" else ("Регрессия" if TASK_TYPE == "regression" else "—")
        st.metric("Тип задачи", task_ru)
    with c2:
        n_rows_disp = ds_info.get("n_rows", len(df) if df is not None else "—")
        st.metric("Строк в датасете", f"{n_rows_disp}")
    with c3:
        st.metric("Лучшая модель", meta.get("best_model_name", type(model).__name__ if model else "—"))
    with c4:
        if primary_val is not None:
            st.metric(f"Метрика ({primary_key})", f"{primary_val:.4f}" if isinstance(primary_val, (int, float)) else str(primary_val))
        else:
            st.metric("Целевая переменная", TARGET)

    if not meta:
        st.info("Запустите ноутбук `01_classification_template.ipynb` или `02_regression_template.ipynb` до Раздела 6, чтобы заполнить все карточки, метрики и графики.")


# ============================================================
# СТРАНИЦА 2: ДАТАСЕТ И EDA
# ============================================================
elif page == "Датасет и EDA":
    st.header("Датасет и разведочный анализ (EDA)")
    if df is None:
        st.info("Положите `data_sample.csv` в `streamlit_app/artifacts/` (создаётся автоматически в Разделе 6 ноутбука).")
    else:
        ds_info = meta.get("dataset_info", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Строк (в сэмпле)", len(df))
        c2.metric("Колонок", df.shape[1])
        c3.metric("Пропусков (ячеек)", int(df.isna().sum().sum()))
        c4.metric("Удалено дубликатов", ds_info.get("n_duplicates_removed", 0))

        tab_data, tab_dict, tab_viz = st.tabs(["Таблица данных", "Описание полей", "Интерактивные графики"])

        with tab_data:
            st.dataframe(df.head(500), width="stretch")

        with tab_dict:
            fields_df = pd.DataFrame(
                {
                    "Поле": df.columns,
                    "Тип": df.dtypes.astype(str).values,
                    "Уникальных": [int(df[c].nunique(dropna=True)) for c in df.columns],
                    "Пропуски %": [round(float(df[c].isna().mean() * 100), 2) for c in df.columns],
                    "Пример": [str(df[c].dropna().iloc[0])[:40] if df[c].notna().any() else "—" for c in df.columns],
                    "Описание": ["Целевая переменная" if c == TARGET else "" for c in df.columns],
                }
            )
            st.data_editor(
                fields_df,
                hide_index=True,
                width="stretch",
                disabled=["Поле", "Тип", "Уникальных", "Пропуски %", "Пример"],
                key="fields_editor",
            )

        with tab_viz:
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            cat_cols = [c for c in df.columns if c not in num_cols]

            if TARGET in df.columns:
                st.subheader(f"Распределение целевой переменной (`{TARGET}`)")
                if TASK_TYPE == "classification" or df[TARGET].nunique(dropna=True) <= 20:
                    vc = df[TARGET].astype(str).value_counts().reset_index()
                    vc.columns = [TARGET, "count"]
                    fig_t = px.bar(vc, x=TARGET, y="count", text="count", color=TARGET, title="Частоты классов")
                    fig_t.update_traces(textposition="outside")
                    st.plotly_chart(fig_t, width="stretch")
                else:
                    fig_t = px.histogram(df, x=TARGET, nbins=35, marginal="box", title="Распределение таргета")
                    st.plotly_chart(fig_t, width="stretch")

            if num_cols:
                st.subheader("Распределение числового признака")
                sel_num = st.selectbox("Выберите числовой признак", num_cols, key="eda_num")
                fig_n = px.histogram(df, x=sel_num, nbins=35, marginal="box", title=f"{sel_num}: гистограмма и boxplot")
                st.plotly_chart(fig_n, width="stretch")

            if cat_cols:
                st.subheader("Распределение категориального признака")
                sel_cat = st.selectbox("Выберите категориальный признак", cat_cols, key="eda_cat")
                vc_c = df[sel_cat].astype(str).value_counts().head(20).reset_index()
                vc_c.columns = [sel_cat, "count"]
                fig_c = px.bar(vc_c, x=sel_cat, y="count", text="count", title=f"Топ значений: {sel_cat}")
                st.plotly_chart(fig_c, width="stretch")

            if len(num_cols) >= 2:
                st.subheader("Корреляция числовых признаков")
                corr = df[num_cols].corr(method="spearman")
                fig_h = px.imshow(
                    corr,
                    text_auto=".2f" if len(num_cols) <= 12 else False,
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Матрица корреляции Спирмена",
                )
                st.plotly_chart(fig_h, width="stretch")

                st.subheader("Диаграмма рассеяния (Scatter)")
                sc1, sc2, sc3 = st.columns(3)
                x_col = sc1.selectbox("Ось X", num_cols, index=0, key="sc_x")
                y_col = sc2.selectbox("Ось Y", num_cols, index=min(1, len(num_cols) - 1), key="sc_y")
                color_opts = ["—"] + [c for c in [TARGET] + cat_cols if c in df.columns]
                c_col = sc3.selectbox("Цвет", color_opts, index=1 if TARGET in df.columns else 0, key="sc_c")
                fig_s = px.scatter(
                    df.sample(min(1500, len(df)), random_state=42),
                    x=x_col,
                    y=y_col,
                    color=None if c_col == "—" else c_col,
                    opacity=0.7,
                    title=f"{x_col} vs {y_col}",
                )
                st.plotly_chart(fig_s, width="stretch")


# ============================================================
# СТРАНИЦА 3: МОДЕЛИ И МЕТРИКИ
# ============================================================
elif page == "Модели и метрики":
    st.header("Сравнение моделей и метрики качества")

    if not meta:
        st.info("Файл `streamlit_app/artifacts/metadata.json` не найден. Запустите ноутбук до Раздела 6.")
    else:
        st.subheader(f"🏆 Лучшая модель: {meta.get('best_model_name', '—')} ({meta.get('best_estimator_type', '')})")
        test_metrics = meta.get("test_metrics", {})
        if test_metrics:
            cols = st.columns(min(4, len(test_metrics)))
            for i, (k, v) in enumerate(test_metrics.items()):
                disp = f"{v:.4f}" if isinstance(v, (int, float)) else str(v)
                cols[i % len(cols)].metric(k, disp)

        if TASK_TYPE == "classification" and meta.get("best_threshold") is not None and meta.get("n_classes") == 2:
            st.caption(f"Рекомендованный оптимальный порог вероятности (по F1): **{meta['best_threshold']:.2f}**")
        if TASK_TYPE == "regression" and meta.get("log_target_used"):
            st.caption("Использовано логарифмирование целевой переменной (`log1p` / `expm1`).")

        cv_lb = meta.get("cv_leaderboard", [])
        if cv_lb:
            st.subheader("Лидерборд моделей (кросс-валидация)")
            lb_df = pd.DataFrame(cv_lb)
            st.dataframe(lb_df, width="stretch", hide_index=True)

            metric_col = next((c for c in lb_df.columns if c.startswith("CV_") and c != "CV_std" and c != "CV_RMSE_std"), None)
            if metric_col:
                fig_lb = px.bar(
                    lb_df.sort_values(metric_col, ascending=True),
                    x=metric_col,
                    y="model",
                    orientation="h",
                    text=metric_col,
                    title=f"Сравнение моделей на CV ({metric_col})",
                )
                fig_lb.update_traces(texttemplate="%{text:.4f}", textposition="outside")
                st.plotly_chart(fig_lb, width="stretch")

        test_cmp = meta.get("test_comparison", [])
        if test_cmp:
            st.subheader("Результаты лучших моделей на тестовой выборке")
            st.dataframe(pd.DataFrame(test_cmp), width="stretch", hide_index=True)

        # Отображение сохранённых графиков из ноутбука (строго под текущий тип задачи)
        if TASK_TYPE == "classification":
            plot_titles = {
                "confusion_matrix.png": "Матрица ошибок (Confusion Matrix)",
                "roc_pr_curves.png": "ROC и Precision-Recall кривые",
                "feature_importance.png": "Важность признаков",
                "shap_summary.png": "Интерпретация SHAP",
                "correlation_heatmap.png": "Тепловые карты корреляций",
            }
        elif TASK_TYPE == "regression":
            plot_titles = {
                "residuals.png": "Диагностика остатков (Факт vs Прогноз)",
                "feature_importance.png": "Важность признаков",
                "shap_summary.png": "Интерпретация SHAP",
                "correlation_heatmap.png": "Тепловые карты корреляций",
            }
        else:
            plot_titles = {
                "confusion_matrix.png": "Матрица ошибок (Confusion Matrix)",
                "roc_pr_curves.png": "ROC и Precision-Recall кривые",
                "residuals.png": "Диагностика остатков (Факт vs Прогноз)",
                "feature_importance.png": "Важность признаков",
                "shap_summary.png": "Интерпретация SHAP",
                "correlation_heatmap.png": "Тепловые карты корреляций",
            }
        existing_plots = [name for name in plot_titles if (PLOTS_DIR / name).exists()]
        if existing_plots:
            st.subheader("Графики анализа и интерпретации")
            for i in range(0, len(existing_plots), 2):
                p_cols = st.columns(2)
                for j, p_name in enumerate(existing_plots[i : i + 2]):
                    with p_cols[j]:
                        st.markdown(f"**{plot_titles[p_name]}**")
                        st.image(str(PLOTS_DIR / p_name), width="stretch")


# ============================================================
# СТРАНИЦА 4: ПРЕДСКАЗАНИЕ
# ============================================================
elif page == "Предсказание":
    st.header("Инференс модели")
    if model is None:
        st.info("Обученная модель не найдена. Запустите ноутбук до Раздела 6, чтобы создать `streamlit_app/artifacts/model.joblib`.")
    else:
        st.caption(f"Активная модель: **{meta.get('best_model_name', type(model).__name__)}** | Тип: `{meta.get('best_estimator_type', type(model).__name__)}`")
        tab_single, tab_batch = st.tabs(["Единичный прогноз (форма)", "Пакетный прогноз (CSV / Excel)"])

        # --- Вкладка 1: Форма для одного объекта ---
        with tab_single:
            profiles = meta.get("feature_profiles", {})
            raw_cols = meta.get("raw_input_cols", list(profiles.keys()))
            if not profiles or not raw_cols:
                st.info("Профили признаков отсутствуют (нет `metadata.json`). Используйте вкладку «Пакетный прогноз».")
            else:
                with st.form("single_predict_form"):
                    user_input: dict[str, Any] = {}
                    n_form_cols = 3 if len(raw_cols) >= 6 else 2
                    grid_cols = st.columns(n_form_cols)

                    for idx, col in enumerate(raw_cols):
                        prof = profiles[col]
                        kind = prof.get("kind", "categorical")
                        with grid_cols[idx % n_form_cols]:
                            if kind == "numeric":
                                med = float(prof.get("median", 0.0))
                                if prof.get("is_int", False):
                                    user_input[col] = st.number_input(
                                        col,
                                        value=int(round(med)),
                                        step=1,
                                    )
                                else:
                                    user_input[col] = st.number_input(
                                        col,
                                        value=round(med, 4),
                                        format="%.4f",
                                    )
                            elif kind == "date":
                                user_input[col] = st.text_input(
                                    f"{col} (дата)",
                                    value=str(prof.get("default", "2024-01-15")),
                                )
                            else:
                                opts = prof.get("options", [])
                                default_val = str(prof.get("default", opts[0] if opts else ""))
                                if opts:
                                    default_idx = opts.index(default_val) if default_val in opts else 0
                                    user_input[col] = st.selectbox(col, opts, index=default_idx)
                                else:
                                    user_input[col] = st.text_input(col, value=default_val)

                    submitted = st.form_submit_button("Предсказать", type="primary")

                if submitted:
                    try:
                        row_df = pd.DataFrame([user_input])
                        X_ready = prepare_inference_features(row_df, meta)
                        raw_pred = model.predict(X_ready)
                        pred_decoded = decode_predictions(raw_pred, label_encoder, meta)[0]

                        if isinstance(pred_decoded, (float, np.floating)):
                            disp_pred = f"{float(pred_decoded):,.4f}".replace(",", " ")
                        else:
                            disp_pred = str(pred_decoded)

                        st.markdown(
                            f"""
                            <div class="pred-card">
                                <div class="pred-label">Прогноз ({TARGET})</div>
                                <div class="pred-value">{disp_pred}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        if TASK_TYPE == "classification" and hasattr(model, "predict_proba"):
                            proba = np.asarray(model.predict_proba(X_ready))[0]
                            labels = get_class_labels(label_encoder, meta, len(proba))
                            prob_df = pd.DataFrame({"Класс": labels, "Вероятность": proba}).sort_values("Вероятность", ascending=False)
                            fig_p = px.bar(
                                prob_df,
                                x="Класс",
                                y="Вероятность",
                                text="Вероятность",
                                range_y=[0, 1],
                                title="Вероятности классов",
                            )
                            fig_p.update_traces(texttemplate="%{text:.2%}", textposition="outside")
                            st.plotly_chart(fig_p, width="stretch")
                    except Exception as err:
                        st.error(f"Ошибка при прогнозировании: {err}")

        # --- Вкладка 2: Пакетный прогноз ---
        with tab_batch:
            source = st.radio(
                "Источник данных",
                ["Загрузить файл (CSV / Excel)", "Текущий сэмпл датасета"],
                horizontal=True,
            )
            batch_df = None
            if source == "Загрузить файл (CSV / Excel)":
                uploaded = st.file_uploader("Файл с признаками", type=["csv", "xlsx", "xls", "parquet"])
                if uploaded is not None:
                    batch_df = load_dataset(uploaded, filename=uploaded.name)
            else:
                if df is None:
                    st.info("Сэмпл датасета не найден.")
                else:
                    batch_df = df.head(200).copy()

            if batch_df is not None:
                st.write(f"Загружено строк: **{len(batch_df)}**")
                st.dataframe(batch_df.head(20), width="stretch")

                if st.button("Сделать прогноз для таблицы", type="primary"):
                    try:
                        X_batch = prepare_inference_features(batch_df, meta)
                        raw_preds = model.predict(X_batch)
                        result_df = batch_df.copy()
                        result_df["prediction"] = decode_predictions(raw_preds, label_encoder, meta)

                        if TASK_TYPE == "classification" and hasattr(model, "predict_proba"):
                            probas = np.asarray(model.predict_proba(X_batch))
                            labels = get_class_labels(label_encoder, meta, probas.shape[1])
                            for i, lbl in enumerate(labels):
                                result_df[f"prob_{lbl}"] = np.round(probas[:, i], 4)

                        st.subheader("Результаты прогнозирования")
                        st.dataframe(result_df.head(100), width="stretch")
                        st.download_button(
                            "Скачать результаты (CSV)",
                            data=result_df.to_csv(index=False).encode("utf-8-sig"),
                            file_name="predictions.csv",
                            mime="text/csv",
                        )
                    except Exception as err:
                        st.error(f"Ошибка пакетного прогноза: {err}")
