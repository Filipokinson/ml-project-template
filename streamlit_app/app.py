"""Простой самодостаточный дашборд Streamlit для демонстрации результатов демоэкзамена.

Запуск:
    streamlit run streamlit_app/app.py

Положите в папку `streamlit_app/`:
    - model.joblib          (обязательно; или несколько *.joblib в streamlit_app/models/)
    - data.csv              (желательно — для страницы «Датасет и EDA» и формы ввода; можно .xlsx)
    - label_encoder.joblib  (если в классификации кодировали строковые классы через LabelEncoder)
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from streamlit_option_menu import option_menu

    HAS_OPTION_MENU = True
except Exception:
    HAS_OPTION_MENU = False

# ============================================================
# ⚙️ ПОМЕНЯЙТЕ ТОЛЬКО ЭТОТ БЛОК ПОД СВОЮ РАБОТУ
# ============================================================
TITLE = "Название работы"
SUBTITLE = "Демоэкзамен по машинному обучению"
AUTHOR = "Фамилия Имя Отчество"
GROUP = "Группа"
TEACHER = "Преподаватель"
DATE = "2026"
DESCRIPTION = "Краткое описание задачи, датасета и лучшей модели."

TARGET_COLUMN = "target"          # Имя целевой колонки в data.csv
TASK_TYPE = "classification"      # "classification" или "regression"
# ============================================================

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"

st.set_page_config(page_title=TITLE, page_icon="📊", layout="wide")
st.markdown("<style>[data-testid='stMetricValue']{font-size:1.35rem !important; white-space:normal !important;}</style>", unsafe_allow_html=True)


@st.cache_data
def load_table(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, sep=";", encoding="cp1251")


@st.cache_resource
def load_joblib(path_str: str):
    return joblib.load(path_str)


def find_data_path():
    for candidate in [APP_DIR / "data.csv", APP_DIR / "data.xlsx"]:
        if candidate.exists():
            return candidate
    files = sorted(APP_DIR.glob("*.csv")) + sorted(APP_DIR.glob("*.xlsx"))
    return files[0] if files else None


def find_model_paths():
    paths = []
    if MODELS_DIR.exists():
        paths.extend(sorted(MODELS_DIR.glob("*.joblib")))
    for p in sorted(APP_DIR.glob("*.joblib")):
        if p.name != "label_encoder.joblib":
            paths.append(p)
    return paths


def decode_preds(preds, label_encoder):
    arr = np.asarray(preds).ravel()
    if TASK_TYPE == "classification" and label_encoder is not None:
        try:
            return label_encoder.inverse_transform(arr.astype(int))
        except Exception:
            return arr
    return arr


data_path = find_data_path()
df = load_table(str(data_path)) if data_path else None
le_path = APP_DIR / "label_encoder.joblib"
label_encoder = load_joblib(str(le_path)) if le_path.exists() else None
model_paths = find_model_paths()

PAGES = ["Титульник", "Датасет и EDA", "Предсказание"]

with st.sidebar:
    st.markdown("### 📊 ML-Дашборд")
    if HAS_OPTION_MENU:
        page = option_menu("Навигация", PAGES, icons=["house", "bar-chart", "magic"], default_index=0)
    else:
        page = st.radio("Навигация", PAGES)

# ------------------------------------------------------------
# СТРАНИЦА 1: ТИТУЛЬНИК
# ------------------------------------------------------------
if page == "Титульник":
    st.markdown(f"<h1 style='text-align: center;'>{TITLE}</h1>", unsafe_allow_html=True)
    st.markdown(f"<h3 style='text-align: center; color: #556;'>{SUBTITLE}</h3>", unsafe_allow_html=True)
    st.divider()
    st.markdown(
        f"<div style='text-align: center; font-size: 19px; line-height: 2;'>"
        f"<b>Автор:</b> {AUTHOR}<br>"
        f"<b>Группа:</b> {GROUP}<br>"
        f"<b>Преподаватель:</b> {TEACHER}<br>"
        f"<b>Дата:</b> {DATE}"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    st.subheader("Описание проекта")
    st.write(DESCRIPTION)

    c1, c2, c3 = st.columns(3)
    c1.metric("Тип задачи", "Классификация" if TASK_TYPE == "classification" else "Регрессия")
    c2.metric("Строк в датасете", len(df) if df is not None else "—")
    c3.metric("Моделей готово", len(model_paths))

# ------------------------------------------------------------
# СТРАНИЦА 2: ДАТАСЕТ И EDA
# ------------------------------------------------------------
elif page == "Датасет и EDA":
    st.header("Датасет и разведочный анализ")
    if df is None:
        st.info("Положите `data.csv` (или `.xlsx`) в папку `streamlit_app/`.")
    else:
        st.caption(f"Файл: {data_path.name} | Строк: {len(df)} | Колонок: {df.shape[1]} | Пропусков: {int(df.isna().sum().sum())}")
        st.dataframe(df.head(500), use_container_width=True)

        st.subheader("Описание полей")
        fields = pd.DataFrame({
            "Поле": df.columns,
            "Тип": df.dtypes.astype(str).values,
            "Уникальных": [int(df[c].nunique(dropna=True)) for c in df.columns],
            "Пропуски %": [round(float(df[c].isna().mean() * 100), 1) for c in df.columns],
            "Пример": [str(df[c].dropna().iloc[0]) if df[c].notna().any() else "" for c in df.columns],
            "Описание": ["Таргет" if c == TARGET_COLUMN else "" for c in df.columns],
        })
        st.data_editor(fields, hide_index=True, use_container_width=True, disabled=["Поле", "Тип", "Уникальных", "Пропуски %", "Пример"])

        st.subheader("Графики")
        num_cols = df.select_dtypes(include=np.number).columns.tolist()

        if TARGET_COLUMN in df.columns:
            if TASK_TYPE == "classification" or df[TARGET_COLUMN].nunique() <= 20:
                vc = df[TARGET_COLUMN].astype(str).value_counts().reset_index()
                vc.columns = [TARGET_COLUMN, "count"]
                st.plotly_chart(px.bar(vc, x=TARGET_COLUMN, y="count", text="count", title=f"Таргет: {TARGET_COLUMN}"), use_container_width=True)
            else:
                st.plotly_chart(px.histogram(df, x=TARGET_COLUMN, marginal="box", title=f"Таргет: {TARGET_COLUMN}"), use_container_width=True)

        if num_cols:
            col_pick = st.selectbox("Распределение числового признака", num_cols)
            st.plotly_chart(px.histogram(df, x=col_pick, marginal="box", title=f"{col_pick}"), use_container_width=True)

        if len(num_cols) >= 2:
            corr = df[num_cols].corr(method="spearman")
            st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Корреляция Спирмена"), use_container_width=True)

# ------------------------------------------------------------
# СТРАНИЦА 3: ПРЕДСКАЗАНИЕ
# ------------------------------------------------------------
elif page == "Предсказание":
    st.header("Предсказание")
    if not model_paths:
        st.info("Положите обученную модель `model.joblib` в папку `streamlit_app/` (или `streamlit_app/models/`).")
    else:
        names = [p.stem for p in model_paths]
        chosen = st.selectbox("Модель", names)
        model = load_joblib(str(model_paths[names.index(chosen)]))
        st.caption(f"Тип объекта: `{type(model).__name__}`")

        tab_one, tab_batch = st.tabs(["Один объект (форма)", "Таблица (CSV / Excel)"])

        with tab_one:
            if df is None:
                st.info("Положите `data.csv` в `streamlit_app/`, чтобы форма ввода построилась автоматически.")
            else:
                feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
                with st.form("single_form"):
                    row = {}
                    cols = st.columns(3 if len(feature_cols) >= 6 else 2)
                    for i, col in enumerate(feature_cols):
                        s = df[col]
                        with cols[i % len(cols)]:
                            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                                med = float(s.dropna().median()) if s.notna().any() else 0.0
                                row[col] = st.number_input(col, value=med)
                            else:
                                opts = sorted(s.dropna().astype(str).unique().tolist())[:100]
                                row[col] = st.selectbox(col, opts) if opts else st.text_input(col, "")
                    submitted = st.form_submit_button("Предсказать", type="primary")

                if submitted:
                    try:
                        X_one = pd.DataFrame([row])
                        pred = decode_preds(model.predict(X_one), label_encoder)[0]
                        st.success(f"Прогноз ({TARGET_COLUMN}): **{pred}**")

                        if TASK_TYPE == "classification" and hasattr(model, "predict_proba"):
                            probs = np.asarray(model.predict_proba(X_one))[0]
                            labels = [str(c) for c in label_encoder.classes_] if label_encoder is not None else [f"Класс {i}" for i in range(len(probs))]
                            prob_df = pd.DataFrame({"Класс": labels, "Вероятность": probs})
                            st.plotly_chart(px.bar(prob_df, x="Класс", y="Вероятность", range_y=[0, 1], title="Вероятности классов"), use_container_width=True)
                    except Exception as e:
                        st.error(f"Ошибка прогноза: {e}")

        with tab_batch:
            src = st.radio("Источник данных", ["Загрузить CSV / Excel", "Датасет из папки"], horizontal=True)
            features = None
            if src == "Загрузить CSV / Excel":
                up = st.file_uploader("Файл с признаками", type=["csv", "xlsx", "xls"])
                if up is not None:
                    features = pd.read_excel(up) if up.name.lower().endswith((".xlsx", ".xls")) else pd.read_csv(up)
            elif df is not None:
                features = df.drop(columns=[TARGET_COLUMN], errors="ignore").head(200).copy()

            if features is not None:
                st.dataframe(features.head(20), use_container_width=True)
                if st.button("Сделать прогноз для таблицы", type="primary"):
                    try:
                        X_in = features.drop(columns=[TARGET_COLUMN], errors="ignore")
                        out = features.copy()
                        out["prediction"] = decode_preds(model.predict(X_in), label_encoder)
                        st.dataframe(out, use_container_width=True)
                        st.download_button(
                            "Скачать predictions.csv",
                            out.to_csv(index=False).encode("utf-8-sig"),
                            "predictions.csv",
                            "text/csv",
                        )
                    except Exception as e:
                        st.error(f"Ошибка прогноза: {e}")
