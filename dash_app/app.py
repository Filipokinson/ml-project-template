"""Резервное веб-приложение на Dash (если комиссия попросит Dash вместо Streamlit).

Запуск:
    python dash_app/app.py
Откроется на http://127.0.0.1:8050

Читает те же артефакты из `streamlit_app/artifacts/`.
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, State, dash_table, dcc, html

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "streamlit_app" / "artifacts"
PREPROCESS_DIR = ROOT_DIR / "streamlit_app"

if str(PREPROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROCESS_DIR))

from preprocess import load_dataset, prepare_inference_features


def _load_artifacts():
    meta_path = ARTIFACTS_DIR / "metadata.json"
    model_path = ARTIFACTS_DIR / "model.joblib"
    le_path = ARTIFACTS_DIR / "label_encoder.joblib"
    data_path = ARTIFACTS_DIR / "data_sample.csv"

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    model = joblib.load(model_path) if model_path.exists() else None
    le = joblib.load(le_path) if le_path.exists() else None
    df = load_dataset(data_path) if data_path.exists() else None
    return meta, model, le, df


META, MODEL, LABEL_ENCODER, DF = _load_artifacts()
TITLE = META.get("title", "Демоэкзамен по ML (Dash)")
TARGET = META.get("target", "target")
TASK_TYPE = META.get("task_type", "unknown")


def _build_target_fig():
    if DF is None or TARGET not in DF.columns:
        return px.scatter(title="Нет данных (запустите ноутбук до Раздела 6)")
    if TASK_TYPE == "classification" or DF[TARGET].nunique(dropna=True) <= 20:
        vc = DF[TARGET].astype(str).value_counts().reset_index()
        vc.columns = [TARGET, "count"]
        return px.bar(vc, x=TARGET, y="count", text="count", color=TARGET, title=f"Распределение: {TARGET}")
    return px.histogram(DF, x=TARGET, nbins=30, marginal="box", title=f"Распределение: {TARGET}")


def _build_leaderboard_fig():
    lb = META.get("cv_leaderboard", [])
    if not lb:
        return px.scatter(title="Лидерборд моделей отсутствует")
    lb_df = pd.DataFrame(lb)
    metric_col = next((c for c in lb_df.columns if c.startswith("CV_") and "std" not in c), None)
    if not metric_col:
        return px.scatter(title="Метрика CV не найдена")
    return px.bar(
        lb_df.sort_values(metric_col, ascending=True),
        x=metric_col,
        y="model",
        orientation="h",
        title=f"Сравнение моделей ({metric_col})",
    )


def _predict_dataframe(input_df: pd.DataFrame) -> pd.DataFrame:
    if MODEL is None:
        raise RuntimeError("Модель не загружена (нет streamlit_app/artifacts/model.joblib).")
    X_ready = prepare_inference_features(input_df, META)
    preds = np.asarray(MODEL.predict(X_ready)).ravel()
    if TASK_TYPE == "classification" and LABEL_ENCODER is not None:
        preds = LABEL_ENCODER.inverse_transform(preds.astype(int))
    out = input_df.copy()
    out["prediction"] = preds
    return out


app = Dash(__name__)
app.title = TITLE

metrics_items = [
    html.Div(
        [
            html.Div(k, style={"fontSize": "12px", "color": "#5b6b82"}),
            html.Div(f"{v:.4f}" if isinstance(v, (int, float)) else str(v), style={"fontSize": "20px", "fontWeight": "bold"}),
        ],
        style={"padding": "10px 18px", "background": "#f2f5fa", "borderRadius": "8px", "border": "1px solid #d7e0ef"},
    )
    for k, v in META.get("test_metrics", {}).items()
]

app.layout = html.Div(
    [
        html.H1(TITLE, style={"marginBottom": "4px"}),
        html.P(
            f"Автор: {META.get('author', '—')} | Группа: {META.get('group', '—')} | "
            f"Модель: {META.get('best_model_name', '—')}",
            style={"color": "#465b7d", "marginTop": "0"},
        ),
        html.Div(metrics_items, style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "20px"}),
        html.Div(
            [
                html.Div(dcc.Graph(figure=_build_target_fig()), style={"flex": "1"}),
                html.Div(dcc.Graph(figure=_build_leaderboard_fig()), style={"flex": "1"}),
            ],
            style={"display": "flex", "gap": "16px", "flexWrap": "wrap"},
        ),
        html.H3("Пакетное предсказание (CSV)"),
        dcc.Upload(
            id="upload-csv",
            children=html.Div(["Перетащите CSV-файл сюда или ", html.A("выберите файл")]),
            style={
                "width": "100%",
                "height": "60px",
                "lineHeight": "60px",
                "borderWidth": "1px",
                "borderStyle": "dashed",
                "borderRadius": "8px",
                "textAlign": "center",
                "marginBottom": "12px",
            },
            multiple=False,
        ),
        html.Div(id="prediction-output"),
    ],
    style={"maxWidth": "1200px", "margin": "0 auto", "padding": "24px", "fontFamily": "sans-serif"},
)


@app.callback(
    Output("prediction-output", "children"),
    Input("upload-csv", "contents"),
    State("upload-csv", "filename"),
)
def handle_upload(contents, filename):
    if contents is None:
        return html.Div("Загрузите CSV для получения прогнозов.", style={"color": "#666"})
    try:
        _, content_string = contents.split(",", 1)
        decoded = base64.b64decode(content_string)
        raw_df = load_dataset(io.BytesIO(decoded), filename=filename)
        result_df = _predict_dataframe(raw_df).head(50)
        return html.Div(
            [
                html.P(f"Файл: {filename} — показано первых {len(result_df)} строк:"),
                dash_table.DataTable(
                    data=result_df.to_dict("records"),
                    columns=[{"name": c, "id": c} for c in result_df.columns],
                    page_size=10,
                    style_table={"overflowX": "auto"},
                ),
            ]
        )
    except Exception as err:
        return html.Div(f"Ошибка: {err}", style={"color": "crimson"})


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
