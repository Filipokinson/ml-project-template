# Шаблон проекта машинного обучения (копипаст-блоки)

Простой, прозрачный набор готовых блоков в **4 ноутбуках** (без «чёрных ящиков» и скрытой автоматизации): открываете нужный этап, копируете подходящую ячейку в свой рабочий ноутбук и меняете 1–2 названия (`DATA_PATH`, `TARGET`, имя колонки).

Покрывает все **3 этапа ML-пайплайна** (предобработка, моделирование, деплой), структуру отчёта из разделов 1–6 и основные библиотеки анализа данных и ML.

---

## Состав репозитория

| Файл | Когда открывать |
|---|---|
| **`01_stage1_preprocessing_blocks.ipynb`** | **🟢 ЭТАП 1** — шапка отчёта (оглавление, таблица данных), загрузка CSV/Excel/Parquet, чистка, EDA, `missingno`, `scipy`, разделение `train/test`, `SimpleImputer`, кодирование категорий, выбросы (`IQR` + `PyOD`), даты, корреляции, `VIF`, `ColumnTransformer` |
| **`02_stage2_classification_blocks.ipynb`** | **🟡 ЭТАП 2 (Классификация)** — готовые описания моделей и LaTeX-формулы метрик, цикл сравнения моделей, `StratifiedKFold`, `SMOTE`, `XGBoost`/`LightGBM`/`CatBoost`, `GridSearchCV`/`RandomizedSearchCV`/`Optuna`, опц. `interpret`/`tensorflow`/`torch`, матрица ошибок, ROC/PR и `SHAP` |
| **`03_stage2_regression_blocks.ipynb`** | **🟡 ЭТАП 2 (Регрессия)** — готовые описания моделей и LaTeX-формулы метрик, цикл сравнения, `KFold`/`TimeSeriesSplit`, `log1p`-таргет, бустинги, `GridSearchCV`/`RandomizedSearchCV`/`Optuna`, опц. `OLS`/`interpret`/`tensorflow`/`torch`, остатки и `SHAP` |
| **`04_stage3_final_and_deploy_blocks.ipynb`** | **🔵 ЭТАП 3** — дообучение, сохранение `model.joblib` + `label_encoder.joblib` + `data.csv`, готовый шаблон итогового вывода, команды запуска Streamlit/Dash + бонус кластеризация (`KMeans`) |
| **`streamlit_app/app.py`** | Простой самодостаточный дашборд Streamlit (Титульник, Датасет и EDA, Предсказание по форме и по CSV/Excel) |
| **`dash_app/app.py`** | Простой запасной дашборд на Dash + Plotly |
| **`DECISION_GUIDE.md`** | Шпаргалка «ЕСЛИ видишь X → копируй блок Y» + чек-лист пояснений в отчёте |
| **`requirements.txt`** | Список используемых библиотек |

---

## Как пользоваться

1. Создайте свой рабочий ноутбук (или откройте базовую заготовку).
2. Открывайте ноутбуки `01_...`, `02_...` (или `03_...`), `04_...` и копируйте нужные ячейки:
   - **✅ БАЗОВЫЙ БЛОК** — берите почти всегда.
   - **🔀 ЕСЛИ ...** — берите только если такая ситуация попалась в данных (Excel, русский CSV, пропуски, выбросы, дисбаланс, даты, скошенный таргет и т.д.).
   - **📝 Пояснение для отчёта** — готовая Markdown-ячейка прямо под кодом: копируете в свой ноутбук, подставляете числа `[N]`, `[X%]` и убираете лишний вариант в скобках.
3. Все блоки используют **единые имена переменных** — ячейки стыкуются без переименований:
   `DATA_PATH`, `TARGET`, `RANDOM_STATE`, `df`, `X`, `y`, `X_train`, `X_test`, `y_train`, `y_test`, `num_cols`, `cat_cols`, `preprocessor`, `cv`, `best_model`, `y_pred`, `le`.
4. На **Этапе 3** запустите блок **6.2** (он положит `model.joblib`, `label_encoder.joblib` и `data.csv` в папку `streamlit_app/`), поменяйте шапку `TITLE / AUTHOR / GROUP / TARGET_COLUMN / TASK_TYPE` в `streamlit_app/app.py` и выполните:
   ```bash
   streamlit run streamlit_app/app.py
   ```
   *(Резервный вариант: `python dash_app/app.py`)*

---

## Проверка на своём ПК (необязательно)

```bash
pip install -r requirements.txt
jupyter notebook
```
