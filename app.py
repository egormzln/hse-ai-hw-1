from datetime import date
from html import escape
from io import BytesIO
import json
from pathlib import Path
import pickle

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from car_features import RAW_COLUMNS


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
INK = "#EDEDED"
MUTED = "#A1A1A1"
GRID = "#333333"

CHOICES = {
    "fuel": {"Diesel": "Дизель", "Petrol": "Бензин", "CNG": "Метан (CNG)", "LPG": "Пропан (LPG)"},
    "transmission": {"Manual": "Механическая", "Automatic": "Автоматическая"},
    "owner": {
        "First Owner": "Первый",
        "Second Owner": "Второй",
        "Third Owner": "Третий",
        "Fourth & Above Owner": "Четвёртый и далее",
        "Test Drive Car": "Тест-драйв",
    },
    "seller_type": {
        "Individual": "Частное лицо",
        "Dealer": "Дилер",
        "Trustmark Dealer": "Дилер Trustmark",
    },
}
LABELS = {
    "name": "Марка и модель",
    "year": "Год выпуска",
    "km_driven": "Пробег, км",
    "fuel": "Топливо",
    "transmission": "Коробка передач",
    "owner": "Владелец",
    "seller_type": "Продавец",
    "seats": "Места",
    "mileage_numeric": "Экономичность",
    "engine_numeric": "Объём двигателя",
    "max_power_numeric": "Максимальная мощность",
    "torque_nm": "Крутящий момент",
    "torque_rpm": "Обороты при максимальном моменте",
    "year_squared": "Квадрат года",
    "log_km_driven": "Логарифм пробега",
    "bhp_per_liter": "Мощность на литр",
    "brand": "Марка",
    "model_family": "Семейство модели",
}
EXAMPLE = {
    "name": "Maruti Swift VDI",
    "year": 2017,
    "km_driven": 62_000,
    "fuel": "Diesel",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner",
    "mileage": None,
    "engine": None,
    "max_power": None,
    "torque": None,
    "seats": 5,
}
REQUIRED_CSV_COLUMNS = [column for column in RAW_COLUMNS if EXAMPLE[column] is not None and column != "seats"]


@st.cache_resource
def load_model():
    with (ROOT / "car_price_model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda():
    return json.loads((ASSETS / "car_eda.json").read_text(encoding="utf-8"))


def number(value):
    return f"{value:,.0f}".replace(",", "\u202f")


def money(value):
    return f"₹\u202f{number(value)}"


def render_shell():
    st.html(
        """
        <style>
        [data-testid="stMainBlockContainer"] {
            max-width: 1160px; padding: 4.5rem clamp(1rem, 4vw, 3rem) 4rem;
        }
        [data-testid="stHeader"] { background: #000; }
        .app-title {
            margin: 0; padding: 0; color: #ededed; font-size: clamp(2.4rem, 5vw, 3.75rem);
            font-weight: 600; letter-spacing: -.06em; line-height: 1.08;
        }
        [data-testid="stTabs"] [role="tablist"] { gap: clamp(.8rem, 3vw, 2rem); }
        [data-testid="stTabs"] [role="tab"] { padding-inline: 0; color: #a1a1a1; }
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: #ededed; }
        [data-testid="stTabs"] [role="tabpanel"] { padding-top: 1.25rem; }
        [data-testid="stForm"] { padding: clamp(1rem, 2vw, 1.6rem); }
        [data-testid="stWidgetLabel"] p { font-size: .88rem; font-weight: 500; }
        [data-testid="stBaseButton-primaryFormSubmit"],
        [data-testid="stBaseButton-primary"] { background: #ededed; color: #0a0a0a; }
        [data-testid="stBaseButton-primaryFormSubmit"]:hover,
        [data-testid="stBaseButton-primary"]:hover { background: #ccc; color: #000; }
        [data-testid="stMetricValue"], .estimate { font-variant-numeric: tabular-nums; }
        .estimate {
            margin: 0; padding: clamp(1rem, 2vw, 1.6rem); background: #0a0a0a;
            border: 1px solid #333; border-radius: .375rem;
        }
        .estimate-label, .estimate dt { color: #a1a1a1; font-size: .9rem; }
        .estimate-price {
            margin: .4rem 0 1.6rem; color: #fafafa; font-weight: 550; line-height: 1.05;
            font-size: clamp(2.3rem, 4vw, 3.4rem); letter-spacing: -.055em; overflow-wrap: anywhere;
        }
        .estimate dl { margin: 0; }
        .estimate dl > div {
            display: flex; justify-content: space-between; align-items: baseline;
            gap: 1rem; border-top: 1px solid #292929; padding: .65rem 0;
        }
        .estimate dl > div:last-child { padding-bottom: 0; }
        .estimate dd { margin: 0; text-align: right; overflow-wrap: anywhere; font-size: .94rem; }
        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] { padding-top: 3.5rem; }
        }
        </style>
        <h1 class="app-title">Автооценка</h1>
        """
    )


def form_select(field, parent):
    options = CHOICES[field]
    return parent.selectbox(LABELS[field], list(options), format_func=options.__getitem__)


def estimate(model, rows):
    with np.errstate(over="ignore"):
        prices = model.predict(rows)
    if not np.all(np.isfinite(prices) & (prices > 0) & (prices < np.iinfo(np.int64).max)):
        raise ValueError("Для этих параметров модель вышла за диапазон цен. Проверьте данные автомобиля.")
    return prices


def render_estimate(car, price, is_example, summary):
    title = "Пример оценки" if is_example else "Расчётная цена"
    details = [
        ("Модель", car["name"]),
        ("Год выпуска", str(car["year"])),
        ("Пробег", f'{number(car["km_driven"])} км'),
        ("Топливо", CHOICES["fuel"][car["fuel"]]),
    ]
    rows = "".join(f"<div><dt>{label}</dt><dd>{escape(value)}</dd></div>" for label, value in details)
    st.html(
        f'<section class="estimate" aria-label="{title}" aria-live="polite">'
        f'<div class="estimate-label">{title}</div>'
        f'<div class="estimate-price">{money(price)}</div><dl>{rows}</dl></section>'
    )
    if not summary["min_year"] <= car["year"] <= summary["max_year"]:
        st.caption(f"Год вне обучающего диапазона {summary['min_year']}–{summary['max_year']}.")


def manual_estimate(model, summary):
    left, right = st.columns([1.7, 1], gap="medium")
    with left, st.form("car-form", border=True):
        name = st.text_input("Марка и модель", value=EXAMPLE["name"], max_chars=140)
        first = st.columns(3)
        year = first[0].number_input("Год выпуска", 1900, date.today().year, EXAMPLE["year"], step=1)
        km = first[1].number_input("Пробег, км", min_value=0, value=EXAMPLE["km_driven"], step=1000)
        fuel = form_select("fuel", first[2])
        second = st.columns(3)
        transmission = form_select("transmission", second[0])
        owner = form_select("owner", second[1])
        seller = form_select("seller_type", second[2])
        with st.expander("Дополнительные характеристики"):
            engine_col, power_col, seats_col = st.columns(3)
            engine = engine_col.number_input("Объём, см³", min_value=1, value=None, placeholder="1248")
            power = power_col.number_input("Мощность, bhp", min_value=1.0, value=None, placeholder="74")
            seats = seats_col.number_input("Число мест", min_value=1, max_value=20, value=EXAMPLE["seats"])
            mileage_col, torque_col, rpm_col = st.columns(3)
            mileage = mileage_col.number_input(
                "Экономичность", min_value=0.1, value=None, placeholder="22,5",
                help="Бензин и дизель — км/л. Газ — км/кг.",
            )
            torque = torque_col.number_input("Момент, Н·м", min_value=0.1, value=None, placeholder="190")
            rpm = rpm_col.number_input("Обороты, об/мин", min_value=1, value=None, placeholder="2000")
        submitted = st.form_submit_button("Рассчитать цену", type="primary", width="stretch")

    if submitted:
        if not name.strip():
            left.error("Введите марку и модель.")
        elif rpm is not None and torque is None:
            left.error("Введите крутящий момент для указанного значения оборотов.")
        else:
            mileage_unit = "km/kg" if fuel in {"CNG", "LPG"} else "kmpl"
            torque_value = f"{torque:g} Nm" if torque is not None else None
            if rpm is not None:
                torque_value = f"{torque_value} @ {rpm} rpm"
            car = {
                "name": name.strip(), "year": year, "km_driven": km,
                "fuel": fuel, "transmission": transmission, "owner": owner, "seller_type": seller,
                "seats": seats, "mileage": f"{mileage:g} {mileage_unit}" if mileage is not None else None,
                "engine": f"{engine} CC" if engine is not None else None,
                "max_power": f"{power:g} bhp" if power is not None else None, "torque": torque_value,
            }
            try:
                price = estimate(model, pd.DataFrame([car]))[0]
            except ValueError as error:
                left.error(str(error))
            else:
                st.session_state["car_estimate"] = (car, price)

    with right:
        if "car_estimate" in st.session_state:
            car, price = st.session_state["car_estimate"]
            render_estimate(car, price, False, summary)
        else:
            price = estimate(model, pd.DataFrame([EXAMPLE]))[0]
            render_estimate(EXAMPLE, price, True, summary)


def read_upload(content):
    records = pd.read_csv(BytesIO(content), sep=None, engine="python", encoding="utf-8-sig")
    records.columns = records.columns.str.strip().str.lower()
    if records.empty:
        raise ValueError("В файле нет ни одной строки с автомобилем.")
    if records.columns.has_duplicates:
        raise ValueError("Названия столбцов в CSV должны быть уникальными.")
    missing = [column for column in REQUIRED_CSV_COLUMNS if column not in records]
    if missing:
        raise ValueError(f"В CSV не хватает столбцов: {', '.join(missing)}.")

    inputs = records.reindex(columns=RAW_COLUMNS).copy()
    for column in ("name", *CHOICES):
        values = inputs[column].astype("string").str.strip()
        if (values.isna() | values.eq("")).any():
            raise ValueError(f"Заполните все значения в столбце {column}.")
        inputs[column] = values
    for column, min_value, max_value in [
        ("year", 1900, date.today().year), ("km_driven", 0, np.inf), ("seats", 1, 20),
    ]:
        values = pd.to_numeric(inputs[column], errors="coerce")
        valid = np.isfinite(values) & values.between(min_value, max_value) & (values % 1 == 0)
        if column == "seats":
            valid |= inputs[column].isna()
        if not valid.all():
            raise ValueError(f"Проверьте числовые значения в столбце {column}.")
        inputs[column] = values
    return records, inputs


def csv_estimate(model):
    template = pd.DataFrame([EXAMPLE], columns=RAW_COLUMNS).to_csv(index=False).encode("utf-8-sig")
    with st.container(border=True):
        upload = st.file_uploader("Загрузите CSV с характеристиками автомобилей", type="csv", max_upload_size=10)
        st.caption("Обязательные столбцы: " + ", ".join(REQUIRED_CSV_COLUMNS))
        st.download_button("Шаблон CSV", template, "cars_example.csv", mime="text/csv")
    if upload is None:
        return
    try:
        records, inputs = read_upload(upload.getvalue())
        prices = estimate(model, inputs)
    except UnicodeDecodeError:
        st.error("Сохраните CSV в кодировке UTF‑8 и загрузите его снова.")
        return
    except (ValueError, pd.errors.ParserError) as error:
        st.error(str(error))
        return

    records["estimated_price_inr"] = np.rint(prices).astype("int64")
    count, median = st.columns(2)
    count.metric("Автомобили", number(len(records)), border=True)
    median.metric("Медианная оценка", money(np.median(prices)), border=True)
    show_columns = {
        column: LABELS[column]
        for column in ("name", "year", "km_driven", "fuel")
    }
    preview = records.loc[:, list(show_columns)].rename(columns=show_columns)
    preview["Оценка, ₹"] = [money(price) for price in prices]
    st.dataframe(preview, hide_index=True, width="stretch")
    result = records.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Скачать результат", result, "car_estimates.csv", mime="text/csv", type="primary")


def styled_chart(chart, height=235):
    chart = chart.properties(height=height)
    chart = chart.configure(font="Geist", background="transparent").configure_view(stroke=None).configure_axis(
        domain=False, gridColor=GRID, labelColor=MUTED, labelFontSize=11,
        titleColor=INK, titleFontSize=11, titleFontWeight=500, titlePadding=10, tickColor=GRID,
    )
    st.altair_chart(chart, theme=None, width="stretch")


def render_eda(summary):
    count, median, years = st.columns(3)
    count.metric("Объявления", number(summary["count"]), border=True)
    median.metric("Медианная цена", money(summary["median_price"]), border=True)
    years.metric("Годы выпуска", f"{summary['min_year']}–{summary['max_year']}", border=True)

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.markdown("#### Распределение цен")
        view = st.segmented_control("Диапазон цен", ["До ₹ 2 млн", "Все цены"],
                                    default="До ₹ 2 млн", label_visibility="collapsed")
        bins = pd.DataFrame(summary["histograms"]["full" if view == "Все цены" else "under_2m"])
        bins["from_mn"] = bins["lower"] / 1e6
        bins["to_mn"] = bins["upper"] / 1e6
        chart = alt.Chart(bins).mark_bar(color=INK, binSpacing=3, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        styled_chart(chart.encode(
            x=alt.X("from_mn:Q", bin="binned", title="Цена, млн ₹"),
            x2="to_mn:Q",
            y=alt.Y("count:Q", title="Объявления"),
            tooltip=[
                alt.Tooltip("lower:Q", title="От, ₹", format=",.0f"),
                alt.Tooltip("upper:Q", title="До, ₹", format=",.0f"),
                alt.Tooltip("count:Q", title="Объявлений", format=","),
            ],
        ))
    with right, st.container(border=True):
        st.markdown("#### Медиана по году")
        st.caption("От 10 объявлений в год")
        years_data = pd.DataFrame(summary["year"]).query("count >= 10").copy()
        years_data["price_mn"] = years_data["median_price"] / 1e6
        chart = alt.Chart(years_data).mark_line(color=INK, strokeWidth=2, point=True)
        styled_chart(chart.encode(
            x=alt.X("year:Q", title="Год выпуска", scale=alt.Scale(zero=False), axis=alt.Axis(format="d")),
            y=alt.Y("price_mn:Q", title="Медиана, млн ₹"),
            tooltip=[
                alt.Tooltip("year:Q", title="Год", format="d"),
                alt.Tooltip("median_price:Q", title="Медиана, ₹", format=",.0f"),
                alt.Tooltip("count:Q", title="Объявлений", format=","),
            ],
        ))

    with st.container(border=True):
        st.markdown("#### Медиана по топливу")
        fuel_data = pd.DataFrame(summary["fuel"])
        fuel_data["type"] = fuel_data["fuel"].map(CHOICES["fuel"])
        fuel_data["price_mn"] = fuel_data["median_price"] / 1e6
        chart = alt.Chart(fuel_data).mark_bar(color=INK, height=22, cornerRadiusEnd=3)
        styled_chart(chart.encode(
            x=alt.X("price_mn:Q", title="Медиана, млн ₹"),
            y=alt.Y("type:N", title=None, sort="-x"),
            tooltip=[
                alt.Tooltip("type:N", title="Топливо"),
                alt.Tooltip("median_price:Q", title="Медиана, ₹", format=",.0f"),
                alt.Tooltip("count:Q", title="Объявлений", format=","),
            ],
        ), height=148)
    st.caption(f"[Датасет]({summary['source']})")


def coefficient_label(column):
    group, feature = column.split("__", maxsplit=1)
    if group == "numeric":
        return LABELS.get(feature, feature)
    for key in ("model_family", "brand", "seller_type", "transmission", "owner", "fuel", "seats"):
        prefix = f"{key}_"
        if feature.startswith(prefix):
            value = feature.removeprefix(prefix)
            value = CHOICES.get(key, {}).get(value, value)
            if value == "infrequent_sklearn":
                value = "редкие значения"
            return f"{LABELS[key]} · {value}"
    return feature


def render_coefficients(model):
    predictor = model.steps[-1][1]
    preprocessor = predictor.named_steps["columntransformer"]
    regressor = predictor.named_steps["transformedtargetregressor"].regressor_
    encoded = preprocessor.get_feature_names_out()
    weights = pd.DataFrame({
        "feature": [coefficient_label(column) for column in encoded],
        "coefficient": regressor.coef_,
        "group": ["Числовые" if column.startswith("numeric__") else "Категории" for column in encoded],
    })
    weights["magnitude"] = weights["coefficient"].abs()
    group = st.segmented_control("Группа признаков", ["Все", "Числовые", "Категории"],
                                 default="Все", label_visibility="collapsed")
    selected = weights[weights["group"].eq(group)] if group in {"Числовые", "Категории"} else weights
    strongest = selected.nlargest(12, "magnitude").reset_index(drop=True)
    with st.container(border=True):
        st.markdown(f"#### Ridge · топ-{len(strongest)} по модулю")
        chart = alt.Chart(strongest).mark_bar(cornerRadiusEnd=3, height=16).encode(
            x=alt.X("coefficient:Q", title="Вес в log(1 + цена)"),
            y=alt.Y("feature:N", sort=strongest["feature"].tolist(), title=None,
                    axis=alt.Axis(labelLimit=235)),
            color=alt.condition(alt.datum.coefficient >= 0, alt.value(INK), alt.value("#888888")),
            tooltip=[
                alt.Tooltip("feature:N", title="Признак"),
                alt.Tooltip("coefficient:Q", title="Коэффициент", format="+.4f"),
            ],
        )
        zero = alt.Chart(pd.DataFrame({"value": [0]})).mark_rule(color=INK, opacity=.45).encode(x="value:Q")
        styled_chart(chart + zero, height=300)

    with st.expander("Таблица коэффициентов"):
        rows = selected.sort_values("magnitude", ascending=False)[["feature", "coefficient", "group"]]
        st.dataframe(rows.rename(columns={"feature": "Признак", "coefficient": "Вес", "group": "Группа"}),
                     hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Автооценка", layout="wide", initial_sidebar_state="collapsed")
    render_shell()
    try:
        model = load_model()
        summary = load_eda()
    except (OSError, ImportError, pickle.UnpicklingError, EOFError):
        st.error("Не удалось загрузить модель или данные приложения. Проверьте файлы проекта.")
        st.stop()

    calculate, data, coefficients = st.tabs(["Оценка", "Анализ данных", "Коэффициенты"])
    with calculate:
        mode = st.segmented_control("Способ оценки", ["Автомобиль", "CSV"],
                                    default="Автомобиль", label_visibility="collapsed")
        if mode == "CSV":
            csv_estimate(model)
        else:
            manual_estimate(model, summary)
    with data:
        render_eda(summary)
    with coefficients:
        render_coefficients(model)


if __name__ == "__main__":
    main()
