import streamlit as st
import pandas as pd
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


MODEL_PATH = Path(__file__).parent / 'model.pickle'
DATA_PATH = Path(__file__).parent / 'HW_1.csv'


@st.cache_resource
def load_model():
    with open(MODEL_PATH, 'rb') as file:
        return pickle.load(file)


model_data = load_model()

model = model_data['model']
encoder = model_data['encoder']
medians = model_data['medians']
columns = model_data['columns']


st.title('Предсказание стоимости автомобилей')
st.write('Введите характеристики автомобиля, чтобы узнать его стоимость.')
st.header('Характеристики автомобиля')

cat_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']

categories = dict(zip(cat_cols, encoder.categories_))

with st.form('car'):
    left, right = st.columns(2)

    with left:
        year = st.number_input('Год выпуска', min_value=1900, value=2015)
        km_driven = st.number_input('Пробег, км', min_value=0, value=70000)
        mileage = st.number_input('Топливная экономичность', min_value=0.0, value=20.0)
        engine = st.number_input('Объём двигателя, см³', min_value=1, value=1500)
        max_power = st.number_input('Мощность двигателя, л.с.', min_value=0.0, value=90.0)

    with right:
        fuel = st.selectbox('Тип топлива', categories['fuel'])
        seller_type = st.selectbox('Тип продавца', categories['seller_type'])
        transmission = st.selectbox('Коробка передач', categories['transmission'])
        owner = st.selectbox('Тип владельца', categories['owner'])
        seats = st.selectbox('Количество мест', categories['seats'])

    submitted = st.form_submit_button('Предсказать стоимость')

if submitted:
    car = pd.DataFrame([{
        'year': year,
        'km_driven': km_driven,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats
    }])

    encoded = encoder.transform(car[cat_cols])

    encoded = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(),
        index=car.index
    )

    car = pd.concat(
        [car.drop(columns=cat_cols), encoded],
        axis=1
    )

    car = car[columns]
    prediction = model.predict(car)[0]
    st.metric('Предсказанная стоимость автомобиля', f'{prediction:,.2f}')

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


df = load_data()

st.header('Разведочный анализ данных')

st.dataframe(df.head())

st.subheader('Распределение стоимости автомобилей')
fig, ax = plt.subplots()
sns.histplot(df['selling_price'], bins=50, ax=ax)
ax.set_xlabel('Стоимость автомобиля')
ax.set_ylabel('Количество автомобилей')
st.pyplot(fig)
plt.close(fig)

st.subheader('Зависимость стоимости от мощности двигателя')
fig, ax = plt.subplots()
sns.scatterplot(
    data=df,
    x='max_power',
    y='selling_price',
    alpha=0.5,
    ax=ax
)
ax.set_xlabel('Мощность двигателя, л.с.')
ax.set_ylabel('Стоимость автомобиля')
st.pyplot(fig)
plt.close(fig)

st.subheader('Корреляционная матрица')
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    df.select_dtypes(include='number').corr(),
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    ax=ax
)

st.pyplot(fig)
plt.close(fig)

st.header('Коэффициенты обученной модели')

coefficients = pd.Series(
    model.coef_,
    index=columns
).sort_values()

fig, ax = plt.subplots(figsize=(10, 8))

coefficients.plot(kind='barh', ax=ax)

ax.set_xlabel('Значение коэффициента')
ax.set_ylabel('Признак')
ax.axvline(0, color='black')

st.pyplot(fig)
plt.close(fig)

st.caption('Положительные коэффициенты увеличивают предсказанную стоимость, отрицательные уменьшают при прочих равных условиях')