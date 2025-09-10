# ==============================
# 0. Importación de librerías
# ==============================
import pandas as pd
import numpy as np
import os
from datetime import datetime

from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# Gráficas con Matplotlib y Plotly
import matplotlib.pyplot as plt
import plotly.graph_objs as go
from plotly.subplots import make_subplots

# TensorFlow: herramientas para modelar series temporales con LSTM
from tensorflow.keras.preprocessing import timeseries_dataset_from_array
from tensorflow.keras.layers import Input, LSTM, Dense
from tensorflow.keras.models import Model

# Métricas de evaluación del modelo
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ==============================
# 1. Lectura de archivos CSV
# ==============================

directorio_csv = '/content/'  # Carpeta donde están almacenados los datos
lista_dfs = []  # Aquí guardaremos todos los DataFrames leídos

# Recorremos los archivos del directorio
for archivo in os.listdir(directorio_csv):
    ruta_completa_archivo = os.path.join(directorio_csv, archivo)

    # Solo procesamos archivos CSV
    if os.path.isfile(ruta_completa_archivo) and archivo.lower().endswith('.csv'):
        try:
            # Lectura del archivo (separador ';' y tratamiento de valores NaN)
            df_individual = pd.read_csv(ruta_completa_archivo, sep=';', na_values=['', 'NaN'])
            lista_dfs.append(df_individual)
        except Exception as e:
            print(f"Error al leer el archivo {archivo}: {e}")  # Manejo básico de errores

# Concatenamos todos los CSV en un único DataFrame
if lista_dfs:
    df = pd.concat(lista_dfs, ignore_index=True)
    print(f"Se han combinado {len(lista_dfs)} archivos CSV en un DataFrame con {len(df)} filas.")

encoder = LabelEncoder()
# En este caso, se normaliza la columna 'SI' dividiendo sus valores por 100
df['SI'] = df['SI'] / 100
df.head()

# Definimos la variable objetivo
target = 'SI'


# ==============================
# 2. División de datos en sets
# ==============================

# 60% entrenamiento, 10% validación, 30% test
train_size = int(len(df) * 0.6)
val_size = int(len(df) * 0.1)
test_size = int(len(df) * 0.3)

# Eliminamos la columna Timestamp si existe
df.drop(columns=['Timestamp'])

# Partición del DataFrame
train = df.iloc[:train_size, :]
val = df.iloc[train_size:(train_size + val_size), :]
test = df.iloc[-test_size:, :]


# ==============================
# 3. Visualización de las particiones
# ==============================

plt.figure(figsize=(15, 7))
plt.plot(train[target], label='Entrenamiento')
plt.plot(val[target], label='Validación')
plt.plot(test[target], label='Test')
plt.legend()
plt.show()


# ==============================
# 4. Preparación de ventanas temporales
# ==============================

# Queremos predecir 16 pasos hacia adelante (equivalentes a 2 segundos de datos)
steps = 16
window = steps * 1

# Creamos los pares input-output desplazando la serie
train_input = train[target].to_numpy()[:-steps]
train_output = train[target].to_numpy()[steps:]

val_input = val[target].to_numpy()[:-steps]
val_output = val[target].to_numpy()[steps:]

test_input = test[target].to_numpy()[:-steps]
test_output = test[target].to_numpy()[steps:]

# Conversión a float32 porque TensorFlow lo requiere
train_input = train_input.astype(np.float32)
train_output = train_output.astype(np.float32)


# ==============================
# 5. Creación de datasets con ventana deslizante
# ==============================

# TensorFlow permite generar datasets de secuencias automáticamente
rolling_window = timeseries_dataset_from_array(
    train_input, train_output,
    sampling_rate=1,
    batch_size=256,
    shuffle=False,
    sequence_stride=1,
    sequence_length=window,
)

val_window = timeseries_dataset_from_array(
    val_input, val_output,
    sampling_rate=1,
    batch_size=256,
    shuffle=False,
    sequence_stride=1,
    sequence_length=window,
)

test_window = timeseries_dataset_from_array(
    test_input, test_output,
    sampling_rate=1,
    batch_size=256,
    shuffle=False,
    sequence_stride=1,
    sequence_length=window,
)


# ==============================
# 6. Definición del modelo LSTM
# ==============================

# Capa de entrada: secuencias de longitud variable (None) con 1 característica
input_layer = Input(shape=(None, 1))
x = LSTM(40)(input_layer)  # Capa LSTM con 40 unidades
x = Dense(40, activation='relu')(x)  # Capa densa intermedia
output_layer = Dense(1, activation='sigmoid')(x)  # Capa de salida (predicción final)

# Modelo final
model = Model(inputs=input_layer, outputs=output_layer)
model.summary()


# ==============================
# 7. Entrenamiento del modelo
# ==============================

model.compile(loss='mae', optimizer='adam')

history = model.fit(
    rolling_window,
    epochs=10,  # Número de épocas fijado en 10 para pruebas
    validation_data=val_window,
    verbose=1,
    shuffle=False
)

# Gráfica de la función de pérdida (loss)
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.legend()
plt.show()


# ==============================
# 8. Evaluación del modelo
# ==============================

prediction = model.predict(test_window)

# Cálculo de métricas
mse = mean_squared_error(prediction, test_output[-len(prediction):])
mae = mean_absolute_error(prediction, test_output[-len(prediction):])

print(f'MSE: {mse}')
print(f'MAE: {mae}')

# Mensaje de advertencia si hay valores predichos por debajo de 0.5
if (prediction < 0.5).any():  # Umbral general
    if (prediction >= 0.3).any():
        print("Alarma amarilla")
    else:
        print("Alarma roja")
   


# ==============================
# 9. Visualización de resultados finales
# ==============================

fig = make_subplots(rows=1, cols=1)

# Series originales
fig.add_trace(go.Scatter(x=train.index, y=train[target], name='Entrenamiento'), row=1, col=1)
fig.add_trace(go.Scatter(x=val.index, y=val[target], name='Validación'), row=1, col=1)
fig.add_trace(go.Scatter(x=test.index, y=test[target], name='Test'), row=1, col=1)
fig.add_trace(go.Scatter(x=train.index[-len(fitted_train):], y=fitted_train, name='Ajuste del modelo'), row=1, col=1)
fig.add_trace(go.Scatter(x=val.index[-len(fitted_val):], y=fitted_val, name='Ajuste del modelo'), row=1, col=1)

# Predicción sobre test
fig.add_trace(go.Scatter(x=test.index[-len(prediction):], y=prediction[:,0], name='Predicción'), row=1, col=1)

fig.show(renderer='colab')
