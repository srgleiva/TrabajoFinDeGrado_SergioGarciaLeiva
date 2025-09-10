import pandas as pd
import numpy as np
import os
from datetime import datetime

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import matplotlib.pyplot as plt
import plotly.graph_objs as go
from plotly.subplots import make_subplots

from tensorflow.keras.preprocessing import timeseries_dataset_from_array
from tensorflow.keras.layers import Input, LSTM, Dense
from tensorflow.keras.models import Model
from sklearn.metrics import mean_squared_error, mean_absolute_error

# -------------------------------------------
# Carga de archivos CSV desde un directorio
# -------------------------------------------
directorio_csv = '/content/'  # Directorio donde están los CSV
lista_dfs = []  # Lista donde se guardarán todos los DataFrames individuales

# Recorremos todos los archivos del directorio
for archivo in os.listdir(directorio_csv):
    ruta_completa_archivo = os.path.join(directorio_csv, archivo)
    # Verificamos que sea un archivo CSV
    if os.path.isfile(ruta_completa_archivo) and archivo.lower().endswith('.csv'):
        try:
            # Leemos cada CSV y lo añadimos a la lista
            df_individual = pd.read_csv(ruta_completa_archivo, sep=';', na_values=['', 'NaN'])
            lista_dfs.append(df_individual)
        except Exception as e:
            print(f"Error al leer el archivo {archivo}: {e}")

# Concatenamos todos los DataFrames en uno solo
if lista_dfs:
    df = pd.concat(lista_dfs, ignore_index=True)
    print(f"Se han combinado {len(lista_dfs)} archivos CSV en un DataFrame con {len(df)} filas.")

# -------------------------------------------
# Preprocesamiento
# -------------------------------------------
df['SI'] = df['SI']/100  # Normalizamos la variable SI (target) a rango 0-1
target = 'SI'

# Eliminamos columnas que no sean numéricas
df = df.select_dtypes(include=['number'])

# Normalizamos todas las columnas para que el modelo funcione correctamente
scaler = MinMaxScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

# -------------------------------------------
# Preparación de datos para el modelo
# -------------------------------------------
steps = 16  # Número de pasos a predecir a futuro (16 filas ~ 2 segundos)
window = steps * 1  # Ventana temporal (puede modificarse según necesidad)

# División de datos en train, validation y test (60%, 10%, 30%)
train_size = int(len(df_scaled)*0.6)
val_size = int(len(df_scaled)*0.1)
test_size = int(len(df_scaled)*0.3)

train = df_scaled.iloc[:train_size, :]
val = df_scaled.iloc[train_size:(train_size + val_size), :]
test = df_scaled.iloc[-test_size:, :]

# Entradas: todas las columnas
# Salida: solo la variable SI
train_input = train.to_numpy()[:-steps]
train_output = train[target].to_numpy()[steps:]

val_input = val.to_numpy()[:-steps]
val_output = val[target].to_numpy()[steps:]

test_input = test.to_numpy()[:-steps]
test_output = test[target].to_numpy()[steps:]

# Convertimos los arrays a float32, necesario para TensorFlow
train_input = train_input.astype(np.float32)
train_output = train_output.astype(np.float32)
val_input = val_input.astype(np.float32)
val_output = val_output.astype(np.float32)
test_input = test_input.astype(np.float32)
test_output = test_output.astype(np.float32)

# -------------------------------------------
# Creación de datasets con ventana temporal
# -------------------------------------------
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

# -------------------------------------------
# Definición del modelo LSTM multivariante
# -------------------------------------------
input_layer = Input(shape=(None, train_input.shape[1]))  # Se usan todas las features
x = LSTM(80, return_sequences=True)(input_layer)  # Primera capa LSTM
x = LSTM(40)(x)  # Segunda capa LSTM
x = Dense(40, activation='relu')(x)  # Capa densa
output_layer = Dense(1, activation='sigmoid')(x)  # Capa de salida
model = Model(inputs=input_layer, outputs=output_layer)
model.summary()  # Mostrar arquitectura del modelo

# Compilación y entrenamiento
model.compile(loss='mae', optimizer='adam')
history = model.fit(rolling_window,
                   epochs=10,  # Se pueden cambiar las épocas según necesidad
                   validation_data=val_window,
                   verbose=1,
                   shuffle=False)

# Gráfico de la función de pérdida durante entrenamiento
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.legend()
plt.show()

# -------------------------------------------
# Predicción y métricas
# -------------------------------------------
prediction = model.predict(test_window)

mse = mean_squared_error(prediction, test_output[-len(prediction):])
mae = mean_absolute_error(prediction, test_output[-len(prediction):])

print(f'MSE: {mse}')
print(f'MAE: {mae}')

# -------------------------------------------
# Sistema de alertas
# -------------------------------------------

if (prediction < 0.5).any():  # Umbral general
    if (prediction >= 0.3).any():
        print("Alarma amarilla")
    else:
        print("Alarma roja")

# -------------------------------------------
# Visualización de la predicción junto con los datos
# -------------------------------------------
fig = make_subplots(rows=1, cols=1)
fig.add_trace(go.Scatter(x=train.index, y=train[target], name='Entrenamiento'), row=1, col=1)
fig.add_trace(go.Scatter(x=val.index, y=val[target], name='Validación'), row=1, col=1)
fig.add_trace(go.Scatter(x=test.index, y=test[target], name='Test'), row=1, col=1)
fig.add_trace(go.Scatter(x=test.index[-len(prediction):], y=prediction[:,0], name='Predicción'), row=1, col=1)
fig.show(renderer='colab')
