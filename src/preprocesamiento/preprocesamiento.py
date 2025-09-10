import pandas as pd
from datetime import datetime
import os
import sys

# Función auxiliar que comprueba si un valor tiene formato de hora (HH:MM:SS)
def es_formato_hora(valor):
    if not pd.isna(valor):
        try:
            pd.to_datetime(valor, format='%H:%M:%S') 
            return True
        except ValueError:
            return False
    else: 
         return False
    

# Definición de los nombres de las columnas que se asignarán al archivo CSV
new_first_row = [
    "AX_Filt", "AZ_Filt", "GY_Filt", "KA", "KG", "AX", "AY", "AZ", "GX", "GY", "GZ",
    "Tmed", "CoeffSI", "SI", "Signo", "Caten", "Velo", "Event_A", "Blk", "Event_B",
    "RPM", "ºA"
]

# Construcción de la ruta de entrada con el nombre de archivo recibido por argumentos
file_path = fr'C:\Users\sergi\Desktop\TFG\TFG\entrada\{sys.argv[1]}'
new_file_path = os.path.splitext(file_path)[0] + '_modificado.csv'

# Leemos el archivo original y lo almacenamos en memoria
with open(file_path, 'r', encoding='utf-8') as file:
    lines = file.readlines()

# Copiamos el contenido del archivo para modificarlo
modified_lines = lines.copy()

# Sustituimos la cabecera con los nombres de columnas definidos previamente
modified_lines[1] = modified_lines[0]
modified_lines[0] = ';'.join(new_first_row) + '\n'

# Guardamos el archivo con la cabecera corregida en un nuevo CSV
with open(new_file_path, 'w', encoding='utf-8') as new_file:
    new_file.writelines(modified_lines)

print(f"Archivo modificado guardado en: {new_file_path}")


# Cargamos el CSV en un DataFrame para trabajar con él
data = pd.read_csv(new_file_path, sep=';', na_values=['', 'NaN'])

# Eliminamos la última columna, que no contiene información útil
data = data.drop(data.columns[-1], axis=1)

# Obtenemos la fecha y la hora de la primera fila del archivo para construir la marca temporal
columnas = data.columns
hora = str(data.iloc[0,3])
fecha = str(data.iloc[0,2]).replace('-','/')
print(fecha, hora)

# Unificamos fecha y hora en un solo objeto datetime
fecha_hora = datetime.strptime(str(fecha) + ' ' + str(hora), '%d/%m/%Y %H:%M:%S')


# Definimos el intervalo de muestreo entre filas (0,125s)
intervalo = pd.Timedelta(seconds=0.125)
j = 1
columna_tiempo = []

# Calculamos el timestamp de cada fila del dataset
for index, fila in data.iterrows():
        # Si el valor de la primera columna es una hora válida, actualizamos el reloj
        if es_formato_hora(fila.iloc[0]):
            j = 1
            hora = fila.iloc[0]
            fecha_hora = datetime.strptime(str(fecha) + ' ' + str(hora), '%d/%m/%Y %H:%M:%S')
            columna_tiempo.append(fecha_hora)

        # Si la fila contiene la cadena especial, significa un nuevo arranque → se ignora
        elif fila.iloc[12] == 'DOBACK-V1-PB15-X****':
            columna_tiempo.append("NaN")

        # En caso contrario, generamos la hora sumando el intervalo
        else:
            fecha_hora_i = fecha_hora + j * intervalo
            columna_tiempo.append(fecha_hora_i)
            j = j + 1

# Insertamos la nueva columna de timestamp en el DataFrame
data.insert(0, "Timestamp", columna_tiempo)             
 
# Eliminamos filas duplicadas para evitar inconsistencias
data_sin_duplicados = data.drop_duplicates(keep='first')

# Eliminamos filas con valores vacíos o no válidos
data_sin_nan = data_sin_duplicados.dropna(axis=0, how='any')

# Guardamos el DataFrame limpio en un nuevo archivo CSV en la carpeta de salida
data_sin_nan.to_csv(fr'C:\Users\sergi\Desktop\TFG\TFG\salida\{sys.argv[1]}', sep=';', index=False)


