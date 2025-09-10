import os
import subprocess

# Función que recorre un directorio de entrada y llama al script de preprocesamiento
# sobre cada archivo CSV encontrado
def preprocesar_directorio(dir_entrada, dir_salida):
    
    # Recorremos todos los archivos del directorio de entrada
    for filename in os.listdir(dir_entrada):
        # Solo procesamos los archivos que tengan extensión .CSV
        if filename.endswith('.CSV'):
            file_path = os.path.join(dir_entrada, filename)
            
            # Ejecutamos el script 'preprocesamiento.py' con el archivo como argumento
            # Se usa 'subprocess.run' para lanzar un nuevo proceso de Python
            subprocess.run(["python", "preprocesamiento.py", filename], check=True)     

# Definimos las rutas de entrada y salida para los archivos a procesar
dir_entrada = r'C:\Users\sergi\Desktop\TFG\TFG\entrada'
dir_salida = r'C:\Users\sergi\Desktop\TFG\TFG\salida'

# Llamamos a la función principal de preprocesamiento masivo
preprocesar_directorio(dir_entrada, dir_salida)
