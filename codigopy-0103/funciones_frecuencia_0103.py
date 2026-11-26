# =====================================================
# ARCHIVO: funciones_frecuencia_0103.py
# PROPÓSITO: Funciones compartidas para procesamiento en frecuencia
# =====================================================
import os
import cv2
import numpy as np
from skimage import data
# Santiago Medrano NC 0103

def cargar_imagen():
    """Obtiene la imagen de texto (#41) en escala de grises."""
    print("Santiago Medrano NC 0103 - Lista #41")
    return data.text()

def obtener_espectro(imagen):
    """Calcula la Transformada de Fourier y devuelve el espectro visualizable. NC 0103"""
    f_transform = np.fft.fft2(imagen)
    f_shift = np.fft.fftshift(f_transform)
    espectro = 20 * np.log(np.abs(f_shift) + 1)
    return espectro

def aplicar_filtro_frecuencia(imagen, kernel):
    """Aplica un kernel en el dominio de la frecuencia con padding reflejado. NC 0103"""
    pad_size = 1
    imagen_padded = np.pad(imagen, pad_size, mode='reflect')
    rows, cols = imagen_padded.shape
    
    kernel_padded = np.zeros((rows, cols), dtype=np.float32)
    k_rows, k_cols = kernel.shape
    start_r = (rows - k_rows) // 2
    start_c = (cols - k_cols) // 2
    kernel_padded[start_r:start_r+k_rows, start_c:start_c+k_cols] = kernel
    
    kernel_padded_shifted = np.fft.ifftshift(kernel_padded)
    
    fft_img = np.fft.fft2(imagen_padded)
    fft_ker = np.fft.fft2(kernel_padded_shifted)
    
    resultado_fft = fft_img * fft_ker
    resultado_complejo = np.fft.ifft2(resultado_fft)
    resultado_real = np.real(resultado_complejo)
    
    return resultado_real[pad_size:-pad_size, pad_size:-pad_size]

def normalizar_visualizacion(imagen):
    """Convierte una respuesta de filtro a rango 0-255. NC 0103"""
    imagen_abs = np.abs(imagen)
    imagen_normalizada = cv2.normalize(imagen_abs, None, 0, 255, cv2.NORM_MINMAX)
    return imagen_normalizada.astype(np.uint8)

def guardar_grafica(figura, nombre_archivo):
    """Guarda una figura de matplotlib dentro de resultados-img-0103."""
    carpeta = "resultados-img-0103"
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, nombre_archivo)
    figura.savefig(ruta, dpi=150, bbox_inches="tight")
    print(f"✅ Imagen guardada correctamente en: {ruta}")
    print("Santiago Medrano NC 0103")