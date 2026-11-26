import numpy as np
import matplotlib.pyplot as plt
from funciones_frecuencia_0103 import (
    cargar_imagen, obtener_espectro, aplicar_filtro_frecuencia,
    normalizar_visualizacion, guardar_grafica
)

imagen = cargar_imagen()

# Kernel Sobel X (detecta bordes verticales)
sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)

resultado_x = aplicar_filtro_frecuencia(imagen, sobel_x)
resultado_vis = normalizar_visualizacion(resultado_x)
espectro_filtrado = obtener_espectro(resultado_x)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(resultado_vis, cmap='gray')
axes[0].set_title('Filtro Sobel X (Bordes Verticales)')
axes[0].axis('off')

axes[1].imshow(espectro_filtrado, cmap='gray')
axes[1].set_title('Espectro tras Sobel X')
axes[1].axis('off')

plt.tight_layout()
guardar_grafica(fig, "02_sobel_x_0103.png")
plt.show()