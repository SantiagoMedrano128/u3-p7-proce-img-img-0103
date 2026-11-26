import numpy as np
import matplotlib.pyplot as plt
from funciones_frecuencia_0103 import (
    cargar_imagen, aplicar_filtro_frecuencia,
    normalizar_visualizacion, guardar_grafica
)

imagen = cargar_imagen()

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

gx = aplicar_filtro_frecuencia(imagen, sobel_x)
gy = aplicar_filtro_frecuencia(imagen, sobel_y)

# Magnitud del gradiente: G = sqrt(Gx^2 + Gy^2)
magnitud = np.sqrt(gx**2 + gy**2)
magnitud_vis = normalizar_visualizacion(magnitud)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(imagen, cmap='gray')
axes[0].set_title('Imagen Original (data.text)')
axes[0].axis('off')

axes[1].imshow(magnitud_vis, cmap='gray')
axes[1].set_title('Magnitud del Gradiente (Bordes Completos)')
axes[1].axis('off')

plt.tight_layout()
guardar_grafica(fig, "04_magnitud_gradiente_0103.png")
plt.show()