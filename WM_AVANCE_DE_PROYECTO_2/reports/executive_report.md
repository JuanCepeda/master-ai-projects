# Reporte Ejecutivo de Experiencia de Usuario (UX/QA)
**Aplicación:** Walmart México (iOS - App ID: 823947897)  
**Fecha de generación:** 2026-12-04 15:04  

---

## 1. Indicadores Clave de Desempeño (KPIs)
* **Total de reseñas analizadas:** 500
* **Calificación promedio histórica:** 3.27 / 5.00 estrellas
* **Tasa de insatisfacción (1-2 estrellas):** 36.8%
* **Alertas silenciosas (4-5 estrellas con texto de queja):** 24 casos detectados

---

## 2. Desempeño del Modelo Predictivo (Validación Técnica)
* **Exactitud (Accuracy):** 72.00%
* **F1-Score Ponderado:** 72.22%
* **Muestras evaluadas en prueba (20%):** 100

---

## 3. Matriz de Priorización de Problemas (Tópicos LDA en Quejas)
Agrupamiento automático de reseñas insatisfechas para orientar acciones de Desarrollo y QA:

| Tópico Detectado | Volumen en Quejas | Palabras Clave Asociadas |
| :--- | :--- | :--- |
| **Tópico 1** | 30 (16.3%) | `pedidos, mal, jamas, cosas, productos, mis` |
| **Tópico 2** | 44 (23.9%) | `pedido, pago, deja, pagar, tienda, hacer` |
| **Tópico 3** | 60 (32.6%) | `productos, servicio, domicilio, linea, pedidos, entrega` |
| **Tópico 4** | 50 (27.2%) | `pedido, atencion, pesimo, ahora, servicio, codigo` |

---

## 4. Monitoreo de Estabilidad por Versión de la App (Top 5)
| Versión | Reseñas | Calificación Promedio | Estado Operativo |
| :--- | :--- | :--- | :--- |
| v26.41.1 | 152 | 3.00 ★ | Estable |
| v26.34 | 92 | 3.11 ★ | Estable |
| v26.36 | 55 | 3.55 ★ | Estable |
| v26.32 | 41 | 3.27 ★ | Estable |
| v26.39 | 40 | 3.27 ★ | Estable |

---

## 5. Recomendaciones Accionables para el Negocio
1. **Equipo de QA / Ingeniería:** Priorizar la revisión de los flujos asociados al **Tópico 1** y **Tópico 2**, ya que concentran el mayor volumen de fricción en usuarios de 1 y 2 estrellas.
2. **Equipo de Producto / UX:** Auditar los **24 casos de discrepancia** donde el usuario otorgó calificación alta pero el modelo detectó lenguaje de insatisfacción en el comentario.
3. **Monitoreo Continuo:** Utilizar este pipeline tras cada despliegue en App Store para detectar caídas de calificación por debajo de `2.5 ★` en las primeras 48 horas.
