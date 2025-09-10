import streamlit as st
import pandas as pd
import numpy as np
from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt
from lifelines.statistics import logrank_test
from io import BytesIO
from matplotlib import transforms

# Configuración de la página
st.set_page_config(
    page_title="Análisis de Supervivencia de Bombas",
    page_icon="📊",
    layout="wide"
)

# Título de la app
st.title("📈 Análisis de Supervivencia de Bombas (Kaplan-Meier)")
st.markdown("""
Esta aplicación calcula y visualiza curvas de supervivencia utilizando el método de Kaplan-Meier.
Sube un archivo con los datos de las bombas para analizar su tiempo hasta el fallo.
By Kevin Andagoya
Mayo 2025
""")

# --- Sidebar para parámetros y tutorial ---
with st.sidebar:
    st.header("Configuración del Análisis")
    show_confidence = st.checkbox("Mostrar intervalos de confianza", value=True)
    show_censors = st.checkbox("Mostrar marcas de censura", value=True)
    show_mtbf = st.checkbox("Mostrar valores de MTBF", value=True)  # Nueva opción
    plot_style = st.selectbox("Estilo del gráfico", ["default", "ggplot", "classic", "dark_background"])

    # --- Sección de Tutorial ---
    st.header("📚 Tutorial")
    with st.expander("1. Estructura del archivo de datos"):
        st.markdown("""
        **Formato requerido:**
        - El archivo debe ser CSV o TXT
        - Debe contener al menos estas dos columnas (los nombres deben coincidir exactamente):
          - `Tiempo_hasta_evento`: Tiempo en días hasta que ocurre el fallo o hasta la última observación
          - `Estado`: Variable binaria donde:
            - `1` indica que ocurrió un fallo (dato no censurado)
            - `0` indica que no se observó fallo (dato censurado)
	**Ejemplo 1: Pozos que se quedan a WO:** Queremos saber todos los pozos que se quedan a WO y la probabilidad de que se tenga que usar ese tipo de bomba en el tiempo.Entonces equipos con Manual off, desprendimiento de tubería y fallas deben estar en estado 1.Todos los pozos que aún están activos deben estar en estado 0.
**Ejemplo 2: Supervivencia de equipos ESP:** Queremos saber la supervivencia de los equipos y la probabilidad de que cierto tipo bomba falle en el tiempo.Entonces equipos con Manual off, desprendimiento de tubería y fallas no asociadas a ESP deben estar en estado 0.Todos los pozos que aún están activos deben estar en estado 0 y los pozos que sí tuvieron una falla en la ESP deben estar en estado 1.
**Ejemplo 3: Tendencia de supervivencia año a año** Queremos saber la tendencia de supervivencia de los equipos año a año, es decir, tener una curva de KM de cada año de las ESPs instaladas. El criterio de 1 y 0 se puede analizar como en los ejemplos anteriores.En la columna `Pump` se colocará el año en el que la ESP fue instalada.

        **Ejemplo de estructura:**


        ```
        ID_Bomba,Tiempo_hasta_evento,Pump,Estado
        BombaA,365,DN1750,1
        BombaB,200,DN1750,0
        BombaC,500,RCLXF,1
        ```

        **Notas:**
        - Si tienes datos agrupados (ej. diferentes tipos de bombas), incluye una columna adicional llamada `Pump`
        - Los tiempos deben ser números positivos
        """)

    with st.expander("2. ¿Por qué usar Kaplan-Meier?"):
        st.markdown("""
        **¿Qué es el método Kaplan-Meier?**
        - Es un método no paramétrico para estimar la función de supervivencia a partir de datos de tiempo hasta el evento
        - También conocido como estimador "producto-límite"
        - Desarrollado por Edward Kaplan y Paul Meier en 1958

        **Ventajas clave:**
        1. **Manejo de datos censurados**: Especialmente adecuado cuando:
           - Algunos sujetos aún no han experimentado el evento al final del estudio
           - Hay pérdidas durante el seguimiento
           - Los tiempos de observación varían entre sujetos

        2. **No requiere supuestos distribucionales**:
           - No asume una distribución específica para los tiempos de supervivencia
           - Es completamente empírico (basado en los datos observados)

        3. **Estimación en tiempo discreto**:
           - Proporciona estimaciones en los tiempos exactos donde ocurren eventos
           - No suaviza artificialmente la curva

        4. **Facilidad de interpretación**:
           - La curva resultante es escalonada, mostrando claramente los cambios en cada evento
        """)

    with st.expander("3. Intervalos de confianza"):
        st.markdown("""
        **¿Qué son los intervalos de confianza?**
        - Representan el rango de valores dentro del cual se espera que se encuentre la verdadera curva de supervivencia con un 95% de confianza
        - Cuanto más anchos son los intervalos, mayor es la incertidumbre en la estimación
        """)

    with st.expander("4. Marcas de censura"):
        st.markdown("""
        **¿Qué son las marcas de censura?**
        - Son pequeños símbolos (generalmente ticks verticales) que aparecen en la curva de supervivencia
        - Indican los puntos donde se produjo censura de datos
        """)

    with st.expander("5. Datos censurados vs no censurados"):
        st.markdown("""
        **Datos no censurados (Estado = 1):**
        - Representan observaciones donde efectivamente ocurrió el fallo
        - Sabemos exactamente cuándo falló el equipo

        **Datos censurados (Estado = 0):**
        - Representan casos donde:
          - El equipo aún funcionaba al final del estudio
          - Se perdió el seguimiento antes de que ocurriera un fallo
          - El equipo fue retirado por razones no relacionadas con fallos
        """)

    with st.expander("6. Definición de MTBF"):
        st.markdown("""
        **MTBF (Mean Time Between Failures - Tiempo Medio Entre Fallos):**
        - Es el tiempo promedio que transcurre entre un fallo y el siguiente en un sistema reparable
        - Se calcula como la suma de los tiempos operativos dividida por el número de fallos
        """)

# --- Carga de datos ---
uploaded_file = st.file_uploader(
    "Sube tu archivo de datos (TXT o CSV)",
    type=["txt", "csv"],
    help="El archivo debe contener columnas para tiempo hasta evento y estado"
)

@st.cache_data(show_spinner="Procesando datos...")
def load_data(file):
    """Función para cargar y validar los datos"""
    try:
        sep = "\t" if file.name.endswith('.txt') else ","
        data = pd.read_csv(file, sep=sep)

        required_cols = {"Tiempo_hasta_evento", "Estado"}
        if not required_cols.issubset(data.columns):
            missing = required_cols - set(data.columns)
            st.error(f"Faltan columnas requeridas: {missing}")
            return None

        return data
    except Exception as e:
        st.error(f"Error al cargar el archivo: {str(e)}")
        return None

def calculate_mtbf(data, group_col=None, group_val=None):
    """Calcula MTBF para datos globales o por grupo"""
    if group_col is not None and group_val is not None:
        subset = data[(data[group_col] == group_val) & (data["Estado"] == 1)]
    else:
        subset = data[data["Estado"] == 1]

    if len(subset) > 0:
        return subset["Tiempo_hasta_evento"].mean()
    return np.nan

if uploaded_file:
    data = load_data(uploaded_file)

    if data is not None:
        # Mostrar resumen de datos
        st.subheader("Resumen de Datos")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total de bombas", len(data))

        with col2:
            st.metric("Bombas con fallo", data["Estado"].sum())

        with col3:
            st.metric("Bombas censuradas", len(data) - data["Estado"].sum())

        # Mostrar datos expandible
        with st.expander("Ver datos completos"):
            st.dataframe(data, height=300)

        # --- Análisis Global ---
        st.subheader("Análisis Global de Supervivencia")

        kmf = KaplanMeierFitter()
        kmf.fit(
            durations=data["Tiempo_hasta_evento"],
            event_observed=data["Estado"],
            label="Todas las bombas"
        )

        # Calcular MTBF global
        mtbf_global = calculate_mtbf(data)

        # Configurar estilo del gráfico
        plt.style.use(plot_style)
        fig, ax = plt.subplots(figsize=(12, 7))

        # Graficar con parámetros configurables
        kmf.plot_survival_function(
            ax=ax,
            ci_show=show_confidence,
            show_censors=show_censors
        )

        # Mejorar formato del gráfico
        title = "Curva de Supervivencia Global" + (f"\nMTBF: {mtbf_global:.1f} días" if show_mtbf else "")
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Tiempo (días)", fontsize=12)
        ax.set_ylabel("Probabilidad de No Fallo", fontsize=12)
        ax.grid(True, alpha=0.3)

        # Añadir línea vertical para MTBF global solo si está habilitado
        if show_mtbf and not np.isnan(mtbf_global):
            ax.axvline(x=mtbf_global, color='red', linestyle='--', alpha=0.5)
            transform = transforms.blended_transform_factory(ax.transData, ax.transAxes)

            ax.annotate(f'MTBF Global: {mtbf_global:.1f} días',
                       xy=(mtbf_global, 0),
                       xytext=(mtbf_global, 0.85),
                       textcoords=transform,
                       xycoords=transform,
                       fontsize=10,
                       arrowprops=dict(facecolor='red', arrowstyle="->", relpos=(0.5, 0), alpha=0.7),
                       bbox=dict(boxstyle="round", fc="w", alpha=0.8),
                       ha='center', va='center')

        ax.legend(fontsize=10)
        st.pyplot(fig)

        # Mostrar estadísticas resumidas
        median_survival = kmf.median_survival_time_
        st.write(f"""
        - **Mediana de supervivencia**: {median_survival:.1f} días
        - **MTBF (Tiempo Medio Entre Fallos)**: {mtbf_global:.1f} días
        - **Probabilidad de supervivencia a 1 año**: {kmf.predict(365):.2%}
        - **Probabilidad de supervivencia a 2 años**: {kmf.predict(730):.2%}
        """)

        # --- Exportación de resultados globales ---
        st.subheader("Exportar Resultados Globales")

        # Exportar datos de supervivencia global
        survival_table_global = kmf.survival_function_
        survival_table_global["Probabilidad_Supervivencia"] = survival_table_global.iloc[:, 0]

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                label="Descargar tabla de supervivencia global (CSV)",
                data=survival_table_global.to_csv(index=True).encode('utf-8'),
                file_name="tabla_supervivencia_global.csv",
                mime="text/csv"
            )

        with col2:
            buf_global = BytesIO()
            fig.savefig(buf_global, format="png", dpi=300, bbox_inches="tight")
            buf_global.seek(0)

            st.download_button(
                label="Descargar gráfico global (PNG)",
                data=buf_global,
                file_name="curva_supervivencia_global.png",
                mime="image/png"
            )

        # --- Análisis por Grupos ---
        if "Pump" in data.columns:
            st.subheader("Análisis Comparativo por Tipo de Bomba")

            # Convertir la columna Pump a string para manejo consistente
            data["Pump"] = data["Pump"].astype(str)

            # Selector de grupos
            pump_types = sorted(data["Pump"].unique())
            selected_pumps = st.multiselect(
                "Selecciona los años de fabricación a comparar:",
                options=pump_types,
                default=list(pump_types[:min(3, len(pump_types))]),  # Mostrar hasta 3 por defecto
                key="pump_selector"
            )

            if len(selected_pumps) >= 1:
                # Configurar gráfico comparativo
                fig2, ax2 = plt.subplots(figsize=(12, 7))
                stats_dict = {}
                survival_tables = {}

                # Graficar cada grupo seleccionado
                for i, pump in enumerate(selected_pumps):
                    mask = data["Pump"] == pump
                    kmf.fit(
                        durations=data[mask]["Tiempo_hasta_evento"],
                        event_observed=data[mask]["Estado"],
                        label=f"Año {pump}"
                    )
                    kmf.plot_survival_function(
                        ax=ax2,
                        ci_show=show_confidence,
                        show_censors=show_censors
                    )

                    # Guardar tabla de supervivencia
                    survival_tables[pump] = kmf.survival_function_
                    survival_tables[pump].rename(columns={'KM_estimate': f'Supervivencia_{pump}'}, inplace=True)

                    # Calcular estadísticas
                    mtbf = calculate_mtbf(data, "Pump", pump)
                    stats_dict[pump] = {
                        "Mediana": kmf.median_survival_time_,
                        "MTBF": mtbf,
                        "1 año": kmf.predict(365),
                        "2 años": kmf.predict(730)
                    }

                    # Añadir línea vertical para MTBF solo si está habilitado
                    if show_mtbf and not np.isnan(mtbf):
                        ax2.axvline(x=mtbf, color='red', linestyle='--', alpha=0.3)

                        transform = transforms.blended_transform_factory(ax2.transData, ax2.transAxes)

                        y_pos = 0.85 - (i * 0.10)
                        x_offset = mtbf * 0.05

                        ax2.annotate(f'Año {pump} MTBF: {mtbf:.1f} días',
                                    xy=(mtbf, 0),
                                    xytext=(mtbf + x_offset, y_pos),
                                    textcoords=transform,
                                    xycoords=transform,
                                    fontsize=9,
                                    arrowprops=dict(facecolor='red', arrowstyle="->", relpos=(0.5, 0), alpha=0.5),
                                    bbox=dict(boxstyle="round", fc="w", alpha=0.7),
                                    ha='left', va='center')

                # Mejorar formato del gráfico comparativo
                ax2.set_title("Comparación de Supervivencia por Año de Fabricación", fontsize=14)
                ax2.set_xlabel("Tiempo (días)", fontsize=12)
                ax2.set_ylabel("Probabilidad de No Fallo", fontsize=12)
                ax2.grid(True, alpha=0.3)

                if len(selected_pumps) > 3:
                    ax2.legend(fontsize=10, bbox_to_anchor=(1.05, 1), loc='upper left')
                else:
                    ax2.legend(fontsize=10, loc='upper right')

                st.pyplot(fig2)

                # Mostrar tabla comparativa de estadísticas
                st.subheader("Estadísticas Comparativas")
                stats_df = pd.DataFrame.from_dict(stats_dict, orient='index')
                stats_df.columns = ["Mediana (días)", "MTBF (días)", "Prob. 1 año", "Prob. 2 años"]
                st.dataframe(stats_df.style.format({
                    "Mediana (días)": "{:.1f}",
                    "MTBF (días)": "{:.1f}",
                    "Prob. 1 año": "{:.2%}",
                    "Prob. 2 años": "{:.2%}"
                }))

                # Test de log-rank para comparación estadística
                if len(selected_pumps) == 2:
                    mask1 = data["Pump"] == selected_pumps[0]
                    mask2 = data["Pump"] == selected_pumps[1]

                    results = logrank_test(
                        data[mask1]["Tiempo_hasta_evento"],
                        data[mask2]["Tiempo_hasta_evento"],
                        data[mask1]["Estado"],
                        data[mask2]["Estado"]
                    )

                    st.write("**Prueba estadística (log-rank):**")
                    st.write(f"- Valor p: {results.p_value:.4f}")
                    st.write(f"- ¿Diferencias significativas? {'Sí' if results.p_value < 0.05 else 'No'}")

                # --- Exportación de resultados por grupos ---
                st.subheader("Exportar Resultados por Grupos")

                # Crear DataFrame combinado con todas las curvas de supervivencia
                combined_survival = pd.concat(survival_tables.values(), axis=1)

                col1, col2 = st.columns(2)

                with col1:
                    st.download_button(
                        label="Descargar tablas de supervivencia combinadas (CSV)",
                        data=combined_survival.to_csv(index=True).encode('utf-8'),
                        file_name="tablas_supervivencia_combinadas.csv",
                        mime="text/csv"
                    )

                    st.write("Descargar tablas por grupo:")
                    for pump in selected_pumps:
                        st.download_button(
                            label=f"Descargar Año {pump} (CSV)",
                            data=survival_tables[pump].to_csv(index=True).encode('utf-8'),
                            file_name=f"tabla_supervivencia_{pump}.csv",
                            mime="text/csv",
                            key=f"csv_{pump}"
                        )

                with col2:
                    buf_comparative = BytesIO()
                    fig2.savefig(buf_comparative, format="png", dpi=300, bbox_inches="tight")
                    buf_comparative.seek(0)

                    st.download_button(
                        label="Descargar gráfico comparativo (PNG)",
                        data=buf_comparative,
                        file_name="curva_supervivencia_comparativa.png",
                        mime="image/png"
                    )

            else:
                st.warning("Selecciona al menos un año de fabricación para comparar.")
