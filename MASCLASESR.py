import pandas as pd
import numpy as np
from numpy.linalg import pinv  # Inversa generalizada de Moore-Penrose (reemplaza MASS::ginv)


def crear_grupos_edad_sexo(data):
    """
    Crear grupos de edad y sexo.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame con variables P6020 (sexo) y P6040 (edad)

    Returns
    -------
    pd.DataFrame
        DataFrame con columnas E1S1, E1S2, E2S1, E2S2, E3S1, E3S2, E4S1, E4S2
    """
    df = data.copy()
    df['SEXO'] = pd.to_numeric(df['P6020'])
    df['EDAD'] = pd.to_numeric(df['P6040'])

    # Grupo 1: 0-14 años
    df['E1S1'] = np.where((df['EDAD'] >= 0) & (df['EDAD'] < 15) & (df['SEXO'] == 1), 1, 0)
    df['E1S2'] = np.where((df['EDAD'] >= 0) & (df['EDAD'] < 15) & (df['SEXO'] == 2), 1, 0)

    # Grupo 2: 15-24 años
    df['E2S1'] = np.where((df['EDAD'] >= 15) & (df['EDAD'] < 25) & (df['SEXO'] == 1), 1, 0)
    df['E2S2'] = np.where((df['EDAD'] >= 15) & (df['EDAD'] < 25) & (df['SEXO'] == 2), 1, 0)

    # Grupo 3: 25-54 años
    df['E3S1'] = np.where((df['EDAD'] >= 25) & (df['EDAD'] < 55) & (df['SEXO'] == 1), 1, 0)
    df['E3S2'] = np.where((df['EDAD'] >= 25) & (df['EDAD'] < 55) & (df['SEXO'] == 2), 1, 0)

    # Grupo 4: 55+ años
    df['E4S1'] = np.where((df['EDAD'] >= 55) & (df['SEXO'] == 1), 1, 0)
    df['E4S2'] = np.where((df['EDAD'] >= 55) & (df['SEXO'] == 2), 1, 0)

    return df


def calcular_residuos_calibrados(data, z_var="z"):
    """
    Calcular residuos calibrados por bloque.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame con variables necesarias para calibración.
        Se requiere índice secuencial 0-based; se aplica reset_index internamente.
    z_var : str
        Nombre de la variable z

    Returns
    -------
    np.ndarray
        Vector de residuos calibrados en el mismo orden de filas que data
    """
    data = data.reset_index(drop=True)
    bloques = data['ID_BLOQUE'].unique()
    ez_total = np.zeros(len(data))

    cols_grupos = ["E1S1", "E1S2", "E2S1", "E2S2", "E3S1", "E3S2", "E4S1", "E4S2"]

    for bloque_actual in bloques:
        mask = data['ID_BLOQUE'] == bloque_actual
        datos_bloque = data[mask]

        XK = datos_bloque[cols_grupos].to_numpy(dtype=float)
        dk = datos_bloque['FEX_P'].to_numpy(dtype=float)
        vk = datos_bloque['VK'].to_numpy(dtype=float)
        zk = datos_bloque[z_var].to_numpy(dtype=float)

        # MAT = sum_j dk[j]*vk[j] * outer(XK[j], XK[j]) = XK.T @ diag(dk*vk) @ XK
        MAT = XK.T @ (XK * (dk * vk).reshape(-1, 1))

        # Coeficientes de calibración
        Brz = pinv(MAT) @ (XK.T @ (dk * vk * zk))

        # Residuos
        ez = zk - XK @ Brz

        ez_total[np.where(mask)[0]] = ez

    return ez_total


def asignar_id_bloques(data):
    """
    Asignar ID a bloques.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame con variable BLOQUE

    Returns
    -------
    pd.DataFrame
        DataFrame con columna ID_BLOQUE agregada
    """
    bloques_unicos = (
        data[['BLOQUE']]
        .drop_duplicates()
        .sort_values('BLOQUE')
        .reset_index(drop=True)
        .assign(ID_BLOQUE=lambda df: range(1, len(df) + 1))
    )
    return data.merge(bloques_unicos, on='BLOQUE', how='left')


def calcular_varianza_total(data, vaux="vaux_temp", TT=None):
    """
    Calcular varianza total.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame con residuos y factores de expansión
    vaux : str
        Variable auxiliar (típicamente "mpio")
    TT : float or None
        Estimación puntual; si None se usa la columna TT del DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame con varianzas calculadas
    """
    tmp = data.copy()
    tmp['_ez_FEX'] = tmp['ez'] * tmp['FEX']
    tmp['_vcab_term'] = (tmp['ez'] ** 2) * tmp['VK'] * (tmp['VK'] - 1) * tmp['FEX_P']

    # Paso 1: totales por estrato-segmento
    agg_kwargs = dict(t=('_ez_FEX', 'sum'), Vcab=('_vcab_term', 'sum'))
    if TT is None:
        agg_kwargs['TT'] = ('TT', 'first')

    M9 = tmp.groupby(['estrato', vaux, 'segmento'], as_index=False).agg(**agg_kwargs)
    if TT is not None:
        M9['TT'] = TT

    # Paso 2: varianza entre estratos
    M10 = M9.groupby('estrato', as_index=False).agg(
        s2z=('t', 'var'),
        MI=('t', 'count'),
        TT=('TT', 'first'),
        Vcab=('Vcab', 'sum')
    )

    # Paso 3: varianza total
    M11 = pd.DataFrame([{
        'vr':   (M10['s2z'] * M10['MI']).sum(),
        'TT':   M10['TT'].iloc[0],
        'Vcab': M10['Vcab'].sum()
    }])

    return M11


def calcular_estadisticos_finales(varianza_data, indica, tipo="total"):
    """
    Calcular estadísticos finales.

    Parameters
    ----------
    varianza_data : pd.DataFrame
        DataFrame con columnas vr, Vcab y TT
    indica : str
        Nombre del indicador
    tipo : str
        Tipo de estimación: "total" o "razon"

    Returns
    -------
    pd.DataFrame
        DataFrame con estadísticos finales
    """
    df = varianza_data.copy()
    df['Vcab'] = np.where(-df['Vcab'] > df['vr'], 0, df['Vcab'])

    es = np.sqrt(df['vr'] + df['Vcab'])
    df[f'es{indica}'] = es
    df[f'li{indica}'] = df['TT'] - 1.96 * es
    df[f'ls{indica}'] = df['TT'] + 1.96 * es
    df[f"{'T' if tipo == 'total' else 'r'}{indica}"] = df['TT']
    df[indica] = es / df['TT']

    return df


################################################################################
# Descripción: Función para estimación de razones simples con calibración
################################################################################

def ESTIMACION(ENTRADA, VARX, VARY, VARESTR, VARCLAS,
               SALIDA=None, INDICA=None, VAUX="mpio"):
    """
    Estimación de razones con calibración.

    Calcula razones (proporciones) utilizando calibración post-estratificación
    por grupos de edad y sexo.

    Parameters
    ----------
    ENTRADA : pd.DataFrame
        DataFrame de entrada con los datos de la encuesta
    VARX : str
        Variable X (numerador)
    VARY : str
        Variable Y (denominador)
    VARESTR : str
        Variable de estrato
    VARCLAS : str
        Variable de clasificación
    SALIDA : str, optional
        Nombre del DataFrame de salida (no utilizado)
    INDICA : str
        Nombre del indicador para las columnas de salida
    VAUX : str
        Variable auxiliar (por defecto "mpio")

    Returns
    -------
    pd.DataFrame
        DataFrame con las estimaciones de razones y sus intervalos de confianza

    Examples
    --------
    resultado = ESTIMACION(
        ENTRADA=datos_encuesta,
        VARX="ocupados",
        VARY="pea",
        VARESTR="estrato",
        VARCLAS="sexo",
        INDICA="tasa_ocupacion",
        VAUX="mpio"
    )
    """
    # ============================================================================
    # PASO 1: Preparar datos
    # ============================================================================
    columnas_base = ["SEGMENTO", "DIRECTORIO", "P6020", "P6040", "FEX", "FEX_P", "BLOQUE"]
    columnas_necesarias = [VARCLAS, VARESTR, VAUX, VARX, VARY] + columnas_base
    faltantes = [c for c in columnas_necesarias if c not in ENTRADA.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en ENTRADA: {', '.join(faltantes)}")

    m1 = pd.DataFrame({
        'clase':      ENTRADA[VARCLAS].values,
        'estrato':    ENTRADA[VARESTR].values,
        'vaux_temp':  ENTRADA[VAUX].values,
        'segmento':   ENTRADA['SEGMENTO'].values,
        'DIRECTORIO': ENTRADA['DIRECTORIO'].values,
        'x':          ENTRADA[VARX].values,
        'y':          ENTRADA[VARY].values,
        'P6020':      ENTRADA['P6020'].values,
        'P6040':      ENTRADA['P6040'].values,
        'FEX':        ENTRADA['FEX'].values,
        'FEX_P':      ENTRADA['FEX_P'].values,
        'BLOQUE':     ENTRADA['BLOQUE'].values,
    })
    m1['VK'] = m1['FEX'] / m1['FEX_P']
    m1['x'] = m1['x'].fillna(0)
    m1['y'] = m1['y'].fillna(0)
    m1 = m1[m1['clase'].notna() & (m1['clase'].astype(str) != '')].reset_index(drop=True)

    m2 = crear_grupos_edad_sexo(m1)

    # ============================================================================
    # PASO 2: Calcular totales y razón global
    # ============================================================================
    m3 = m2.copy()
    m3['ty'] = (m3['y'] * m3['FEX']).sum()
    m3['tx'] = (m3['x'] * m3['FEX']).sum()

    M4 = m3.copy()
    M4['r'] = M4['ty'] / M4['tx']
    M4['z'] = (M4['y'] - M4['r'] * M4['x']) / M4['tx']

    # ============================================================================
    # PASO 3: Asignar IDs a bloques y agregar por hogar
    # ============================================================================
    M5 = asignar_id_bloques(M4)

    group_cols = ['clase', 'estrato', 'vaux_temp', 'segmento', 'DIRECTORIO',
                  'FEX_P', 'FEX', 'VK', 'r', 'ID_BLOQUE']
    cols_edad = ['E1S1', 'E1S2', 'E2S1', 'E2S2', 'E3S1', 'E3S2', 'E4S1', 'E4S2']

    M6 = (
        M5.groupby(group_cols, as_index=False)[['x', 'y', 'z'] + cols_edad]
        .sum()
        .rename(columns={'z': 'Z'})
        .sort_values('ID_BLOQUE')
        .reset_index(drop=True)
    )

    # ============================================================================
    # PASO 4: Calcular residuos calibrados
    # ============================================================================
    M6['ez'] = calcular_residuos_calibrados(M6, z_var='Z')

    # ============================================================================
    # PASO 5: Calcular varianza total (sin desagregación)
    # ============================================================================
    M6['_t_term']    = M6['ez'] * M6['FEX']
    M6['_vcab_term'] = (M6['ez'] ** 2) * M6['VK'] * (M6['VK'] - 1) * M6['FEX_P']

    M9 = M6.groupby(['estrato', 'vaux_temp', 'segmento'], as_index=False).agg(
        t=('_t_term', 'sum'),
        r=('r', 'first'),
        Vcab=('_vcab_term', 'sum')
    )

    M10 = M9.groupby('estrato', as_index=False).agg(
        s2z=('t', 'var'),
        MI=('t', 'count'),
        r=('r', 'first'),
        Vcab=('Vcab', 'sum')
    )

    m11 = pd.DataFrame([{
        'vr':   (M10['s2z'] * M10['MI']).sum(),
        'r':    M10['r'].iloc[0],
        'Vcab': M10['Vcab'].sum()
    }])

    m12 = m11.copy()
    m12['Vcab'] = np.where(-m12['Vcab'] > m12['vr'], 0, m12['Vcab'])
    es = np.sqrt(m12['vr'] + m12['Vcab'])
    m12[f'es{INDICA}'] = es.values
    m12[f'li{INDICA}'] = (m12['r'] - 1.96 * es).values
    m12[f'ls{INDICA}'] = (m12['r'] + 1.96 * es).values
    m12[f'r{INDICA}']  = m12['r'].values
    m12[INDICA]        = (es / m12['r']).values

    # ============================================================================
    # PASO 6: Estimaciones desagregadas por clase
    # ============================================================================
    t3 = m2.copy()
    t3['_yFEX'] = t3['y'] * t3['FEX']
    t3['_xFEX'] = t3['x'] * t3['FEX']
    t3['ty'] = t3.groupby('clase')['_yFEX'].transform('sum')
    t3['tx'] = t3.groupby('clase')['_xFEX'].transform('sum')

    t4 = t3.copy()
    t4['r'] = t4['ty'] / t4['tx']
    t4['z'] = (t4['y'] - t4['r'] * t4['x']) / t4['tx']

    T5 = asignar_id_bloques(t4)

    T6 = (
        T5.groupby(group_cols, as_index=False)[['x', 'y', 'z'] + cols_edad]
        .sum()
        .rename(columns={'z': 'Z'})
        .sort_values('ID_BLOQUE')
        .reset_index(drop=True)
    )

    T6['ez'] = calcular_residuos_calibrados(T6, z_var='Z')

    T6['_t_term']    = T6['ez'] * T6['FEX']
    T6['_vcab_term'] = (T6['ez'] ** 2) * T6['VK'] * (T6['VK'] - 1) * T6['FEX_P']

    T9 = T6.groupby(['clase', 'estrato', 'vaux_temp', 'segmento'], as_index=False).agg(
        t=('_t_term', 'sum'),
        r=('r', 'first'),
        Vcab=('_vcab_term', 'sum')
    )

    T10 = T9.groupby(['clase', 'estrato'], as_index=False).agg(
        s2z=('t', 'var'),
        MI=('t', 'count'),
        r=('r', 'first'),
        Vcab=('Vcab', 'sum')
    )

    T10['_s2z_MI'] = T10['s2z'] * T10['MI']
    T11 = T10.groupby('clase', as_index=False).agg(
        vr=('_s2z_MI', 'sum'),
        r=('r', 'first'),
        Vcab=('Vcab', 'sum')
    )

    t12 = T11.copy()
    t12['Vcab'] = np.where(-t12['Vcab'] > t12['vr'], 0, t12['Vcab'])
    es_t = np.sqrt(t12['vr'] + t12['Vcab'])
    t12[f'es{INDICA}'] = es_t.values
    t12[f'li{INDICA}'] = (t12['r'] - 1.96 * es_t).values
    t12[f'ls{INDICA}'] = (t12['r'] + 1.96 * es_t).values
    t12[f'r{INDICA}']  = t12['r'].values
    t12[INDICA]        = (es_t / t12['r']).values

    # ============================================================================
    # PASO 7: Combinar resultados
    # ============================================================================
    col_r  = f'r{INDICA}'
    col_es = f'es{INDICA}'
    col_li = f'li{INDICA}'
    col_ls = f'ls{INDICA}'

    fila_global = m12.copy()
    fila_global['clase'] = np.nan

    salida = pd.concat([fila_global, t12], ignore_index=True)
    salida = salida[['clase', col_r, col_es, col_li, col_ls, INDICA]]

    return salida


################################################################################
# Descripción: Funciones para estimaciones con múltiples clasificaciones
################################################################################

def masclasesR(base, clase1, clase2, varx, vary,
               salida, indica, vaux="mpio"):
    """
    Estimación de razones con múltiples clasificaciones.

    Realiza estimaciones de razones para múltiples niveles de una segunda
    variable de clasificación.

    Parameters
    ----------
    base : pd.DataFrame
        DataFrame de entrada con los datos de la encuesta
    clase1 : str
        Variable de clasificación principal
    clase2 : str
        Variable de clasificación secundaria
    varx : str
        Variable X (numerador)
    vary : str
        Variable Y (denominador)
    salida : str
        Nombre del cuadro de salida (se incluye en los resultados)
    indica : str
        Nombre del indicador para las columnas de salida
    vaux : str
        Variable auxiliar (por defecto "mpio")

    Returns
    -------
    pd.DataFrame
        DataFrame con estimaciones de razones para cada nivel de clase2

    Examples
    --------
    resultado = masclasesR(
        base=datos_encuesta,
        clase1="region",
        clase2="sexo",
        varx="ocupados",
        vary="pea",
        salida="cuadro2",
        indica="tasa_ocupacion"
    )
    """
    # Obtener valores únicos de clase2
    valores_clase2 = base[clase2].dropna().unique()

    # Estimación global (clase2 = 0)
    vvv = ESTIMACION(
        ENTRADA=base,
        VARX=varx,
        VARY=vary,
        VARESTR="ESTRATO",
        VARCLAS=clase1,
        INDICA=indica,
        VAUX=vaux
    )
    resultado = vvv.copy()
    resultado['clase2'] = 0

    # Estimaciones para cada valor de clase2
    for c2_val in valores_clase2:
        BASE_filtrado = base.copy()
        BASE_filtrado['filtro']    = np.where(BASE_filtrado[clase2] == c2_val, 1, 0)
        BASE_filtrado['varx_filt'] = BASE_filtrado[varx] * BASE_filtrado['filtro']
        BASE_filtrado['vary_filt'] = BASE_filtrado[vary] * BASE_filtrado['filtro']

        vvv_c2 = ESTIMACION(
            ENTRADA=BASE_filtrado,
            VARX='varx_filt',
            VARY='vary_filt',
            VARESTR='ESTRATO',
            VARCLAS=clase1,
            INDICA=indica,
            VAUX=vaux
        )
        vvv_c2 = vvv_c2.copy()
        vvv_c2['clase2'] = c2_val

        resultado = pd.concat([resultado, vvv_c2], ignore_index=True)

    # Agregar nombre del cuadro
    resultado['cuadro'] = salida

    return resultado
