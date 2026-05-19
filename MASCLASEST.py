################################################################################
# Archivo: MASCLASEST.py
# Descripción: Estimación de totales con calibración post-estratificada
#              Traducción fiel de utils.R + estimrazon.R + masclases.R
################################################################################

import numpy as np
import pandas as pd
from numpy.linalg import pinv   # Equivalente a MASS::ginv() (Moore-Penrose)


# ==============================================================================
# SECCIÓN 1: utils.R — Funciones auxiliares
# ==============================================================================

def crear_grupos_edad_sexo(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    df["SEXO"] = pd.to_numeric(df["P6020"], errors="coerce")
    df["EDAD"] = pd.to_numeric(df["P6040"], errors="coerce")

    # Grupo 1: 0-14 años
    df["E1S1"] = ((df["EDAD"] >= 0)  & (df["EDAD"] < 15) & (df["SEXO"] == 1)).astype(int)
    df["E1S2"] = ((df["EDAD"] >= 0)  & (df["EDAD"] < 15) & (df["SEXO"] == 2)).astype(int)
    # Grupo 2: 15-24 años
    df["E2S1"] = ((df["EDAD"] >= 15) & (df["EDAD"] < 25) & (df["SEXO"] == 1)).astype(int)
    df["E2S2"] = ((df["EDAD"] >= 15) & (df["EDAD"] < 25) & (df["SEXO"] == 2)).astype(int)
    # Grupo 3: 25-54 años
    df["E3S1"] = ((df["EDAD"] >= 25) & (df["EDAD"] < 55) & (df["SEXO"] == 1)).astype(int)
    df["E3S2"] = ((df["EDAD"] >= 25) & (df["EDAD"] < 55) & (df["SEXO"] == 2)).astype(int)
    # Grupo 4: 55+ años
    df["E4S1"] = ((df["EDAD"] >= 55) & (df["SEXO"] == 1)).astype(int)
    df["E4S2"] = ((df["EDAD"] >= 55) & (df["SEXO"] == 2)).astype(int)

    return df


def calcular_residuos_calibrados(data: pd.DataFrame, z_var: str = "z") -> np.ndarray:
    cols_grupos = ["E1S1", "E1S2", "E2S1", "E2S2", "E3S1", "E3S2", "E4S1", "E4S2"]
    data        = data.reset_index(drop=True)
    bloques     = data["ID_BLOQUE"].unique()
    ez_total    = np.zeros(len(data))

    for bloque_actual in bloques:
        mask         = data["ID_BLOQUE"] == bloque_actual
        datos_bloque = data[mask]

        XK = datos_bloque[cols_grupos].to_numpy(dtype=float)
        dk = datos_bloque["FEX_P"].to_numpy(dtype=float)
        vk = datos_bloque["VK"].to_numpy(dtype=float)
        zk = datos_bloque[z_var].to_numpy(dtype=float)

        # MAT = XK' diag(dk*vk) XK   (vectorizado)
        weights = dk * vk
        MAT     = XK.T @ (XK * weights[:, np.newaxis])
        Brz     = pinv(MAT) @ (XK.T @ (weights * zk))
        ez      = zk - XK @ Brz

        ez_total[np.where(mask)[0]] = ez

    return ez_total


def asignar_id_bloques(data: pd.DataFrame) -> pd.DataFrame:
    bloques_unicos = (
        data[["BLOQUE"]]
        .drop_duplicates()
        .sort_values("BLOQUE")
        .reset_index(drop=True)
        .assign(ID_BLOQUE=lambda df: range(1, len(df) + 1))
    )
    return data.merge(bloques_unicos, on="BLOQUE", how="left")


def calcular_varianza_total(
    data: pd.DataFrame,
    vaux: str = "vaux_temp",
    TT: float = None
) -> pd.DataFrame:
    tmp = data.copy()
    tmp["_ez_FEX"] = tmp["ez"] * tmp["FEX"]
    tmp["_vcab"]   = (tmp["ez"] ** 2) * tmp["VK"] * (tmp["VK"] - 1) * tmp["FEX_P"]

    # Paso 1: totales por estrato-vaux-segmento
    agg_kw = dict(t=("_ez_FEX", "sum"), Vcab=("_vcab", "sum"))
    if TT is None:
        agg_kw["TT"] = ("TT", "first")

    M9 = tmp.groupby(["estrato", vaux, "segmento"], as_index=False).agg(**agg_kw)
    if TT is not None:
        M9["TT"] = TT

    # Paso 2: varianza entre estratos  (var usa ddof=1, igual que R)
    M10 = M9.groupby("estrato", as_index=False).agg(
        s2z=("t",   "var"),
        MI= ("t",   "count"),
        TT= ("TT",  "first"),
        Vcab=("Vcab", "sum"),
    )

    # Paso 3: varianza total
    M11 = pd.DataFrame([{
        "vr":   (M10["s2z"] * M10["MI"]).sum(),
        "TT":   M10["TT"].iloc[0],
        "Vcab": M10["Vcab"].sum(),
    }])
    return M11


def calcular_estadisticos_finales(
    varianza_data: pd.DataFrame,
    indica: str,
    tipo: str = "total"
) -> pd.DataFrame:
    df = varianza_data.copy()
    df["Vcab"] = np.where(-df["Vcab"] > df["vr"], 0, df["Vcab"])

    se = np.sqrt(df["vr"] + df["Vcab"])
    df[f"es{indica}"] = se
    df[f"li{indica}"] = df["TT"] - 1.96 * se
    df[f"ls{indica}"] = df["TT"] + 1.96 * se
    df[f"{'T' if tipo == 'total' else 'r'}{indica}"] = df["TT"]
    df[indica]        = se / df["TT"]
    return df


# ==============================================================================
# SECCIÓN 2: estimrazon.R — Estimación por razón con calibración
# ==============================================================================

def ESTIMRAZON(
    ENTRADA:  pd.DataFrame,
    VARX:     str,
    VARY:     str,
    VART:     str,
    VARESTR:  str,
    VARCLAS1: str,
    INDICA:   str,
    SALIDA:   str = None,
    VAUX:     str = "mpio"
) -> pd.DataFrame:
    # --------------------------------------------------------------------------
    # PASO 1: Preparar datos
    # --------------------------------------------------------------------------
    columnas_base      = ["SEGMENTO", "DIRECTORIO", "P6020", "P6040", "FEX", "FEX_P", "BLOQUE"]
    columnas_necesarias = [VARCLAS1, VARESTR, VAUX, VARX, VARY, VART] + columnas_base
    faltantes = [c for c in columnas_necesarias if c not in ENTRADA.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en ENTRADA: {', '.join(faltantes)}")

    m1 = pd.DataFrame({
        "clase":      ENTRADA[VARCLAS1].values,
        "estrato":    ENTRADA[VARESTR].values,
        "vaux_temp":  ENTRADA[VAUX].values,
        "segmento":   ENTRADA["SEGMENTO"].values,
        "DIRECTORIO": ENTRADA["DIRECTORIO"].values,
        "x":          ENTRADA[VARX].values,
        "y":          ENTRADA[VARY].values,
        "TOTI":       ENTRADA[VART].values,
        "P6020":      ENTRADA["P6020"].values,
        "P6040":      ENTRADA["P6040"].values,
        "FEX":        ENTRADA["FEX"].values,
        "FEX_P":      ENTRADA["FEX_P"].values,
        "BLOQUE":     ENTRADA["BLOQUE"].values,
    })
    m1["VK"]   = m1["FEX"] / m1["FEX_P"]
    m1["x"]    = m1["x"].fillna(0)
    m1["y"]    = m1["y"].fillna(0)
    m1["TOTI"] = m1["TOTI"].fillna(0)
    m1 = m1[m1["clase"].notna() & (m1["clase"].astype(str) != "")].reset_index(drop=True)

    m2 = crear_grupos_edad_sexo(m1)

    # --------------------------------------------------------------------------
    # PASO 2: Totales y razón global
    # --------------------------------------------------------------------------
    m3 = m2.copy()
    m3["ty"] = (m3["y"]    * m3["FEX"]).sum()
    m3["tx"] = (m3["x"]    * m3["FEX"]).sum()
    m3["TT"] = (m3["TOTI"] * m3["FEX"]).sum()

    M4 = m3.copy()
    M4["r"] = M4["ty"] / M4["tx"]
    M4["z"] = (M4["y"] - M4["r"] * M4["x"]) / M4["tx"]

    # --------------------------------------------------------------------------
    # PASO 3: IDs de bloques y agregación por hogar
    # --------------------------------------------------------------------------
    M5 = asignar_id_bloques(M4)
    M5["Z"] = M5["TOTI"]

    cols_grupos = ["E1S1", "E1S2", "E2S1", "E2S2", "E3S1", "E3S2", "E4S1", "E4S2"]
    grp_cols    = ["clase", "estrato", "vaux_temp", "segmento", "DIRECTORIO",
                   "FEX_P", "FEX", "VK", "TT", "ID_BLOQUE"]

    M6 = (
        M5.groupby(grp_cols, as_index=False)
        [["x", "y", "Z"] + cols_grupos]
        .sum()
        .sort_values("ID_BLOQUE")
        .reset_index(drop=True)
    )

    # --------------------------------------------------------------------------
    # PASO 4: Residuos calibrados
    # --------------------------------------------------------------------------
    M6["ez"] = calcular_residuos_calibrados(M6, z_var="Z")

    # --------------------------------------------------------------------------
    # PASO 5: Varianza total (sin desagregación)
    # --------------------------------------------------------------------------
    M11 = calcular_varianza_total(M6, "vaux_temp")
    m12 = calcular_estadisticos_finales(M11, INDICA, tipo="total")

    # --------------------------------------------------------------------------
    # PASO 6: Estimaciones desagregadas por clase
    # --------------------------------------------------------------------------
    t3 = m2.copy()
    t3["_yFEX"]    = t3["y"]    * t3["FEX"]
    t3["_xFEX"]    = t3["x"]    * t3["FEX"]
    t3["_TOTIFEX"] = t3["TOTI"] * t3["FEX"]
    t3["ty"] = t3.groupby("clase")["_yFEX"].transform("sum")
    t3["tx"] = t3.groupby("clase")["_xFEX"].transform("sum")
    t3["TT"] = t3.groupby("clase")["_TOTIFEX"].transform("sum")

    t4 = t3.copy()
    t4["r"] = t4["ty"] / t4["tx"]
    t4["z"] = (t4["y"] - t4["r"] * t4["x"]) / t4["tx"]

    T5 = asignar_id_bloques(t4)
    T5["Z"] = T5["TOTI"]

    T6 = (
        T5.groupby(grp_cols, as_index=False)
        [["x", "y", "Z"] + cols_grupos]
        .sum()
        .sort_values("ID_BLOQUE")
        .reset_index(drop=True)
    )

    T6["ez"] = calcular_residuos_calibrados(T6, z_var="Z")

    T6["_t_term"]    = T6["ez"] * T6["FEX"]
    T6["_vcab_term"] = (T6["ez"] ** 2) * T6["VK"] * (T6["VK"] - 1) * T6["FEX_P"]

    T9 = T6.groupby(["clase", "estrato", "vaux_temp", "segmento"], as_index=False).agg(
        t    =("_t_term",    "sum"),
        TT   =("TT",         "first"),
        Vcab =("_vcab_term", "sum"),
    )

    T10 = T9.groupby(["clase", "estrato"], as_index=False).agg(
        s2z =("t",    "var"),
        MI  =("t",    "count"),
        TT  =("TT",   "first"),
        Vcab=("Vcab", "sum"),
    )

    T10["_s2z_MI"] = T10["s2z"] * T10["MI"]
    T11 = T10.groupby("clase", as_index=False).agg(
        vr  =("_s2z_MI", "sum"),
        TT  =("TT",      "first"),
        Vcab=("Vcab",    "sum"),
    )

    t12 = calcular_estadisticos_finales(T11, INDICA, tipo="total")

    # --------------------------------------------------------------------------
    # PASO 7: Combinar resultados
    # --------------------------------------------------------------------------
    m12_out        = m12.copy()
    m12_out["clase"] = np.nan

    salida = pd.concat([m12_out, t12], ignore_index=True)
    salida = salida[["clase", f"T{INDICA}", f"es{INDICA}", f"li{INDICA}", f"ls{INDICA}", INDICA]]
    return salida


# ==============================================================================
# SECCIÓN 3: masclases.R — Estimaciones con múltiples clasificaciones
# ==============================================================================

def MASCLASEST(
    base:   pd.DataFrame,
    clase1: str,
    clase2: str,
    vart:   str,
    varx:   str,
    vary:   str,
    salida: str,
    indica: str,
    vaux:   str = "mpio"
) -> pd.DataFrame:
    """
    Estimación de totales con múltiples clasificaciones.

    Parámetros
    ----------
    base   : DataFrame de entrada
    clase1 : Variable de clasificación principal
    clase2 : Variable de clasificación secundaria
    vart   : Variable total (universo)
    varx   : Variable X (numerador)
    vary   : Variable Y (denominador / variable de interés)
    salida : Nombre del cuadro (se incluye en los resultados)
    indica : Nombre del indicador para columnas de salida
    vaux   : Variable auxiliar geográfica (por defecto "mpio")
    """
    valores_clase2 = base[clase2].dropna().unique()

    # Estimación global: TEMP = 1 donde clase2 no es NaN
    BASE         = base.copy()
    BASE["TEMP"] = np.where(BASE[clase2].notna(), 1, np.nan)

    print(f"Procesando estimacion global para {indica}...")
    vvv = ESTIMRAZON(
        ENTRADA=BASE, VARX=varx, VARY=vary, VART="TEMP",
        VARESTR="ESTRATO", VARCLAS1=clase1, INDICA=indica, VAUX=vaux,
    )
    vvv["clase2"] = 0
    resultado = vvv.copy()

    # Estimaciones por cada valor de clase2
    for c2_val in valores_clase2:
        print(f"  -> subgrupo {clase2} = {c2_val}")
        BASE_f = base.copy()
        filtro = (BASE_f[clase2].notna()) & (BASE_f[clase2] == c2_val)

        BASE_f["filtro"]    = filtro.astype(int)
        BASE_f["varx_filt"] = BASE_f[varx] * BASE_f["filtro"]
        BASE_f["vary_filt"] = BASE_f[vary]  * BASE_f["filtro"]
        BASE_f["vart_filt"] = BASE_f[vart]  * BASE_f["filtro"]

        vvv_c2 = ESTIMRAZON(
            ENTRADA=BASE_f, VARX="varx_filt", VARY="vary_filt", VART="vart_filt",
            VARESTR="ESTRATO", VARCLAS1=clase1, INDICA=indica, VAUX=vaux,
        )
        vvv_c2["clase2"] = c2_val
        resultado = pd.concat([resultado, vvv_c2], ignore_index=True)

    resultado["cuadro"] = salida
    return resultado
