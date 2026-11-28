"""
Metricas, figuras e informes del experimento del Capitulo 4 (Portezuelo).

Solo depende de numpy, pandas, matplotlib y Pillow: no necesita osmnx ni
geopandas, de modo que se puede reutilizar para rehacer figuras a partir de
los resultados guardados (resultados/datos/*.pkl).

Convencion de ids de la red expandida (igual que evacnx):
    nodo (i, t)  ->  id = 1 + i + |N| * t ;  0 = super-fuente ; max id = super-sumidero
"""
from __future__ import annotations

import base64
import html
import io
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

PASO_MIN = 4  # minutos por paso de la red expandida

COLORES = {
    "oracle": "#0B4F8A",
    "recurso": "#17A078",
    "ciego": "#C0501F",
    "plan": "#7A7A7A",
    "A0": "#7A7A7A",
    "A1": "#C0501F",
    "B0": "#5B8DB8",
    "B1": "#0B4F8A",
}
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "legend.fontsize": 9.5, "figure.dpi": 110, "savefig.dpi": 200,
    "axes.spines.top": False, "axes.spines.right": False,
})


# ---------------------------------------------------------------- utilidades
def _split(node, n_orig):
    """id de la red expandida -> (t, nodo original); None si es super-nodo."""
    try:
        k = int(node) - 1
    except (TypeError, ValueError):
        return None, None
    if k < 0:
        return None, None
    return k // n_orig, k % n_orig


def _sink(flow):
    ks = [k for k in flow.keys() if isinstance(k, (int, np.integer))]
    return max(ks) if ks else None


def fmt_int(x):
    """18000 -> '18.000' (separador de miles en espanol)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:,.0f}".replace(",", ".")


# ---------------------------------------------------------------- métricas de flujo
def arribos_plan(flow, n_orig, dest, t_min=None, t_max=None):
    """Arribos planificados al refugio por paso: {t: flujo} (variable y_{d,t})."""
    arr = defaultdict(float)
    if not flow:
        return {}
    sink = _sink(flow)
    for u, nbrs in flow.items():
        if u in (0, sink):
            continue
        t_u, o_u = _split(u, n_orig)
        for v, f in nbrs.items():
            if not f or f <= 0 or v == sink:
                continue
            t_v, o_v = _split(v, n_orig)
            if o_v in dest and o_u is not None and o_u != o_v:
                if (t_min is None or t_v >= t_min) and (t_max is None or t_v < t_max):
                    arr[int(t_v)] += float(f)
    return dict(arr)


def llegados_hasta(arribos, t_star):
    """Vehiculos que llegaron al refugio en pasos t <= t* (perfil del plan bajo el escenario real)."""
    return float(sum(v for t, v in (arribos or {}).items()
                     if isinstance(t, (int, np.integer)) and t <= t_star))


def chequeo_consistencia(res, pop):
    """Lista de advertencias si alguna variante viola M_ciego <= M_recurso <= M_oracle <= pop."""
    avisos = []
    for k, r in res.items():
        mc, mr, mo = r["M_ciego"], r["M_recurso"], r["M_oracle"]
        if mr > pop + 1 or mo > pop + 1:
            avisos.append(f"{k}: M_recurso={mr:.0f} o M_oracle={mo:.0f} supera la demanda {pop}")
        if mr > mo + 1:
            avisos.append(f"{k}: M_recurso={mr:.0f} > M_oracle={mo:.0f}")
        if mc > mr + 1:
            avisos.append(f"{k}: M_ciego={mc:.0f} > M_recurso={mr:.0f}")
    return avisos


def arribos_recurso_real(res, n_orig, dest):
    """Politica de recurso ejecutada: plan nominal bajo el escenario real antes de t*,
    plan replanificado (sobre la red real) desde t*."""
    t_star = res["t_star"]
    pre = {t: v for t, v in (res.get("arribos_ciego_real") or {}).items()
           if isinstance(t, (int, np.integer)) and t <= t_star}
    post = arribos_plan(res.get("flow_recurso_part"), n_orig, dest, t_min=t_star)
    out = defaultdict(float)
    for d in (pre, post):
        for t, v in d.items():
            out[int(t)] += v
    return dict(out)


def uso_arcos(flow, n_orig, dest=None):
    """Volumen sobre arcos de movimiento (M_Sigma) y de espera (W_Sigma).

    Las esperas en los nodos refugio (dest) no se cuentan: en la formulacion el arribo
    y_{d,t} absorbe el flujo al llegar. Sin Fase 2 la red conecta el refugio al
    super-sumidero solo en la ultima capa, por lo que el plan "espera" en el refugio
    hasta T-1; esas esperas son un artefacto de construccion y no del calendario."""
    dest = set(dest or [])
    mov = esp = 0.0
    if not flow:
        return {"M_Sigma": 0.0, "W_Sigma": 0.0}
    sink = _sink(flow)
    for u, nbrs in flow.items():
        if u in (0, sink):
            continue
        t_u, o_u = _split(u, n_orig)
        for v, f in nbrs.items():
            if not f or f <= 0 or v in (0, sink):
                continue
            t_v, o_v = _split(v, n_orig)
            if o_u is None or o_v is None:
                continue
            if o_u == o_v:
                if o_u not in dest:
                    esp += f
            else:
                mov += f
    return {"M_Sigma": mov, "W_Sigma": esp}


def salidas_por_origen(flow, n_orig, sources):
    """Salidas desde cada origen por paso: {origen: {t: flujo}}."""
    out = {s: defaultdict(float) for s in sources}
    if not flow:
        return {s: {} for s in sources}
    sink = _sink(flow)
    for u, nbrs in flow.items():
        if u in (0, sink):
            continue
        t_u, o_u = _split(u, n_orig)
        if o_u not in out:
            continue
        for v, f in nbrs.items():
            if not f or f <= 0 or v in (0, sink):
                continue
            t_v, o_v = _split(v, n_orig)
            if o_v is not None and o_v != o_u:
                out[o_u][int(t_u)] += float(f)
    return {s: dict(d) for s, d in out.items()}


def prontitud(arr, t_cambio):
    """Indicadores de prontitud de una curva de arribos {t: flujo}."""
    arr = {int(t): v for t, v in arr.items() if isinstance(t, (int, np.integer)) and v > 1e-9}
    tot = sum(arr.values())
    if tot <= 0:
        return {"total": 0.0, "primer_arribo": None, "ultimo_arribo": None, "t50": None,
                "t90": None, "promedio_min": None, "a_salvo_al_cambio": 0.0,
                "pct_a_salvo_al_cambio": 0.0, "T_Sigma": 0.0}
    ts = sorted(arr)
    cum, t50, t90 = 0.0, None, None
    for t in ts:
        cum += arr[t]
        if t50 is None and cum >= 0.5 * tot - 1e-6:
            t50 = t
        if t90 is None and cum >= 0.9 * tot - 1e-6:
            t90 = t
    tsig = sum(t * v for t, v in arr.items())
    salvo = sum(v for t, v in arr.items() if t <= t_cambio)
    return {"total": tot, "primer_arribo": ts[0], "ultimo_arribo": ts[-1], "t50": t50,
            "t90": t90, "promedio_min": PASO_MIN * tsig / tot,
            "a_salvo_al_cambio": salvo, "pct_a_salvo_al_cambio": 100 * salvo / tot,
            "T_Sigma": tsig}


def serie(arr, T):
    return np.array([arr.get(t, 0.0) for t in range(T + 1)])


# ---------------------------------------------------------------- tablas
def tabla_principal(vars_info, res, extra):
    """Una columna por variante, una fila por métrica (formato de la Tabla 4.1)."""
    filas = [
        ("M*_oracle", "M_oracle"), ("M*_recurso", "M_recurso"), ("M*_ciego", "M_ciego"),
        ("M nominal sobre nominal", "M_nominal_on_nominal"),
        ("Recurso: llegados hasta t* (plan original)", "_pre"),
        ("Recurso: llegados tras replanificar en t*", "_post"),
        ("Delta_R = recurso - ciego", "_dR"), ("Delta_U = oracle - recurso", "_dU"),
        ("Varados en ruta (ciego)", "M_ciego_stranded"),
        ("Bloqueados en origen (ciego)", "M_ciego_origin_blocked"),
        ("T oracle (pasos)", "T_oracle"), ("T nominal (pasos)", "T_nominal"),
        ("t* (pasos)", "t_star"),
    ]
    data = {}
    for k, info in vars_info.items():
        if k not in res:
            continue
        r = res[k]
        col = []
        for _, key in filas:
            if key == "_dR":
                col.append(r["M_recurso"] - r["M_ciego"])
            elif key == "_dU":
                col.append(r["M_oracle"] - r["M_recurso"])
            elif key in ("_pre", "_post"):
                pre = llegados_hasta(r.get("arribos_ciego_real"), r["t_star"])
                col.append(pre if key == "_pre" else r["M_recurso"] - pre)
            else:
                col.append(r.get(key))
        e = extra.get(k, {})
        data[info["etiqueta"]] = col + [
            e.get("ciego", {}).get("a_salvo_al_cambio"),
            e.get("ciego", {}).get("pct_a_salvo_al_cambio"),
            e.get("plan", {}).get("t50"), e.get("plan", {}).get("t90"),
            e.get("plan", {}).get("promedio_min"), e.get("plan", {}).get("ultimo_arribo"),
            e.get("uso", {}).get("M_Sigma"), e.get("uso", {}).get("W_Sigma"),
            e.get("tiempo_s"),
        ]
    idx = [f for f, _ in filas] + [
        "Ciego: a salvo al cambio de viento", "Ciego: % a salvo al cambio",
        "Plan: t50 (paso)", "Plan: t90 (paso)", "Plan: arribo promedio (min)",
        "Plan: último arribo (paso)", "Plan: M_Sigma (veh x tramo)",
        "Plan: W_Sigma (veh x paso de espera)", "Tiempo de computo (s)",
    ]
    return pd.DataFrame(data, index=idx)


def df_a_texto(df):
    def f(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "-"
        if isinstance(x, (int, np.integer)):
            return fmt_int(x)
        if isinstance(x, (float, np.floating)):
            return fmt_int(x) if abs(x - round(x)) < 1e-6 or abs(x) >= 100 else f"{x:.1f}".replace(".", ",")
        return str(x)
    return df.apply(lambda c: c.map(f))


# ---------------------------------------------------------------- figuras
def fig_horizonte(hist_nom, T_tope, T_min, salida, hist_real=None, T_real=None):
    """M*(T) segun el horizonte T bajo el pronostico, con el T que elige cada regla."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    if hist_nom:
        T, M = zip(*hist_nom)
        ax.plot(T, np.array(M) / 1000, "-", color=COLORES["oracle"], lw=2.2, label="Pronóstico")
        d = dict(hist_nom)
        for tt, etq, c, dy in ((T_tope, "Horizonte tope", COLORES["A0"], -26), (T_min, "Horizonte mínimo", COLORES["A1"], -26)):
            if tt in d:
                ax.plot([tt], [d[tt] / 1000], "o", ms=9, color=c, zorder=5)
                ax.annotate(f"{etq}: T = {tt} ({4*tt} min)", (tt, d[tt] / 1000), textcoords="offset points",
                            xytext=(-170 if tt > 60 else 8, dy), fontsize=10, color=c, weight="bold")
    if hist_real:
        T, M = zip(*hist_real)
        ax.plot(T, np.array(M) / 1000, ":", color=COLORES["ciego"], lw=2, label="Escenario real (oracle)")
    ax.set_xlabel("Horizonte T (pasos de 4 min)")
    ax.set_ylabel("Flujo máximo M*(T) (miles de vehículos)")
    ax.set_title("Expansión iterativa del horizonte en la Fase 1")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(salida, bbox_inches="tight")
    return fig


def fig_arribos(etiqueta, arr_plan, arr_ciego, arr_rec, arr_or, t_star, t_cambio, salida, pop=None):
    """Figura tipo 4.2/4.3: arribos por paso (arriba) y acumulado (abajo)."""
    T = max([max(d) if d else 0 for d in (arr_plan, arr_ciego, arr_rec, arr_or)] + [t_star]) + 2
    x = np.arange(T + 1)
    yP, yC, yR, yO = (serie(d, T) for d in (arr_plan, arr_ciego, arr_rec, arr_or))
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    w = 0.27
    axs[0].bar(x - w, yC, w, color=COLORES["ciego"], label="Ciego (ejecutado bajo el escenario real)")
    axs[0].bar(x, yR, w, color=COLORES["recurso"], label="Recurso (replanifica en t*)")
    axs[0].bar(x + w, yO, w, color=COLORES["oracle"], label="Oracle (información perfecta)")
    axs[0].step(x, yP, where="mid", color=COLORES["plan"], ls="--", lw=1.2, label="Plan del pronóstico")
    axs[0].set_ylabel("Arribos al refugio por paso")
    axs[0].set_title(f"{etiqueta}: arribos al refugio", pad=16)
    # Las lineas se dibujan entre pasos: lo que llega en t <= t_cambio llega antes de que el
    # fuego real se separe del pronostico; lo que llega en t <= t* ya estaba decidido antes
    # de replanificar (la red parcial parte en la capa t*).
    for ax in axs:
        ax.axvline(t_cambio + 0.5, color="#B03A2E", ls=":", lw=1.3)
        ax.axvline(t_star + 0.5, color="#555", ls="-.", lw=1.0)
        ax.grid(alpha=0.3)
    tr = axs[0].get_xaxis_transform()
    axs[0].text(t_cambio + 0.5, 1.01, "cambio de viento ", color="#B03A2E", fontsize=8, ha="right", transform=tr)
    axs[0].text(t_star + 0.5, 1.01, " t*", color="#555", fontsize=8, ha="left", transform=tr)
    # espacio libre sobre las barras para que la leyenda no tape datos
    ymax = max([y.max() for y in (yP, yC, yR, yO)] + [1.0])
    axs[0].set_ylim(0, ymax * 1.45)
    # la leyenda va al lado del grafico que no cruzan las lineas verticales
    lineas = (t_cambio + 0.5, t_star + 0.5)
    izq = sum(1 for v in lineas if v < T / 2)
    lado = "upper left" if izq < len(lineas) - izq else "upper right"
    axs[0].legend(loc=lado, fontsize=8, ncol=2, framealpha=1)
    for y, c, lab, ls in ((yC, COLORES["ciego"], "Ciego", "-"), (yR, COLORES["recurso"], "Recurso", "--"),
                          (yO, COLORES["oracle"], "Oracle", "-"), (yP, COLORES["plan"], "Plan del pronóstico", ":")):
        axs[1].plot(x, np.cumsum(y), ls, color=c, lw=2, label=lab)
    if pop:
        axs[1].axhline(pop, color="#999", ls="--", lw=1)
    axs[1].set_ylabel("Acumulado en el refugio")
    axs[1].set_xlabel("Paso t (cada paso = 4 min)")
    from matplotlib.ticker import MaxNLocator
    axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axs[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(salida, bbox_inches="tight")
    return fig


def fig_comparacion_acumulada(curvas, t_cambio, salida, titulo):
    """curvas: {etiqueta: (dict arribos, color, estilo)} ejecutadas bajo el escenario real."""
    T = max([max(v[0]) if v[0] else 0 for v in curvas.values()] + [t_cambio]) + 2
    x = np.arange(T + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    for etq, v in curvas.items():
        d, c, ls = v[0], v[1], v[2]
        lw = v[3] if len(v) > 3 else 2.4
        al = v[4] if len(v) > 4 else 1.0
        ax.plot(x * PASO_MIN, np.cumsum(serie(d, T)) / 1000, ls, color=c, lw=lw, alpha=al, label=etq)
    ax.axvline(t_cambio * PASO_MIN, color="#B03A2E", ls=":", lw=1.3)
    ax.text(t_cambio * PASO_MIN, 1.01, "cambio de viento", color="#B03A2E", fontsize=9, ha="center",
            transform=ax.get_xaxis_transform())
    ax.set_xlabel("Minutos desde el inicio")
    ax.set_ylabel("Vehículos en el refugio (miles)")
    ax.set_title(titulo, pad=16)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(salida, bbox_inches="tight")
    return fig


def fig_barras(vars_info, res, salida):
    keys = [k for k in vars_info if k in res]
    x = np.arange(len(keys))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (m, c, lab) in enumerate((("M_ciego", COLORES["ciego"], "Ciego"),
                                     ("M_recurso", COLORES["recurso"], "Recurso"),
                                     ("M_oracle", COLORES["oracle"], "Oracle"))):
        vals = [res[k][m] / 1000 for k in keys]
        b = ax.bar(x + (i - 1) * w, vals, w, color=c, label=lab)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.2, f"{v:.1f}".replace(".", ","),
                    ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([vars_info[k]["etiqueta"] for k in keys], fontsize=9)
    ax.set_ylabel("Vehículos que llegan al refugio (miles)")
    ax.set_title("Vehículos que llegan al refugio bajo el escenario real")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(salida, bbox_inches="tight")
    return fig


def fig_salidas(salidas, etiqueta, T, salida):
    """Mapa de calor: salidas por origen (filas) y paso (columnas)."""
    orig = sorted(salidas)
    M = np.array([[salidas[o].get(t, 0.0) for t in range(T + 1)] for o in orig])
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(orig) + 1.6))
    im = ax.imshow(M, aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_yticks(range(len(orig)))
    ax.set_yticklabels([f"Origen {o}" for o in orig])
    ax.set_xlabel("Paso t de salida (cada paso = 4 min)")
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(f"{etiqueta}: salidas desde cada origen")
    fig.colorbar(im, ax=ax, label="Vehículos que salen")
    fig.tight_layout()
    fig.savefig(salida, bbox_inches="tight")
    return fig


def fig_divergencia(div_df, t_cambio, salida):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(div_df["t"], div_df["nominal"], "-", color=COLORES["plan"], lw=2, label="Pronóstico")
    ax.plot(div_df["t"], div_df["real"], "-", color=COLORES["ciego"], lw=2, label="Escenario real")
    ax.axvline(t_cambio, color="#B03A2E", ls=":")
    ax.set_xlabel("Paso del simulador")
    ax.set_ylabel("Celdas quemadas")
    ax.set_title("Celdas quemadas: pronóstico vs escenario real")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(salida, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------- informes
def _img64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def informe_html(salida, titulo, secciones, enlace_animaciones=None):
    """secciones: lista de (titulo, contenido) con contenido = str (texto), DataFrame,
    o ruta a imagen .png; tambien listas de esos elementos."""
    css = """body{font-family:Calibri,Arial,sans-serif;max-width:1150px;margin:30px auto;color:#1e1e1e}
    h1{color:#0B4F8A}h2{color:#0B4F8A;border-bottom:2px solid #EDF2F8;padding-bottom:4px;margin-top:36px}
    table{border-collapse:collapse;font-size:13px;margin:10px 0}th,td{border:1px solid #D5DEE8;padding:4px 8px;text-align:right}
    th{background:#0B4F8A;color:#fff}td:first-child,th:first-child{text-align:left}img{max-width:100%;margin:10px 0}
    p{line-height:1.45}.nota{color:#6B7785;font-size:13px}"""
    partes = [f"<html><head><meta charset='utf-8'><title>{html.escape(titulo)}</title><style>{css}</style></head><body>",
              f"<h1>{html.escape(titulo)}</h1>"]
    if enlace_animaciones:
        partes.append(f"<p>Animaciones: <a href='{enlace_animaciones}'>{html.escape(enlace_animaciones)}</a></p>")

    def bloque(c):
        if isinstance(c, pd.DataFrame):
            return df_a_texto(c).to_html(escape=True)
        if isinstance(c, str) and c.lower().endswith(".png") and os.path.exists(c):
            return f"<img src='data:image/png;base64,{_img64(c)}'/>"
        if isinstance(c, (list, tuple)):
            return "".join(bloque(x) for x in c)
        return f"<p>{html.escape(str(c))}</p>"

    for t, c in secciones:
        partes.append(f"<h2>{html.escape(t)}</h2>{bloque(c)}")
    partes.append("</body></html>")
    with open(salida, "w", encoding="utf-8") as f:
        f.write("\n".join(partes))
    return salida


def _pagina_texto(pdf, titulo, lineas):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.06, 0.92, titulo, fontsize=20, color="#0B4F8A", weight="bold")
    y = 0.84
    for ln in lineas:
        fig.text(0.06, y, ln, fontsize=11, wrap=True)
        y -= 0.035
    pdf.savefig(fig)
    plt.close(fig)


def _pagina_tabla(pdf, titulo, df):
    t = df_a_texto(df)
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.94, titulo, fontsize=15, color="#0B4F8A", weight="bold")
    ax = fig.add_axes([0.03, 0.03, 0.94, 0.86])
    ax.axis("off")
    idx = [" / ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in t.index]
    celdas = [[a] + list(b) for a, b in zip(idx, t.values.tolist())]
    cols = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in t.columns]
    ancho0 = 0.30
    resto = (1 - ancho0) / max(1, len(cols))
    tab = ax.table(cellText=celdas, colLabels=["Métrica"] + cols, loc="upper center", cellLoc="right",
                   colWidths=[ancho0] + [resto] * len(cols))
    for (r, c), cell in tab.get_celld().items():
        if c == 0:
            cell.set_text_props(ha="left")
    tab.auto_set_font_size(False)
    tab.set_fontsize(8 if len(t.columns) > 4 else 9)
    tab.scale(1, 1.25)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#D5DEE8")
        if r == 0:
            cell.set_facecolor("#0B4F8A")
            cell.get_text().set_color("white")
    pdf.savefig(fig)
    plt.close(fig)


def _pagina_imagen(pdf, titulo, path):
    from PIL import Image
    img = Image.open(path)
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.95, titulo, fontsize=13, color="#0B4F8A", weight="bold")
    ax = fig.add_axes([0.03, 0.03, 0.94, 0.88])
    ax.imshow(img)
    ax.axis("off")
    pdf.savefig(fig)
    plt.close(fig)


def informe_pdf(salida, titulo, secciones):
    """Mismo contenido que el HTML pero estático: texto, tablas e imagenes (cuadros de las animaciones)."""
    with PdfPages(salida) as pdf:
        for t, c in secciones:
            items = c if isinstance(c, (list, tuple)) else [c]
            textos = [x for x in items if isinstance(x, str) and not x.lower().endswith(".png")]
            if textos:
                lineas = []
                for x in textos:
                    for par in str(x).split("\n"):
                        while len(par) > 120:
                            corte = par.rfind(" ", 0, 120)
                            corte = corte if corte > 0 else 120
                            lineas.append(par[:corte])
                            par = par[corte:].lstrip()
                        lineas.append(par)
                for i in range(0, len(lineas), 20):
                    _pagina_texto(pdf, t if i == 0 else f"{t} (cont.)", lineas[i:i + 20])
            for x in items:
                if isinstance(x, pd.DataFrame):
                    _pagina_tabla(pdf, t, x)
                elif isinstance(x, str) and x.lower().endswith(".png") and os.path.exists(x):
                    _pagina_imagen(pdf, f"{t}: {os.path.basename(x)}", x)
    return salida


def guardar_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=conv)
