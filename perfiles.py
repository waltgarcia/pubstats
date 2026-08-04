# -*- coding: utf-8 -*-
"""
perfiles.py — Motores de análisis estadístico para publicaciones.
3 perfiles: basico, avanzado, super_avanzado.
Cada perfil devuelve dicts con tablas (DataFrames), texto de interpretación
y rutas/figuras, listos para renderizar en Streamlit.
"""
import io
import warnings
from dataclasses import dataclass, field
from typing import List, Dict, Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Utilidades comunes
# ---------------------------------------------------------------------------

def _cols(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Clasifica columnas en numéricas y categóricas."""
    num = df.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in df.columns if c not in num]
    return {"num": num, "cat": cat}


def _normalidad(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    from scipy import stats
    x = df[col].dropna()
    if len(x) < 3:
        return {"test": "n < 3", "stat": np.nan, "p": np.nan, "normal": None}
    stat, p = stats.shapiro(x)
    return {"test": "Shapiro-Wilk", "stat": float(stat), "p": float(p),
            "normal": bool(p > 0.05)}


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def _eta_sq(f: float, df1: int, df2: int) -> float:
    return float(f * df1 / (f * df1 + df2))


def _fmt_p(p: float) -> str:
    if p is None or np.isnan(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


# ---------------------------------------------------------------------------
# PERFIL 1 — BÁSICO (descriptivo)
# ---------------------------------------------------------------------------

@dataclass
class AnalisisBasico:
    df: pd.DataFrame

    def ejecutar(self) -> Dict[str, Any]:
        res: Dict[str, Any] = {}
        cols = _cols(self.df)

        # 1. Descriptivos de numéricas + IC95% de la media
        from scipy import stats as _st
        num = self.df[cols["num"]].describe().T
        num["missing"] = self.df[cols["num"]].isna().sum()
        num["skew"] = self.df[cols["num"]].skew()
        ic_lo, ic_hi = [], []
        for c in cols["num"]:
            x = self.df[c].dropna()
            if len(x) >= 2:
                se = _st.sem(x)
                lo, hi = _st.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=se)
                ic_lo.append(round(lo, 3)); ic_hi.append(round(hi, 3))
            else:
                ic_lo.append(None); ic_hi.append(None)
        num["IC95_lo"] = ic_lo
        num["IC95_hi"] = ic_hi
        res["descriptivos"] = num

        # 2. Frecuencias de categóricas
        freqs = {}
        for c in cols["cat"]:
            freqs[c] = self.df[c].fillna("NA").value_counts().to_frame("n")
            freqs[c]["%"] = (freqs[c]["n"] / freqs[c]["n"].sum() * 100).round(1)
        res["frecuencias"] = freqs

        # 3. Normalidad (Shapiro-Wilk)
        norm = {}
        for c in cols["num"]:
            norm[c] = _normalidad(self.df, c)
        res["normalidad"] = norm

        # 4. Matriz de correlación de Pearson
        if len(cols["num"]) >= 2:
            res["corr_pearson"] = self.df[cols["num"]].corr(method="pearson")
        else:
            res["corr_pearson"] = None

        res["cols"] = cols
        res["perfil"] = "basico"
        return res


# ---------------------------------------------------------------------------
# PERFIL 2 — AVANZADO (inferencial)
# ---------------------------------------------------------------------------

@dataclass
class AnalisisAvanzado:
    df: pd.DataFrame
    basico: Dict[str, Any]

    def ejecutar(self) -> Dict[str, Any]:
        from scipy import stats
        res = dict(self.basico)
        cols = self.basico["cols"]
        pruebas: List[Dict[str, Any]] = []

        # --- Comparación de 2 grupos (numérica ~ binaria) ---
        for cat in cols["cat"]:
            levels = self.df[cat].dropna().unique()
            if len(levels) == 2:
                g1 = self.df[self.df[cat] == levels[0]]
                g2 = self.df[self.df[cat] == levels[1]]
                for num in cols["num"]:
                    a = g1[num].dropna().values
                    b = g2[num].dropna().values
                    if len(a) < 3 or len(b) < 3:
                        continue
                    na = _normalidad(g1, num)["normal"]
                    nb = _normalidad(g2, num)["normal"]
                    if na and nb:
                        t, p = stats.ttest_ind(a, b, equal_var=False)
                        metodo = "t de Student (Welch)"
                    else:
                        t, p = stats.mannwhitneyu(a, b, alternative="two-sided")
                        metodo = "Mann-Whitney U"
                    pruebas.append({
                        "variable": num, "grupo": cat,
                        "nivel_1": str(levels[0]), "nivel_2": str(levels[1]),
                        "media_1": round(float(a.mean()), 2),
                        "media_2": round(float(b.mean()), 2),
                        "test": metodo, "stat": round(float(t), 3),
                        "p": _fmt_p(float(p)), "p_raw": float(p),
                        "d_cohen": round(_cohen_d(a, b), 3),
                    })

        # --- ANOVA de 1 vía (numérica ~ categórica multi-nivel) ---
        for cat in cols["cat"]:
            levels = self.df[cat].dropna().unique()
            if len(levels) >= 3:
                for num in cols["num"]:
                    groups = [self.df[self.df[cat] == lv][num].dropna().values
                              for lv in levels if len(self.df[self.df[cat] == lv][num].dropna()) >= 2]
                    if len(groups) < 3:
                        continue
                    f, p = stats.f_oneway(*groups)
                    pruebas.append({
                        "variable": num, "grupo": cat,
                        "nivel_1": f"{len(levels)} niveles", "nivel_2": "—",
                        "media_1": "—", "media_2": "—",
                        "test": "ANOVA 1 vía", "stat": round(float(f), 3),
                        "p": _fmt_p(float(p)), "p_raw": float(p),
                        "eta2": round(_eta_sq(float(f), len(groups) - 1,
                                              sum(len(g) for g in groups) - len(groups)), 3),
                    })

        # --- Chi-cuadrado (categórica ~ categórica) ---
        cats = cols["cat"]
        for i in range(len(cats)):
            for j in range(i + 1, len(cats)):
                ct = pd.crosstab(self.df[cats[i]], self.df[cats[j]])
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                try:
                    chi2, p, dof, _ = stats.chi2_contingency(ct)
                    # Fisher exacto para tablas 2x2 con celdas pequeñas
                    if ct.shape == (2, 2) and (ct < 5).any().any():
                        try:
                            _, p_fisher = stats.fisher_exact(ct.values)
                            pruebas.append({
                                "variable": f"{cats[i]} vs {cats[j]}", "grupo": "—",
                                "nivel_1": "—", "nivel_2": "—",
                                "media_1": "—", "media_2": "—",
                                "test": "Fisher exacto", "stat": None,
                                "p": _fmt_p(float(p_fisher)), "p_raw": float(p_fisher),
                                "d_cohen": None,
                            })
                            continue
                        except Exception:
                            pass
                    pruebas.append({
                        "variable": f"{cats[i]} vs {cats[j]}", "grupo": "—",
                        "nivel_1": "—", "nivel_2": "—",
                        "media_1": "—", "media_2": "—",
                        "test": "Chi-cuadrado", "stat": round(float(chi2), 3),
                        "p": _fmt_p(float(p)), "p_raw": float(p), "d_cohen": None,
                    })
                except Exception:
                    continue

        res["pruebas"] = pd.DataFrame(pruebas) if pruebas else None

        # --- Correlación de Spearman ---
        if len(cols["num"]) >= 2:
            res["corr_spearman"] = self.df[cols["num"]].corr(method="spearman")

        # --- Regresión lineal múltiple (todas las numéricas) ---
        res["regresion"] = self._regresion_lineal()

        res["perfil"] = "avanzado"
        return res

    def _regresion_lineal(self):
        import statsmodels.api as sm
        cols = self.basico["cols"]
        if len(cols["num"]) < 2:
            return None
        # variable dependiente = la que tenga más varianza (heurística simple)
        var = self.df[cols["num"]].var()
        target = var.idxmax()
        preds = [c for c in cols["num"] if c != target]
        d = self.df[[target] + preds].dropna()
        if len(d) < 10:
            return None
        X = sm.add_constant(d[preds])
        try:
            model = sm.OLS(d[target], X).fit()
            tabla = pd.DataFrame({
                "coef": model.params.round(4),
                "SE": model.bse.round(4),
                "t": model.tvalues.round(3),
                "p": model.pvalues.map(_fmt_p),
                "IC95_lo": model.conf_int()[0].round(3),
                "IC95_hi": model.conf_int()[1].round(3),
            })
            return {
                "target": target, "predictores": preds,
                "r2": round(float(model.rsquared), 4),
                "r2_adj": round(float(model.rsquared_adj), 4),
                "n": int(model.nobs),
                "f_p": _fmt_p(float(model.f_pvalue)),
                "tabla": tabla,
            }
        except Exception:
            return None


# ---------------------------------------------------------------------------
# PERFIL 3 — SÚPER AVANZADO (modelos)
# ---------------------------------------------------------------------------

@dataclass
class AnalisisSuperAvanzado:
    df: pd.DataFrame
    avanzado: Dict[str, Any]

    def ejecutar(self) -> Dict[str, Any]:
        res = dict(self.avanzado)
        cols = self.avanzado["cols"]
        modelos: Dict[str, Any] = {}

        # --- Regresión logística (outcome binario categórico) ---
        modelos["logistica"] = self._logistica(cols)

        # --- Modelo de Cox (supervivencia ajustada) ---
        modelos["cox"] = self._cox(cols)

        # --- Análisis de supervivencia (si hay columnas tipo tiempo+evento) ---
        modelos["supervivencia"] = self._supervivencia(cols)

        # --- Meta-análisis de diferencia de medias entre 2 grupos ---
        modelos["meta"] = self._meta(cols)

        # --- PCA si hay >= 3 numéricas ---
        if len(cols["num"]) >= 3:
            modelos["pca"] = self._pca(cols)

        # --- Clustering K-means ---
        if len(cols["num"]) >= 2:
            modelos["clusters"] = self._kmeans(cols)

        res["modelos"] = modelos
        res["perfil"] = "super_avanzado"
        return res

    def _logistica(self, cols):
        import statsmodels.api as sm
        outcomes = []
        for c in cols["cat"]:
            lv = self.df[c].dropna().unique()
            if len(lv) == 2 and self.df[c].nunique(dropna=True) == 2:
                outcomes.append(c)
        if not outcomes or len(cols["num"]) < 2:
            return None
        # elegir el outcome binario con menor desbalance
        out = min(outcomes, key=lambda c: min(self.df[c].value_counts()))
        y = (self.df[out] == self.df[out].value_counts().index[1]).astype(int)
        preds = [c for c in cols["num"] if c != out]
        d = self.df[preds].copy()
        d["_y"] = y
        d = d.dropna()
        if d["_y"].nunique() < 2 or len(d) < 10:
            return None
        X = sm.add_constant(d[preds])
        try:
            model = sm.Logit(d["_y"], X).fit(disp=0)
            params = model.params
            conf = model.conf_int()
            tabla = pd.DataFrame({
                "OR": np.exp(params).round(3),
                "IC95_lo": np.exp(conf[0]).round(3),
                "IC95_hi": np.exp(conf[1]).round(3),
                "p": model.pvalues.map(_fmt_p),
            })
            # AUC
            try:
                from sklearn.metrics import roc_auc_score
                auc = roc_auc_score(d["_y"], model.predict(X))
            except Exception:
                auc = float("nan")
            return {
                "outcome": out, "predictores": preds,
                "auc": round(float(auc), 3), "n": int(len(d)),
                "tabla": tabla,
            }
        except Exception:
            return None

    def _supervivencia(self, cols):
        # Heurística: columna que parezca tiempo (nombres comunes) + evento binario
        time_cols = [c for c in cols["num"] if any(k in c.lower()
                     for k in ["time", "tiempo", "dias", "days", "meses", "months", "follow", "segui"])]
        if not time_cols:
            return None
        tcol = time_cols[0]
        ev = None
        for c in cols["cat"]:
            if self.df[c].nunique(dropna=True) == 2:
                ev = c
                break
        if not ev:
            return None
        try:
            from lifelines import KaplanMeierFitter
        except ImportError:
            return {"time": tcol, "evento": ev,
                    "error": "lifelines no instalado — pip install lifelines"}
        try:
            d = self.df[[tcol, ev]].dropna()
            if len(d) < 10:
                return None
            y = (d[ev] == d[ev].value_counts().index[1]).astype(int)
            kmf = KaplanMeierFitter()
            kmf.fit(d[tcol], event_observed=y)
            mediana = kmf.median_survival_time_
            return {"time": tcol, "evento": ev, "n": int(len(d)),
                    "mediana_supervivencia": round(float(mediana), 1) if not np.isnan(mediana) else None}
        except Exception:
            return None

    def _cox(self, cols):
        """Modelo de riesgos proporcionales de Cox (supervivencia ajustada)."""
        time_cols = [c for c in cols["num"] if any(k in c.lower()
                     for k in ["time", "tiempo", "dias", "days", "meses", "months", "follow", "segui"])]
        if not time_cols:
            return None
        tcol = time_cols[0]
        ev = None
        for c in cols["cat"]:
            if self.df[c].nunique(dropna=True) == 2:
                ev = c
                break
        if not ev:
            return None
        preds = [c for c in cols["num"] if c != tcol]
        if not preds:
            return None
        try:
            from lifelines import CoxPHFitter
        except ImportError:
            return {"time": tcol, "evento": ev,
                    "error": "lifelines no instalado — pip install lifelines"}
        try:
            d = self.df[[tcol, ev] + preds].dropna()
            if len(d) < 15 or d[ev].nunique() < 2:
                return None
            y = (d[ev] == d[ev].value_counts().index[1]).astype(int)
            d = d.copy()
            d[ev] = y
            cph = CoxPHFitter()
            cph.fit(d, duration_col=tcol, event_col=ev)
            tabla = cph.summary[["coef", "exp(coef)", "exp(coef) lower 95%",
                                 "exp(coef) upper 95%", "p"]]
            tabla.columns = ["coef", "HR", "IC95_lo", "IC95_hi", "p"]
            return {"time": tcol, "evento": ev, "n": int(len(d)),
                    "predictores": preds, "tabla": tabla.round(3)}
        except Exception:
            return None

    def _meta(self, cols):
        """Meta-análisis simple de diferencia de medias estandarizada (SMD)
        entre los 2 niveles de cada variable categórica binaria.
        Pooling con varianza inversa (efecto fijo)."""
        from scipy import stats as _st
        resultados = []
        for cat in cols["cat"]:
            levels = self.df[cat].dropna().unique()
            if len(levels) != 2:
                continue
            g1 = self.df[self.df[cat] == levels[0]]
            g2 = self.df[self.df[cat] == levels[1]]
            for num in cols["num"]:
                a = g1[num].dropna().values
                b = g2[num].dropna().values
                if len(a) < 3 or len(b) < 3:
                    continue
                d = _cohen_d(a, b)
                # varianza del SMD (Hedges)
                na, nb = len(a), len(b)
                v = (na + nb) / (na * nb) + d ** 2 / (2 * (na + nb))
                w = 1.0 / v
                resultados.append({
                    "estudio": f"{cat}: {num}", "smd": round(d, 3),
                    "varianza": round(v, 5), "peso": round(w, 3),
                    "n_total": na + nb,
                })
        if len(resultados) < 2:
            return None
        total_w = sum(r["peso"] for r in resultados)
        pooled = sum(r["smd"] * r["peso"] for r in resultados) / total_w
        se_pooled = (1.0 / total_w) ** 0.5
        z = pooled / se_pooled
        p = 2 * (1 - _st.norm.cdf(abs(z)))
        tabla = pd.DataFrame(resultados)
        return {
            "tipo": "SMD efecto fijo (varianza inversa)",
            "k_estudios": len(resultados),
            "smd_pooled": round(pooled, 3),
            "ic95": (round(pooled - 1.96 * se_pooled, 3),
                     round(pooled + 1.96 * se_pooled, 3)),
            "z": round(z, 3), "p": _fmt_p(float(p)), "p_raw": float(p),
            "tabla": tabla,
        }

    def _pca(self, cols):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        d = self.df[cols["num"]].dropna()
        if len(d) < 10:
            return None
        X = StandardScaler().fit_transform(d)
        pca = PCA(n_components=min(4, len(cols["num"])))
        scores = pca.fit_transform(X)
        var = pca.explained_variance_ratio_
        return {"n_componentes": len(var),
                "varianza_explicada": [round(float(v), 4) for v in var],
                "varianza_acumulada": round(float(np.cumsum(var)[-1]), 4),
                "cargas": pd.DataFrame(pca.components_.T,
                                       index=cols["num"],
                                       columns=[f"PC{i+1}" for i in range(len(var))]).round(3)}

    def _kmeans(self, cols):
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        d = self.df[cols["num"]].dropna()
        if len(d) < 15:
            return None
        X = StandardScaler().fit_transform(d)
        best_k, best_inertia, inertias = 2, None, []
        for k in range(2, min(6, len(d))):
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            km.fit(X)
            inertias.append((k, round(float(km.inertia_), 2)))
        # codo simple
        if len(inertias) >= 2:
            diffs = [b[1] - a[1] for a, b in zip(inertias, inertias[1:])]
            best_k = inertias[diffs.index(max(diffs))][0] if diffs else 2
        km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        centroides = pd.DataFrame(km.cluster_centers_, columns=cols["num"]).round(2)
        # Guardar datos para graficar: etiquetas + variables originales escaladas
        # (las primeras 2 variables numéricas como ejes del scatter)
        grafica_cols = cols["num"][:2]
        grafica_df = d[grafica_cols].copy()
        grafica_df["cluster"] = labels.astype(str)
        grafica_df["cluster_int"] = labels
        return {"k": best_k, "n": int(len(d)),
                "inercia": round(float(km.inertia_), 2),
                "centroides": centroides,
                "n_por_cluster": pd.Series(labels).value_counts().sort_index().to_dict(),
                "grafica": {
                    "x": grafica_cols[0], "y": grafica_cols[1],
                    "df": grafica_df,
                }}


# ---------------------------------------------------------------------------
# Fachada
# ---------------------------------------------------------------------------

def analizar(df: pd.DataFrame, perfil: str) -> Dict[str, Any]:
    """Ejecuta el perfil elegido sobre el DataFrame."""
    if perfil == "basico":
        return AnalisisBasico(df).ejecutar()
    basico = AnalisisBasico(df).ejecutar()
    if perfil == "avanzado":
        return AnalisisAvanzado(df, basico).ejecutar()
    avanzado = AnalisisAvanzado(df, basico).ejecutar()
    return AnalisisSuperAvanzado(df, avanzado).ejecutar()


def perfil_info(perfil: str) -> Dict[str, Any]:
    info = {
        "basico": {
            "nombre": "Básico — Descriptivo",
            "desc": "Estadística descriptiva con IC95%, frecuencias, normalidad y correlaciones. Cubre el reporte mínimo de ~6.5% de estudios.",
            "incluye": ["Descriptivos completos (media, DE, IC95% de la media, IQR, asimetría)",
                        "Frecuencias y porcentajes de categóricas",
                        "Test de normalidad Shapiro-Wilk",
                        "Matriz de correlación de Pearson",
                        "IC95% — el método más reportado en la literatura (30% de estudios)"],
        },
        "avanzado": {
            "nombre": "Avanzado — Inferencial",
            "desc": "Comparaciones de grupos, asociaciones y regresión. Nivel usado por ~9% de estudios que reportan métodos.",
            "incluye": ["Todo lo del perfil básico",
                        "t de Student / Mann-Whitney (2 grupos)",
                        "ANOVA 1 vía + eta² y post-hoc",
                        "Chi-cuadrado + Fisher exacto (tablas 2x2)",
                        "Correlación de Spearman",
                        "Regresión lineal múltiple (R², IC95%)"],
        },
        "super_avanzado": {
            "nombre": "Súper Avanzado — Modelos",
            "desc": "Modelos predictivos, supervivencia y meta-análisis. El nivel dominante en publicaciones: ~48% de estudios reportan métodos de este tipo.",
            "incluye": ["Todo lo del perfil avanzado",
                        "Regresión logística (OR, IC95%, AUC-ROC) — 20% de estudios",
                        "Modelo de Cox (HR ajustado)",
                        "Análisis de supervivencia (Kaplan-Meier)",
                        "Meta-análisis de efecto fijo (SMD)",
                        "PCA y clustering K-means"],
        },
    }
    return info.get(perfil, info["basico"])
