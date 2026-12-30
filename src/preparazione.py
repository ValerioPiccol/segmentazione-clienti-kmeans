"""Preparazione dei dati: pulizia, valori mancanti, variabili derivate,
normalizzazione. Usato sia dall'analisi sia dalla dashboard, così un
nuovo cliente viene trattato esattamente come i dati di addestramento.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import config as cfg

CATEGORIA_MANCANTE = "Non indicata"


def pulisci(df, mediane_importo=None):
    """Pulizia di base e creazione delle variabili usate dal clustering.

    mediane_importo: importo medio mediano per categoria, calcolato sui dati
    di addestramento. Se None viene calcolato su df (fase di analisi);
    la dashboard passa quello salvato nel modello per i nuovi clienti.
    Restituisce (df_pulito, mediane_importo, report).
    """
    report = {"righe_iniziali": len(df)}
    df = df.copy()

    # 1) Duplicati: stesso cliente esportato due volte
    df = df.drop_duplicates()
    if "id_cliente" in df:
        df = df.drop_duplicates(subset="id_cliente", keep="first")
    report["duplicati_rimossi"] = report["righe_iniziali"] - len(df)

    # 2) Tipi e valori non plausibili
    df["data_iscrizione"] = pd.to_datetime(df["data_iscrizione"], errors="coerce")
    for col in ["num_richieste", "importo_totale", "giorni_ultima_richiesta"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[df["importo_totale"] < 0, "importo_totale"] = np.nan
    df = df[df["num_richieste"] >= 1]
    df = df.dropna(subset=["data_iscrizione", "giorni_ultima_richiesta"])

    # 3) Variabili derivate
    riferimento = pd.Timestamp(cfg.DATA_RIFERIMENTO)
    df["anzianita_giorni"] = (riferimento - df["data_iscrizione"]).dt.days.clip(lower=0)
    df["importo_medio"] = df["importo_totale"] / df["num_richieste"]

    # 4) Valori mancanti
    df["categoria_preferita"] = df["categoria_preferita"].fillna(CATEGORIA_MANCANTE)
    if mediane_importo is None:
        mediane_importo = df.groupby("categoria_preferita")["importo_medio"].median().to_dict()
        mediane_importo["_globale"] = float(df["importo_medio"].median())
    mancanti = df["importo_medio"].isna()
    report["importi_imputati"] = int(mancanti.sum())
    if mancanti.any():
        df.loc[mancanti, "importo_medio"] = df.loc[mancanti, "categoria_preferita"].map(
            lambda c: mediane_importo.get(c, mediane_importo["_globale"])).astype(float)
        df.loc[mancanti, "importo_totale"] = (df.loc[mancanti, "importo_medio"]
                                              * df.loc[mancanti, "num_richieste"])
    report["categorie_imputate"] = int((df["categoria_preferita"] == CATEGORIA_MANCANTE).sum())

    df["importo_medio"] = df["importo_medio"].round(2)
    df["importo_totale"] = df["importo_totale"].round(2)
    report["righe_finali"] = len(df)
    return df.reset_index(drop=True), mediane_importo, report


def crea_pipeline(k, seed=cfg.SEED):
    """Normalizzazione + K-Means in un'unica pipeline.

    - log1p: le variabili di conteggio e di importo sono asimmetriche (pochi
      clienti con valori molto alti); il logaritmo ne attenua l'effetto.
    - StandardScaler: porta ogni variabile a media 0 e deviazione 1, così
      nessuna domina la distanza solo perché espressa in unità più grandi.
    """
    return Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scala", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=seed)),
    ])


def matrice_features(df):
    return df[list(cfg.FEATURES)].astype(float)
