"""Analisi e raggruppamento della clientela (Machine Learning non supervisionato).

Passi:
  1. pulizia e preparazione dei dati (preparazione.py)
  2. ricerca del numero di gruppi k: metodo del gomito + indice di silhouette
  3. confronto tra configurazioni con k diverso (3, 4, 5)
  4. addestramento finale di K-Means, profilo e nome di ogni segmento
  5. esportazione di CSV, grafici e modello per la dashboard

Uso:
    python src/clustering.py            # k scelto automaticamente
    python src/clustering.py --k 4      # k imposto manualmente
"""
import argparse
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

import config as cfg
from preparazione import crea_pipeline, matrice_features, pulisci

# Interpretazione di marketing associata a ciascun nome di segmento
AZIONI_MARKETING = {
    "Fedeli": "Programma fedeltà, accesso anticipato a nuovi servizi, richiesta di recensioni e referral.",
    "Alto valore": "Offerte premium e pacchetti su misura; assistenza dedicata per proteggere il fatturato.",
    "Nuovi": "Percorso di benvenuto (onboarding) e sconto sulla seconda richiesta per creare l'abitudine.",
    "Occasionali": "Promemoria periodici e offerte stagionali per aumentare la frequenza d'uso.",
    "A rischio": "Campagna di riattivazione (win-back) con incentivo e breve sondaggio sui motivi dell'abbandono.",
}


# ---------------------------------------------------------------------------
# Scelta di k
# ---------------------------------------------------------------------------
def esplora_k(X):
    righe = []
    for k in range(cfg.K_MIN, cfg.K_MAX + 1):
        pipe = crea_pipeline(k).fit(X)
        Z = pipe[:-1].transform(X)
        righe.append({
            "k": k,
            "inerzia": round(pipe["kmeans"].inertia_, 2),
            "silhouette": round(silhouette_score(Z, pipe["kmeans"].labels_), 4),
        })
    return pd.DataFrame(righe)


def gomito(confronto):
    """Punto di gomito: il k più lontano dalla retta che unisce il primo
    e l'ultimo punto della curva dell'inerzia (normalizzata)."""
    x = confronto["k"].to_numpy(float)
    y = confronto["inerzia"].to_numpy(float)
    x = (x - x.min()) / (x.max() - x.min())
    y = (y - y.min()) / (y.max() - y.min())
    distanze = np.abs(y[0] + (y[-1] - y[0]) * x - y) / np.sqrt(1 + (y[-1] - y[0]) ** 2)
    return int(confronto["k"].iloc[int(np.argmax(distanze))])


def scegli_k(confronto):
    """Regola di scelta di k (nell'intervallo 3-5 richiesto dalla traccia):
    si prende la silhouette migliore; i k con silhouette entro
    TOLLERANZA_SILHOUETTE dalla migliore sono considerati equivalenti e
    tra questi si sceglie il più grande (segmentazione più dettagliata)."""
    ammessi = confronto[confronto["k"].between(cfg.K_SCELTA_MIN, cfg.K_SCELTA_MAX)]
    migliore = ammessi["silhouette"].max()
    equivalenti = ammessi[ammessi["silhouette"] >= migliore - cfg.TOLLERANZA_SILHOUETTE]
    return int(equivalenti["k"].max())


def grafici_k(confronto, k_scelto, k_gomito):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(confronto["k"], confronto["inerzia"], marker="o", color="#2a6fdb")
    ax.axvline(k_gomito, ls="--", color="grey", lw=1)
    ax.annotate(f"gomito (k={k_gomito})", (k_gomito, confronto["inerzia"].max()),
                xytext=(6, -4), textcoords="offset points", color="grey")
    ax.set(title="Metodo del gomito", xlabel="Numero di gruppi (k)",
           ylabel="Inerzia (somma distanze al quadrato)")
    fig.tight_layout()
    fig.savefig(cfg.FILE_GOMITO, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    colori = ["#2a6fdb" if k == k_scelto else "#b8c7e0" for k in confronto["k"]]
    ax.bar(confronto["k"], confronto["silhouette"], color=colori)
    for k, s in zip(confronto["k"], confronto["silhouette"]):
        ax.text(k, s + 0.005, f"{s:.3f}", ha="center", fontsize=9)
    ax.set(title="Indice di silhouette per numero di gruppi", xlabel="Numero di gruppi (k)",
           ylabel="Silhouette media")
    fig.tight_layout()
    fig.savefig(cfg.FILE_SILHOUETTE, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Profilo e nome dei segmenti
# ---------------------------------------------------------------------------
def nomina_segmenti(medie):
    """Assegna un nome leggibile a ogni gruppo confrontando i valori medi.

    Regole in ordine di priorità (ogni gruppo riceve un solo nome):
      A rischio   -> giorni dall'ultima richiesta più alti
      Nuovi       -> anzianità più bassa
      Fedeli      -> numero di richieste più alto
      Alto valore -> importo medio più alto, se nettamente sopra la media
      Occasionali -> i gruppi rimanenti
    """
    nomi = {}
    liberi = list(medie.index)
    media_importo = medie["importo_medio"].mean()

    regole = [
        ("A rischio", "giorni_ultima_richiesta", max, lambda v: True),
        ("Nuovi", "anzianita_giorni", min, lambda v: v < 90),
        ("Fedeli", "num_richieste", max, lambda v: True),
        ("Alto valore", "importo_medio", max, lambda v: v > 1.4 * media_importo),
    ]
    for nome, col, scelta, condizione in regole:
        if not liberi:
            break
        candidato = scelta(liberi, key=lambda c: medie.loc[c, col])
        if condizione(medie.loc[candidato, col]):
            nomi[candidato] = nome
            liberi.remove(candidato)
    for i, c in enumerate(sorted(liberi, key=lambda c: -medie.loc[c, "num_richieste"])):
        nomi[c] = "Occasionali" if i == 0 else f"Occasionali {i + 1}"
    return nomi


def profila(df):
    agg = df.groupby("segmento").agg(
        numerosita=("id_cliente", "size"),
        num_richieste=("num_richieste", "mean"),
        importo_medio=("importo_medio", "mean"),
        importo_totale=("importo_totale", "mean"),
        giorni_ultima_richiesta=("giorni_ultima_richiesta", "mean"),
        anzianita_giorni=("anzianita_giorni", "mean"),
        categoria_prevalente=("categoria_preferita", lambda s: s.mode().iat[0]),
    )
    agg.insert(1, "quota_%", (100 * agg["numerosita"] / agg["numerosita"].sum()).round(1))
    agg["valore_totale_%"] = (100 * df.groupby("segmento")["importo_totale"].sum()
                              / df["importo_totale"].sum()).round(1)
    agg["azione_marketing"] = [AZIONI_MARKETING.get(s.split(" ")[0] if s.startswith("Occasionali") else s, "")
                               for s in agg.index]
    num = agg.select_dtypes("number").columns
    agg[num] = agg[num].round(1)
    return agg.sort_values("numerosita", ascending=False).reset_index()


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, help="numero di gruppi (default: scelta automatica)")
    args = parser.parse_args()
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Dati
    grezzi = pd.read_csv(cfg.FILE_CLIENTI)
    df, mediane, report_pulizia = pulisci(grezzi)
    X = matrice_features(df)
    print("Pulizia:", report_pulizia)

    # 2) Scelta di k
    confronto = esplora_k(X)
    k_gomito = gomito(confronto)
    k = args.k or scegli_k(confronto)
    confronto.to_csv(cfg.FILE_CONFRONTO_K, index=False)
    grafici_k(confronto, k, k_gomito)
    print(f"\n{confronto.to_string(index=False)}\n-> gomito: k={k_gomito}, scelto: k={k}")

    # 3) Confronto tra configurazioni (k = 3, 4, 5)
    verita = None
    if cfg.FILE_PROFILI_SIMULATI.exists():
        verita = pd.read_csv(cfg.FILE_PROFILI_SIMULATI).set_index("id_cliente")["profilo_simulato"]
    configurazioni = []
    for kk in range(cfg.K_SCELTA_MIN, cfg.K_SCELTA_MAX + 1):
        etichette = crea_pipeline(kk).fit_predict(X)
        dimensioni = np.bincount(etichette)
        riga = {
            "k": kk,
            "silhouette": confronto.set_index("k").loc[kk, "silhouette"],
            "inerzia": confronto.set_index("k").loc[kk, "inerzia"],
            "gruppo_piu_piccolo": int(dimensioni.min()),
            "gruppo_piu_grande": int(dimensioni.max()),
        }
        if verita is not None:
            riga["accordo_con_profili_simulati_ARI"] = round(
                adjusted_rand_score(verita.loc[df["id_cliente"]], etichette), 3)
        configurazioni.append(riga)
    configurazioni = pd.DataFrame(configurazioni)
    configurazioni.to_csv(cfg.FILE_CONFRONTO_CONFIG, index=False)
    print(f"\nConfronto configurazioni:\n{configurazioni.to_string(index=False)}")

    # 4) Modello finale
    pipe = crea_pipeline(k).fit(X)
    df["cluster"] = pipe["kmeans"].labels_
    medie = df.groupby("cluster")[list(cfg.FEATURES)].mean()
    nomi = nomina_segmenti(medie)
    df["segmento"] = df["cluster"].map(nomi)
    sil = float(confronto.set_index("k").loc[k, "silhouette"])

    profili = profila(df)
    print(f"\nProfili dei segmenti (k={k}, silhouette={sil:.3f}):\n"
          f"{profili.drop(columns='azione_marketing').to_string(index=False)}")

    # 5) Esportazione
    colonne = ["id_cliente", "zona", "data_iscrizione", "categoria_preferita", "num_richieste",
               "importo_totale", "importo_medio", "giorni_ultima_richiesta", "anzianita_giorni",
               "cluster", "segmento"]
    out = df[colonne].copy()
    out["data_iscrizione"] = out["data_iscrizione"].dt.date
    out.to_csv(cfg.FILE_SEGMENTATI, index=False)
    profili.to_csv(cfg.FILE_PROFILI, index=False)

    joblib.dump({
        "pipeline": pipe,
        "nomi_segmenti": nomi,
        "mediane_importo": mediane,
        "k": k,
        "k_gomito": k_gomito,
        "silhouette": sil,
        "features": list(cfg.FEATURES),
        "seed": cfg.SEED,
        "azioni_marketing": AZIONI_MARKETING,
        "creato_il": datetime.now().isoformat(timespec="seconds"),
    }, cfg.FILE_MODELLO)

    with open(cfg.FILE_RIEPILOGO, "w", encoding="utf-8") as f:
        f.write("RIEPILOGO ANALISI DI SEGMENTAZIONE\n" + "=" * 40 + "\n\n")
        f.write(f"Pulizia dati: {report_pulizia}\n\n")
        f.write(f"Variabili: {', '.join(cfg.FEATURES)}\n")
        f.write("Normalizzazione: log(1+x) + standardizzazione (media 0, dev. std 1)\n")
        f.write(f"Algoritmo: K-Means, n_init=20, random_state={cfg.SEED}\n\n")
        f.write(f"Esplorazione di k:\n{confronto.to_string(index=False)}\n")
        f.write(f"Gomito: k={k_gomito} | k scelto: {k} (silhouette={sil:.3f}); regola: silhouette "
                f"massima, a parità entro {cfg.TOLLERANZA_SILHOUETTE} si preferisce il k maggiore\n\n")
        f.write(f"Confronto configurazioni:\n{configurazioni.to_string(index=False)}\n\n")
        f.write(f"Profili:\n{profili.to_string(index=False)}\n")

    print(f"\nFile salvati in {cfg.OUTPUT_DIR} e {cfg.MODELS_DIR}")


if __name__ == "__main__":
    main()
