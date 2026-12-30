"""Generatore di dati sintetici sulla clientela di una startup di servizi.

Crea un insieme di clienti inventati ma realistici: nessuna informazione
personale, solo un identificativo progressivo e variabili di comportamento.

Ogni cliente viene estratto da uno di cinque "profili nascosti" (molto
attivi, occasionali, recenti, inattivi, alto valore) per ottenere una
distribuzione plausibile dei comportamenti. Il profilo NON viene scritto
in clienti.csv: il clustering deve ritrovare i gruppi senza etichette.
Viene salvato a parte (profili_simulati.csv) solo come verifica finale.

Per rendere realistica la fase di pulizia vengono introdotti
volutamente pochi valori mancanti e alcune righe duplicate.

Uso:
    python src/genera_dati.py [--n 500] [--seed 42]
"""
import argparse
from datetime import timedelta

import numpy as np
import pandas as pd

import config as cfg

# Profili nascosti: quota sul totale e parametri delle distribuzioni.
#   anzianita: intervallo (giorni) dall'iscrizione alla data di riferimento
#   richieste_media: media mensile di richieste (distribuzione di Poisson)
#   ticket: importo medio per richiesta (media in EUR, distribuzione lognormale)
#   recency: intervallo dei giorni trascorsi dall'ultima richiesta
PROFILI = {
    "Molto attivi": dict(quota=0.18, anzianita=(150, 364), richieste_media=2.2,
                         ticket=48, recency=(0, 12)),
    "Occasionali": dict(quota=0.30, anzianita=(90, 300), richieste_media=0.75,
                        ticket=42, recency=(12, 50)),
    "Recenti": dict(quota=0.17, anzianita=(3, 45), richieste_media=1.2,
                    ticket=40, recency=(0, 20)),
    "Inattivi": dict(quota=0.23, anzianita=(200, 364), richieste_media=0.25,
                     ticket=38, recency=(120, 320)),
    "Alto valore": dict(quota=0.12, anzianita=(60, 364), richieste_media=0.7,
                        ticket=115, recency=(5, 60)),
}

# Peso di ciascuna categoria per profilo (stesso ordine di cfg.CATEGORIE)
PESI_CATEGORIA = {
    "Molto attivi": [0.40, 0.10, 0.10, 0.10, 0.30],
    "Occasionali": [0.25, 0.25, 0.20, 0.15, 0.15],
    "Recenti": [0.30, 0.20, 0.15, 0.20, 0.15],
    "Inattivi": [0.20, 0.25, 0.25, 0.15, 0.15],
    "Alto valore": [0.10, 0.35, 0.25, 0.25, 0.05],
}

# Moltiplicatore di prezzo per categoria (riparazioni costano di più, ecc.)
PREZZO_CATEGORIA = dict(zip(cfg.CATEGORIE, [1.0, 1.3, 1.15, 1.1, 0.7]))

# Le zone non hanno lo stesso peso (il servizio è più diffuso al Nord)
PESI_ZONA = [0.30, 0.22, 0.22, 0.17, 0.09]


def genera_cliente(rng, profilo):
    p = PROFILI[profilo]
    anzianita = int(rng.integers(p["anzianita"][0], p["anzianita"][1] + 1))
    data_iscrizione = cfg.DATA_RIFERIMENTO - timedelta(days=anzianita)

    # Le richieste crescono con i mesi di permanenza (almeno una richiesta)
    mesi = max(anzianita / 30.4, 0.5)
    num_richieste = max(1, int(rng.poisson(p["richieste_media"] * mesi)))

    # L'ultima richiesta non può precedere l'iscrizione
    lo, hi = p["recency"]
    giorni_ultima = int(rng.integers(lo, hi + 1))
    giorni_ultima = min(giorni_ultima, anzianita)

    categoria = rng.choice(cfg.CATEGORIE, p=PESI_CATEGORIA[profilo])
    ticket = p["ticket"] * PREZZO_CATEGORIA[categoria]
    importo_medio = rng.lognormal(np.log(ticket), 0.25)
    importo_totale = round(importo_medio * num_richieste, 2)

    return {
        "data_iscrizione": data_iscrizione.isoformat(),
        "zona": rng.choice(cfg.ZONE, p=PESI_ZONA),
        "num_richieste": num_richieste,
        "importo_totale": importo_totale,
        "giorni_ultima_richiesta": giorni_ultima,
        "categoria_preferita": categoria,
    }


def genera_dataset(n, seed):
    rng = np.random.default_rng(seed)
    nomi = list(PROFILI)
    quote = np.array([PROFILI[k]["quota"] for k in nomi])
    profili = rng.choice(nomi, size=n, p=quote / quote.sum())

    righe = [genera_cliente(rng, prof) for prof in profili]
    df = pd.DataFrame(righe)
    df.insert(0, "id_cliente", [f"C{i:04d}" for i in range(1, n + 1)])
    verita = pd.DataFrame({"id_cliente": df["id_cliente"], "profilo_simulato": profili})

    # Imperfezioni realistiche: ~3% di importi e ~2% di categorie mancanti
    df.loc[rng.random(n) < 0.03, "importo_totale"] = np.nan
    df.loc[rng.random(n) < 0.02, "categoria_preferita"] = np.nan
    # ... e qualche riga duplicata (es. doppia esportazione dal gestionale)
    duplicati = df.sample(n=5, random_state=seed)
    df = pd.concat([df, duplicati]).sort_values("id_cliente").reset_index(drop=True)
    return df, verita


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=cfg.N_CLIENTI)
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    args = parser.parse_args()

    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df, verita = genera_dataset(args.n, args.seed)
    df.to_csv(cfg.FILE_CLIENTI, index=False)
    verita.to_csv(cfg.FILE_PROFILI_SIMULATI, index=False)

    print(f"Generati {args.n} clienti (+{len(df) - args.n} duplicati) -> {cfg.FILE_CLIENTI}")
    print(f"Valori mancanti:\n{df.isna().sum()[df.isna().sum() > 0].to_string()}")
    print(f"\nDistribuzione profili simulati:\n{verita['profilo_simulato'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
