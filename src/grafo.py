"""Vista a grafo dei clienti (stile "graph view" di Obsidian).

Ogni cliente è un nodo; ogni nodo è collegato ai suoi k clienti più simili
(k-nearest neighbors) nello stesso spazio normalizzato usato da K-Means.
Una simulazione fisica (attrazione lungo i collegamenti, repulsione tra
i nodi) avvicina i clienti simili: i gruppi emergono visivamente, senza
usare le etichette. Il colore mostra poi il segmento assegnato da K-Means,
così si vede quanto segmentazione e vicinanza concordano.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from preparazione import matrice_features

TEMPLATE = Path(__file__).with_name("grafo_template.html")


def costruisci_grafo(df, pipeline, k_vicini=5):
    """Restituisce (nodi, archi, quota_archi_interni).

    I collegamenti sono simmetrici: A-B esiste se B è tra i vicini di A
    oppure A è tra i vicini di B.
    """
    if len(df) < 2:
        return [], [], 0.0
    Z = pipeline[:-1].transform(matrice_features(df))   # log + standardizzazione
    k = min(k_vicini, len(df) - 1)
    _, indici = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)

    archi = set()
    for i, vicini in enumerate(indici):
        for j in vicini[1:]:                              # il primo è il nodo stesso
            archi.add((min(i, int(j)), max(i, int(j))))
    archi = sorted(archi)

    # Posizioni iniziali: proiezione PCA a 2 dimensioni dello spazio dei clienti,
    # poi la simulazione fisica rifinisce. Partire da qui evita grovigli casuali.
    P = PCA(n_components=2, random_state=0).fit_transform(Z)
    P = P / np.abs(P).max(axis=0) * np.sqrt(len(df)) * 14

    segmenti = df["segmento"].to_numpy()
    interni = sum(segmenti[a] == segmenti[b] for a, b in archi)
    spesa = df["importo_totale"].to_numpy(float)
    raggio = 3 + 9 * np.sqrt(spesa / spesa.max())         # area proporzionale alla spesa

    nodi = [{
        "id": r.id_cliente, "seg": r.segmento, "r": round(float(raggio[i]), 2),
        "zona": r.zona, "cat": r.categoria_preferita, "nr": int(r.num_richieste),
        "im": round(float(r.importo_medio), 2), "tot": round(float(r.importo_totale), 2),
        "gu": int(r.giorni_ultima_richiesta), "an": int(r.anzianita_giorni),
        "x0": round(float(P[i, 0]), 2), "y0": round(float(P[i, 1]), 2),
    } for i, r in enumerate(df.itertuples())]
    return nodi, [[a, b] for a, b in archi], interni / max(len(archi), 1)


def html_grafo(nodi, archi, colori, solo_interni=False, altezza=720):
    dati = {"nodes": nodi, "links": archi, "colors": colori,
            "onlyInternal": solo_interni, "height": altezza}
    payload = json.dumps(dati, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATI__", payload)
