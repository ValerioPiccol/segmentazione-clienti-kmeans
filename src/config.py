"""Parametri condivisi da tutti gli script del prototipo.

Tenere qui costanti e percorsi garantisce che generatore, analisi e
dashboard usino sempre le stesse impostazioni (riproducibilità).
"""
from datetime import date
from pathlib import Path

# --- Riproducibilità -------------------------------------------------------
SEED = 42                     # seme casuale unico per dati e algoritmo
N_CLIENTI = 500               # numero di record generati (traccia: 300-600)

# --- Orizzonte temporale simulato -------------------------------------------
DATA_LANCIO = date(2026, 1, 1)         # avvio del servizio
DATA_RIFERIMENTO = date(2026, 12, 31)  # "oggi" per il calcolo dei giorni

# --- Dominio ---------------------------------------------------------------
ZONE = ["Nord-Ovest", "Nord-Est", "Centro", "Sud", "Isole"]
CATEGORIE = [
    "Pulizie casa",
    "Piccole riparazioni",
    "Giardinaggio",
    "Assistenza informatica",
    "Lavanderia a domicilio",
]

# --- Variabili usate dal clustering ----------------------------------------
# Nome colonna -> etichetta leggibile (usata nei grafici e nella dashboard)
FEATURES = {
    "num_richieste": "Numero richieste",
    "importo_medio": "Importo medio (EUR)",
    "giorni_ultima_richiesta": "Giorni dall'ultima richiesta",
    "anzianita_giorni": "Anzianità cliente (giorni)",
}

# --- Ricerca del numero di gruppi ------------------------------------------
K_MIN, K_MAX = 2, 8           # intervallo esplorato con gomito e silhouette
K_SCELTA_MIN, K_SCELTA_MAX = 3, 5  # intervallo ammesso dalla traccia
# Due valori di k con silhouette entro questa soglia sono considerati
# equivalenti: si preferisce allora il k maggiore (segmenti più specifici
# e quindi più utili per azioni di marketing mirate).
TOLLERANZA_SILHOUETTE = 0.02

# --- Percorsi --------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
MODELS_DIR = ROOT / "models"

FILE_CLIENTI = DATA_DIR / "clienti.csv"
FILE_PROFILI_SIMULATI = DATA_DIR / "profili_simulati.csv"
FILE_SEGMENTATI = OUTPUT_DIR / "clienti_segmentati.csv"
FILE_PROFILI = OUTPUT_DIR / "profili_segmenti.csv"
FILE_CONFRONTO_K = OUTPUT_DIR / "confronto_k.csv"
FILE_CONFRONTO_CONFIG = OUTPUT_DIR / "confronto_configurazioni.csv"
FILE_GOMITO = OUTPUT_DIR / "metodo_gomito.png"
FILE_SILHOUETTE = OUTPUT_DIR / "silhouette.png"
FILE_RIEPILOGO = OUTPUT_DIR / "riepilogo_analisi.txt"
FILE_MODELLO = MODELS_DIR / "modello_segmentazione.joblib"
