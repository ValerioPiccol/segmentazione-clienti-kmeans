# Segmentazione automatica della clientela

Prototipo per il Project Work **PW 28**, Tema 6 *Intelligenza Artificiale e Machine Learning per i processi aziendali* (Corso di Laurea L-31).

Il prototipo genera dati **sintetici** sulla clientela di una startup di servizi su richiesta. Poi raggruppa i clienti in segmenti con un algoritmo di Machine Learning non supervisionato (K-Means) e mostra i risultati in una **dashboard interattiva** realizzata con Streamlit.

> Tutti i dati sono inventati: non contengono informazioni personali.

---

## Avvio rapido (circa 3 minuti)

Serve **Python 3.9 o superiore**.

```bash
git clone https://github.com/ValerioPiccol/segmentazione-clienti-kmeans.git
cd segmentazione-clienti-kmeans
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/genera_dati.py          # 1. genera data/clienti.csv
python src/clustering.py           # 2. analisi, CSV dei risultati e grafici
streamlit run app.py               # 3. apre la dashboard su http://localhost:8501
```

Su macOS e Linux, dopo l'installazione, si possono eseguire i passi 1 e 2 con un solo comando: `./esegui_tutto.sh`.

---

## Struttura del progetto

```
segmentazione-clienti-kmeans/
├── app.py                      Dashboard Streamlit
├── esegui_tutto.sh             Esegue generazione e analisi
├── requirements.txt            Librerie con le versioni esatte
├── src/
│   ├── config.py               Parametri condivisi (seed, percorsi, variabili)
│   ├── genera_dati.py          1. Generatore dei dati sintetici
│   ├── preparazione.py         Pulizia, valori mancanti, normalizzazione
│   ├── clustering.py           2. Scelta di k, K-Means, profili, esportazione
│   ├── grafo.py                Costruzione del grafo dei clienti simili
│   └── grafo_template.html     Vista a grafo interattiva (HTML/JavaScript, senza librerie esterne)
├── data/
│   ├── clienti.csv             Dataset sintetico (una riga per cliente)
│   ├── profili_simulati.csv    Profilo usato per generare ogni cliente (solo verifica)
│   └── esempio_nuovi_clienti.csv  File di prova per la dashboard
├── output/
│   ├── clienti_segmentati.csv  Clienti con il segmento assegnato
│   ├── profili_segmenti.csv    Valori medi, numerosità e azione di marketing per segmento
│   ├── confronto_k.csv         Inerzia e silhouette per k da 2 a 8
│   ├── confronto_configurazioni.csv  Confronto tra k = 3, 4, 5
│   ├── metodo_gomito.png       Grafico del metodo del gomito
│   ├── silhouette.png          Grafico dell'indice di silhouette
│   ├── riepilogo_analisi.txt   Riepilogo testuale di tutta l'analisi
│   └── screenshot_dashboard/   Schermate della dashboard (per il report)
└── models/
    └── modello_segmentazione.joblib  Pipeline addestrata, usata dalla dashboard
```

---

## 1. Generatore dei dati (`src/genera_dati.py`)

Lo script crea **500 clienti** (il valore si può cambiare con `--n`; la traccia chiede da 300 a 600). Per ogni cliente scrive queste colonne:

| Colonna | Descrizione |
|---|---|
| `id_cliente` | Identificativo progressivo (C0001...) |
| `zona` | Nord-Ovest, Nord-Est, Centro, Sud, Isole |
| `data_iscrizione` | Data tra il lancio del servizio (01/01/2026) e il 31/12/2026 |
| `num_richieste` | Richieste effettuate dall'iscrizione |
| `importo_totale` | Spesa totale in EUR |
| `giorni_ultima_richiesta` | Giorni trascorsi dall'ultima richiesta al 31/12/2026 |
| `categoria_preferita` | Pulizie casa, Piccole riparazioni, Giardinaggio, Assistenza informatica, Lavanderia a domicilio |

Per ottenere comportamenti realistici, ogni cliente viene estratto da uno di cinque profili nascosti:

- **molto attivi**: usano spesso il servizio e l'ultima richiesta è recente
- **occasionali**: lo usano di rado
- **recenti**: si sono iscritti da poco
- **inattivi**: non lo usano da molti mesi
- **alto valore**: spendono molto a ogni richiesta

Il profilo **non** compare in `clienti.csv`, perché il clustering deve ritrovare i gruppi senza etichette. Viene salvato a parte solo come verifica.

Per rendere realistica la fase di pulizia, il generatore inserisce di proposito circa il 3% di importi mancanti, circa il 2% di categorie mancanti e 5 righe duplicate.

## 2. Analisi e raggruppamento (`src/clustering.py`)

1. **Pulizia**: rimuove i duplicati e controlla i tipi dei dati. Un importo mancante viene sostituito con l'importo medio tipico (la mediana) della categoria del cliente; una categoria mancante diventa "Non indicata".
2. **Variabili usate** (schema RFM esteso):
   - numero di richieste (frequenza)
   - importo medio per richiesta (valore)
   - giorni dall'ultima richiesta (recency)
   - anzianità del cliente
3. **Normalizzazione**: prima si applica `log(1+x)`, che attenua l'asimmetria (pochi clienti hanno valori molto alti). Poi `StandardScaler` porta ogni variabile a media 0 e deviazione standard 1, così nessuna variabile pesa di più solo perché misurata in unità più grandi.
4. **Scelta di k**: si provano i valori di k da 2 a 8 con il **metodo del gomito** e l'**indice di silhouette**. Tra i valori ammessi dalla traccia (3–5) si sceglie quello con la silhouette più alta. Se due valori hanno una silhouette entro 0,02 l'uno dall'altro, si considerano equivalenti e si sceglie il k maggiore, perché dà segmenti più specifici. Per imporre un valore: `python src/clustering.py --k 4`.
5. **Confronto tra configurazioni**: per k = 3, 4 e 5 si confrontano silhouette, inerzia e dimensione minima e massima dei gruppi.
6. **Nomi dei segmenti**: vengono assegnati in automatico in base ai valori medi del gruppo (Fedeli, Alto valore, Occasionali, Nuovi, A rischio). A ogni segmento è associata un'azione di marketing suggerita.

**Parametri di K-Means**: `n_init=20`, `random_state=42`.

## 3. Dashboard (`app.py`)

- **Filtri** nella barra laterale: zona, periodo di iscrizione, categoria preferita, segmento.
- **Segmenti**: grafico a dispersione con gli assi a scelta e numerosità di ogni segmento.
- **Grafo dei clienti**: vista a grafo in stile Obsidian. Ogni cliente è un nodo, collegato ai suoi clienti più simili (k-nearest neighbors nello spazio normalizzato usato da K-Means). Una simulazione fisica avvicina i nodi collegati, così i gruppi emergono a vista; il colore indica il segmento. Si può trascinare, zoomare, passare sopra un nodo per vederne i vicini e isolare un segmento dalla legenda. Le posizioni iniziali vengono dalla proiezione PCA dei dati; il pulsante "Mescola" riparte da posizioni casuali.
- **Profili**: valori medi per segmento, confronto con il cliente medio e azioni di marketing.
- **Scelta del numero di gruppi**: grafici del gomito e della silhouette, con il confronto tra configurazioni.
- **Nuovo cliente**: si inseriscono i dati di un cliente in un modulo e si ottiene subito il segmento. In alternativa si carica un CSV con più clienti (si può provare con `data/esempio_nuovi_clienti.csv`) e si scaricano i risultati.
- **Dati**: tabella filtrabile, scaricabile in CSV.

---

## Riproducibilità

- Il seme casuale è unico (`SEED = 42` in `src/config.py`) e vale sia per i dati sia per K-Means: con gli stessi parametri si ottengono sempre gli stessi file.
- Le versioni delle librerie sono fissate in `requirements.txt`.
- Tutti i parametri (numero di clienti, date, intervallo di k, tolleranza) si trovano in `src/config.py`.
- I nuovi clienti vengono trattati con la stessa pulizia e la stessa normalizzazione dei dati di addestramento, tramite la pipeline salvata in `models/`.
