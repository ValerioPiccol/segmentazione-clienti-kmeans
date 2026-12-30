"""Dashboard interattiva di segmentazione della clientela (Streamlit).

Avvio:
    streamlit run app.py

Richiede di aver eseguito prima src/genera_dati.py e src/clustering.py.
"""
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).parent / "src"))
import config as cfg  # noqa: E402
from grafo import costruisci_grafo, html_grafo  # noqa: E402
from preparazione import matrice_features, pulisci  # noqa: E402

st.set_page_config(page_title="Segmentazione clienti", page_icon="📊", layout="wide")

# Colore e simbolo fissi per segmento: il colore segue il segmento, non la
# sua posizione, quindi i filtri non ridipingono i gruppi. Palette validata
# per daltonismo su tutte le coppie; il simbolo è una seconda codifica.
COLORI = {
    "Fedeli": "#008a17",
    "Alto valore": "#257de0",
    "Occasionali": "#f2a600",
    "Nuovi": "#00b894",
    "A rischio": "#ec4647",
}
SIMBOLI = {"Fedeli": "circle", "Alto valore": "diamond", "Occasionali": "square",
           "Nuovi": "triangle-up", "A rischio": "x"}
ORDINE = list(COLORI)
ETICHETTE = cfg.FEATURES | {"importo_totale": "Importo totale (EUR)"}
LAYOUT = dict(template="plotly_white", font=dict(size=13), margin=dict(l=10, r=10, t=40, b=10),
              legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))


def colore(seg):
    return COLORI.get(seg.split(" ")[0] if seg.startswith("Occasionali") else seg, "#666666")


# ---------------------------------------------------------------------------
# Caricamento
# ---------------------------------------------------------------------------
@st.cache_data
def carica_dati():
    df = pd.read_csv(cfg.FILE_SEGMENTATI, parse_dates=["data_iscrizione"])
    return df, pd.read_csv(cfg.FILE_CONFRONTO_K), pd.read_csv(cfg.FILE_CONFRONTO_CONFIG)


@st.cache_resource
def carica_modello():
    return joblib.load(cfg.FILE_MODELLO)


mancanti = [p for p in (cfg.FILE_SEGMENTATI, cfg.FILE_CONFRONTO_K, cfg.FILE_MODELLO) if not p.exists()]
if mancanti:
    st.error("Risultati non trovati. Eseguire prima:\n\n"
             "```\npython src/genera_dati.py\npython src/clustering.py\n```")
    st.stop()

df, confronto_k, confronto_cfg = carica_dati()
modello = carica_modello()
segmenti = [s for s in ORDINE if s in df["segmento"].unique()] + \
           sorted(set(df["segmento"]) - set(ORDINE))
mappa_colori = {s: colore(s) for s in segmenti}


def classifica(nuovi):
    """Applica a nuovi clienti la stessa pulizia e lo stesso modello."""
    puliti, _, _ = pulisci(nuovi, mediane_importo=modello["mediane_importo"])
    if puliti.empty:
        return puliti
    cluster = modello["pipeline"].predict(matrice_features(puliti))
    puliti["segmento"] = [modello["nomi_segmenti"][c] for c in cluster]
    return puliti


def azione(seg):
    chiave = "Occasionali" if seg.startswith("Occasionali") else seg
    return modello["azioni_marketing"].get(chiave, "")


# ---------------------------------------------------------------------------
# Filtri (barra laterale)
# ---------------------------------------------------------------------------
st.sidebar.header("Filtri")
zone = st.sidebar.multiselect("Zona", cfg.ZONE, default=cfg.ZONE)
d_min, d_max = df["data_iscrizione"].min().date(), df["data_iscrizione"].max().date()
periodo = st.sidebar.date_input("Periodo di iscrizione", (d_min, d_max),
                                min_value=d_min, max_value=d_max, format="DD/MM/YYYY")
categorie_tutte = sorted(df["categoria_preferita"].unique())
categorie = st.sidebar.multiselect("Categoria di servizio preferita", categorie_tutte,
                                   default=categorie_tutte)
scelta_seg = st.sidebar.multiselect("Segmento", segmenti, default=segmenti)

inizio, fine = (periodo if isinstance(periodo, tuple) and len(periodo) == 2 else (d_min, d_max))
filtro = (df["zona"].isin(zone) & df["categoria_preferita"].isin(categorie)
          & df["segmento"].isin(scelta_seg)
          & df["data_iscrizione"].dt.date.between(inizio, fine))
dff = df[filtro]

st.sidebar.divider()
st.sidebar.caption(f"Modello: K-Means, k={modello['k']}, seed={modello['seed']}  \n"
                   f"Dati sintetici al {cfg.DATA_RIFERIMENTO:%d/%m/%Y}")

# ---------------------------------------------------------------------------
# Intestazione e indicatori
# ---------------------------------------------------------------------------
st.title("Segmentazione automatica della clientela")
st.caption("Prototipo di Machine Learning non supervisionato (K-Means) su dati sintetici "
           "di una startup di servizi su richiesta.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clienti selezionati", f"{len(dff)} / {len(df)}")
c2.metric("Segmenti individuati", modello["k"])
c3.metric("Indice di silhouette", f"{modello['silhouette']:.3f}",
          help="Da -1 a 1: più è alto, più i gruppi sono compatti e ben separati.")
c4.metric("Spesa totale selezione", f"€ {dff['importo_totale'].sum():,.0f}".replace(",", "."))

if dff.empty:
    st.warning("Nessun cliente corrisponde ai filtri selezionati.")
    st.stop()

tab_seg, tab_grafo, tab_prof, tab_k, tab_nuovo, tab_dati = st.tabs(
    ["Segmenti", "Grafo dei clienti", "Profili", "Scelta del numero di gruppi", "Nuovo cliente", "Dati"])

# ---------------------------------------------------------------------------
# Tab 1: grafico a dispersione
# ---------------------------------------------------------------------------
with tab_seg:
    opzioni = list(ETICHETTE)
    a, b = st.columns(2)
    x = a.selectbox("Asse X", opzioni, index=opzioni.index("num_richieste"),
                    format_func=ETICHETTE.get)
    y = b.selectbox("Asse Y", opzioni, index=opzioni.index("giorni_ultima_richiesta"),
                    format_func=ETICHETTE.get)
    fig = px.scatter(
        dff, x=x, y=y, color="segmento", symbol="segmento",
        color_discrete_map=mappa_colori, symbol_map=SIMBOLI,
        category_orders={"segmento": segmenti},
        hover_name="id_cliente",
        hover_data={"zona": True, "categoria_preferita": True, "importo_medio": ":.2f",
                    "segmento": False},
        labels=ETICHETTE | {"segmento": "Segmento", "zona": "Zona",
                            "categoria_preferita": "Categoria"},
        log_x=(log_x := st.checkbox("Scala logaritmica sull'asse X", value=(x == "num_richieste"))),
    )
    fig.update_traces(marker=dict(size=9, opacity=0.8, line=dict(width=1, color="white")))
    if log_x:
        fig.update_xaxes(tickvals=[1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000])
    fig.update_layout(height=520, **LAYOUT)
    st.plotly_chart(fig)
    st.caption("Ogni punto è un cliente; colore e simbolo indicano il segmento assegnato da K-Means.")

    conteggi = dff["segmento"].value_counts().reindex(segmenti).dropna().reset_index()
    conteggi.columns = ["segmento", "clienti"]
    fig = px.bar(conteggi, x="clienti", y="segmento", orientation="h", text="clienti",
                 color="segmento", color_discrete_map=mappa_colori,
                 category_orders={"segmento": segmenti},
                 labels={"clienti": "Numero di clienti", "segmento": ""})
    fig.update_traces(textposition="outside", textfont_color="#191919",
                      marker_line_width=0, width=0.6)
    fig.update_layout(height=280, showlegend=False, title="Numerosità dei segmenti",
                      **{k: v for k, v in LAYOUT.items() if k != "legend"})
    st.plotly_chart(fig)

# ---------------------------------------------------------------------------
# Tab: grafo dei clienti (stile graph view di Obsidian)
# ---------------------------------------------------------------------------
with tab_grafo:
    st.write("Ogni nodo è un cliente, collegato ai clienti **più simili** per comportamento "
             "(stesse variabili normalizzate usate da K-Means). La simulazione fisica avvicina "
             "i nodi collegati: i gruppi si formano da soli, il colore mostra poi il segmento "
             "assegnato da K-Means. La dimensione del nodo è proporzionale alla spesa totale.")
    a, b = st.columns([2, 3])
    k_vicini = a.slider("Collegamenti per cliente (vicini più simili)", 2, 10, 4)
    solo_interni = b.checkbox("Mostra solo i collegamenti tra clienti dello stesso segmento",
                              value=False)
    nodi, archi, quota_interni = costruisci_grafo(dff.reset_index(drop=True),
                                                  modello["pipeline"], k_vicini)
    if not archi:
        st.info("Servono almeno due clienti per costruire il grafo.")
    else:
        st.caption(f"**{quota_interni:.0%}** dei {len(archi)} collegamenti unisce clienti dello "
                   "stesso segmento: clienti vicini per comportamento finiscono quasi sempre "
                   "nello stesso gruppo.")
        components.html(html_grafo(nodi, archi, mappa_colori, solo_interni, altezza=720),
                        height=730)

# ---------------------------------------------------------------------------
# Tab 2: profilo di ciascun segmento
# ---------------------------------------------------------------------------
with tab_prof:
    variabili = ["num_richieste", "importo_medio", "importo_totale",
                 "giorni_ultima_richiesta", "anzianita_giorni"]
    profilo = dff.groupby("segmento").agg(
        clienti=("id_cliente", "size"), **{v: (v, "mean") for v in variabili},
        categoria_prevalente=("categoria_preferita", lambda s: s.mode().iat[0]))
    profilo = profilo.reindex([s for s in segmenti if s in profilo.index])
    profilo.insert(1, "quota_%", 100 * profilo["clienti"] / profilo["clienti"].sum())

    st.subheader("Valori medi per segmento")
    st.dataframe(
        profilo.rename(columns=ETICHETTE | {"clienti": "Clienti", "quota_%": "Quota %",
                                            "categoria_prevalente": "Categoria prevalente"}),
        width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.1f")
                       for c in [ETICHETTE[v] for v in variabili] + ["Quota %"]})

    st.subheader("Confronto con il cliente medio")
    st.caption("Valore medio del segmento diviso per la media di tutti i clienti selezionati "
               "(100 = in linea con la media).")
    medie = dff[variabili].mean()
    indice = (100 * profilo[variabili] / medie).reset_index().melt(
        id_vars="segmento", var_name="variabile", value_name="indice")
    indice["variabile"] = indice["variabile"].map(ETICHETTE)
    fig = px.bar(indice, x="indice", y="variabile", color="segmento", barmode="group",
                 orientation="h", color_discrete_map=mappa_colori,
                 category_orders={"segmento": segmenti},
                 labels={"indice": "Indice (media = 100)", "variabile": "", "segmento": "Segmento"},
                 hover_data={"indice": ":.0f"})
    fig.add_vline(x=100, line_dash="dot", line_color="#666666")
    fig.update_traces(marker_line_color="white", marker_line_width=2)
    fig.update_layout(height=520, **LAYOUT)
    st.plotly_chart(fig)

    st.subheader("Interpretazione e azioni di marketing suggerite")
    colonne = st.columns(min(len(profilo), 3))
    for i, (seg, r) in enumerate(profilo.iterrows()):
        with colonne[i % len(colonne)].container(border=True):
            st.markdown(f"<span style='color:{mappa_colori[seg]}; font-size:1.3em'>●</span> "
                        f"**{seg}** — {int(r['clienti'])} clienti ({r['quota_%']:.0f}%)",
                        unsafe_allow_html=True)
            st.write(f"{r['num_richieste']:.1f} richieste, € {r['importo_medio']:.0f} a richiesta, "
                     f"ultima richiesta {r['giorni_ultima_richiesta']:.0f} giorni fa.")
            st.caption(azione(seg))

# ---------------------------------------------------------------------------
# Tab 3: metodo del gomito e silhouette
# ---------------------------------------------------------------------------
with tab_k:
    st.write(f"Sono stati provati valori di k da {cfg.K_MIN} a {cfg.K_MAX}. Il gomito della curva "
             f"dell'inerzia cade a **k={modello['k_gomito']}**; tra i valori ammessi dalla traccia "
             f"(3-5) si sceglie la silhouette più alta e, a parità entro "
             f"{cfg.TOLLERANZA_SILHOUETTE}, il k maggiore. Scelta finale: **k={modello['k']}**.")
    a, b = st.columns(2)
    fig = go.Figure(go.Scatter(x=confronto_k["k"], y=confronto_k["inerzia"], mode="lines+markers",
                               line=dict(color="#257de0", width=2), marker=dict(size=9),
                               hovertemplate="k=%{x}<br>inerzia=%{y:.0f}<extra></extra>"))
    fig.add_vline(x=modello["k_gomito"], line_dash="dot", line_color="#666666",
                  annotation_text="gomito", annotation_position="top right")
    fig.update_layout(title="Metodo del gomito", xaxis_title="Numero di gruppi (k)",
                      yaxis_title="Inerzia", height=380, **LAYOUT)
    a.plotly_chart(fig)

    fig = go.Figure(go.Bar(
        x=confronto_k["k"], y=confronto_k["silhouette"],
        marker_color=["#257de0" if k == modello["k"] else "#b6d5f8" for k in confronto_k["k"]],
        text=confronto_k["silhouette"].map("{:.3f}".format), textposition="outside",
        hovertemplate="k=%{x}<br>silhouette=%{y:.3f}<extra></extra>"))
    fig.update_layout(title="Indice di silhouette", xaxis_title="Numero di gruppi (k)",
                      yaxis_title="Silhouette media", height=380, **LAYOUT)
    fig.update_yaxes(range=[0, confronto_k["silhouette"].max() * 1.15])
    b.plotly_chart(fig)

    st.subheader("Confronto tra configurazioni")
    st.dataframe(confronto_cfg.rename(columns={
        "silhouette": "Silhouette", "inerzia": "Inerzia",
        "gruppo_piu_piccolo": "Gruppo più piccolo", "gruppo_piu_grande": "Gruppo più grande",
        "accordo_con_profili_simulati_ARI": "Accordo con i profili simulati (ARI)"}),
        hide_index=True, width="stretch")
    st.caption("L'ARI (Adjusted Rand Index) è disponibile solo perché i dati sono simulati e "
               "si conoscono i profili usati per generarli: con dati reali non esiste.")

# ---------------------------------------------------------------------------
# Tab 4: assegnazione di un nuovo cliente
# ---------------------------------------------------------------------------
with tab_nuovo:
    st.subheader("Inserisci i dati di un nuovo cliente")
    with st.form("nuovo_cliente"):
        a, b, c = st.columns(3)
        zona = a.selectbox("Zona", cfg.ZONE)
        categoria = a.selectbox("Categoria preferita", cfg.CATEGORIE)
        iscrizione = b.date_input("Data di iscrizione", date(2026, 6, 1), min_value=cfg.DATA_LANCIO,
                                  max_value=cfg.DATA_RIFERIMENTO, format="DD/MM/YYYY")
        richieste = b.number_input("Numero di richieste", min_value=1, value=5, step=1)
        totale = c.number_input("Importo totale speso (€)", min_value=0.0, value=250.0, step=10.0)
        ultima = c.number_input("Giorni dall'ultima richiesta", min_value=0, value=20, step=1)
        invia = st.form_submit_button("Assegna segmento", type="primary")

    if invia:
        if ultima > (cfg.DATA_RIFERIMENTO - iscrizione).days:
            st.error("I giorni dall'ultima richiesta superano l'anzianità del cliente.")
        else:
            nuovo = pd.DataFrame([{
                "id_cliente": "NUOVO", "data_iscrizione": iscrizione.isoformat(), "zona": zona,
                "num_richieste": richieste, "importo_totale": totale,
                "giorni_ultima_richiesta": ultima, "categoria_preferita": categoria}])
            esito = classifica(nuovo).iloc[0]
            seg = esito["segmento"]
            st.success(f"Segmento assegnato: **{seg}**")
            st.info(f"Azione suggerita: {azione(seg)}")

            fig = px.scatter(df, x="num_richieste", y="giorni_ultima_richiesta", color="segmento",
                             symbol="segmento", color_discrete_map=mappa_colori, symbol_map=SIMBOLI,
                             category_orders={"segmento": segmenti}, log_x=True, opacity=0.35,
                             labels=ETICHETTE | {"segmento": "Segmento"})
            fig.add_trace(go.Scatter(
                x=[esito["num_richieste"]], y=[esito["giorni_ultima_richiesta"]],
                mode="markers+text", text=["nuovo cliente"], textposition="top center",
                marker=dict(symbol="star", size=22, color=mappa_colori.get(seg, "#191919"),
                            line=dict(width=2, color="#191919")),
                name="Nuovo cliente"))
            fig.update_xaxes(tickvals=[1, 2, 3, 5, 10, 20, 30, 50])
            fig.update_layout(height=460, **LAYOUT)
            st.plotly_chart(fig)

    st.divider()
    st.subheader("Oppure carica un file CSV con più clienti")
    st.caption("Colonne richieste: id_cliente, data_iscrizione (AAAA-MM-GG), zona, num_richieste, "
               "importo_totale, giorni_ultima_richiesta, categoria_preferita.")
    file = st.file_uploader("File CSV", type="csv")
    if file is not None:
        try:
            caricati = pd.read_csv(file)
            esiti = classifica(caricati)
            st.write(f"{len(esiti)} clienti classificati su {len(caricati)} righe caricate.")
            esiti["data_iscrizione"] = esiti["data_iscrizione"].dt.date
            st.dataframe(esiti, hide_index=True, width="stretch")
            st.download_button("Scarica i risultati (CSV)", esiti.to_csv(index=False).encode(),
                               "nuovi_clienti_segmentati.csv", "text/csv")
        except (KeyError, ValueError) as e:
            st.error(f"File non valido: {e}")

# ---------------------------------------------------------------------------
# Tab 5: dati
# ---------------------------------------------------------------------------
with tab_dati:
    st.write(f"{len(dff)} clienti selezionati con i filtri correnti.")
    vista = dff.assign(data_iscrizione=dff["data_iscrizione"].dt.date)
    st.dataframe(vista, hide_index=True, width="stretch")
    st.download_button("Scarica la selezione (CSV)", vista.to_csv(index=False).encode(),
                       "clienti_selezionati.csv", "text/csv")
