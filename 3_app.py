# 3_app.py · Diabetes: Webseite mit Einstieg und drei Seiten – Daten, Erkenntnisse, Vorhersage
# Start im Projektordner:  streamlit run 3_app.py

import sqlite3

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

TABELLE = "aufenthalte"                                     # der Name der Tabelle in projekt.db
MERKMALE = ["age", "time_in_hospital", "num_medications"]   # wie in 2_modell.py
GEWAEHLT = "Random Forest (balanced)"                       # das Modell in modell.joblib, Name wie in testwerte.csv
MINDESTENS = 20         # Gesundheitsdaten: Anteile und Mittelwerte nur für Gruppen ab 20 Menschen

GRAU = "#b4b4b4"        # alles, was nur zum Vergleich da ist
ROT = "#b03a2e"         # das, worauf es ankommt
SCHRIFT = 16            # Schriftgröße in den Grafiken, gut lesbar am Beamer

st.set_page_config(page_title="Diabetes · Wiederaufnahmen", layout="wide")


@st.cache_data              # nur einmal lesen, nicht bei jedem Klick
def lade_daten():
    verbindung = sqlite3.connect("app_daten/projekt.db")
    daten = pd.read_sql(f"SELECT * FROM {TABELLE}", verbindung)
    verbindung.close()
    return daten


@st.cache_resource          # das Modell nur einmal laden
def lade_modell():
    return joblib.load("app_daten/modell.joblib")


def zahl(x, stellen=0):
    """Zahl im deutschen Format: 69990 → '69 990', 8.98 → '9,0'"""
    return f"{x:,.{stellen}f}".replace(",", " ").replace(".", ",")


# ====================================================================== Einstieg für den Demo Day (Zusatz)
# Statt Folien: eine zusätzliche Seite für den Einstieg, mit der Frage und drei Zahlen zu den Daten
def seite_einstieg():
    daten = lade_daten()
    st.title("Wem bieten wir vor der Entlassung zusätzliche Nachsorge an?")
    st.markdown("**Für wen:** das Entlassmanagement eines Krankenhauses")
    st.write("")
    links, mitte, rechts = st.columns(3)
    with links:
        st.metric("Menschen mit Diabetes", zahl(len(daten)))
    with mitte:
        st.metric("in 30 Tagen wieder im Krankenhaus", f"{zahl(daten['wiederaufnahme'].mean() * 100, 1)} %")
    with rechts:
        st.metric("Angaben für die Vorhersage", str(len(MERKMALE)))
    st.write("")
    st.markdown("**Daten:** Aufenthalte in 130 Krankenhäusern in den USA, 1999 bis 2008. "
                "Wir nehmen von jeder Person nur den ersten Aufenthalt.")
    st.markdown("**Ziel:** Schon bei der Entlassung einschätzen, wer bald wiederkommt – aus Altersgruppe, "
                "Tagen im Krankenhaus und Anzahl der Medikamente.")
    st.markdown("**Gleich zeigen wir:** 1 Daten · 2 Erkenntnisse · 3 Vorhersage")


# ====================================================================== Seite 1 · Daten
def seite_daten():
    daten = lade_daten()
    st.title("Wem bieten wir vor der Entlassung zusätzliche Nachsorge an?")
    st.markdown(f"**Für wen:** das Entlassmanagement eines Krankenhauses · "
                f"**Daten:** {zahl(len(daten))} Menschen mit Diabetes, von jeder Person der erste Aufenthalt "
                f"in einem von 130 US-Krankenhäusern, 1999 bis 2008 · "
                f"**Vorhersage:** Kommt die Person innerhalb von 30 Tagen wieder? (ja oder nein)")
    st.subheader("Ablauf")
    st.image("bilder/ablauf.png", width=1000)
    st.subheader("Vorher – nachher")
    st.table(pd.read_csv("app_daten/vorher_nachher.csv"), hide_index=True)


# ====================================================================== Seite 2 · Erkenntnisse
def seite_erkenntnisse():
    alle = lade_daten()
    st.title("Erkenntnisse")

    # Filter: wohin die Menschen entlassen wurden, die vier häufigsten Ziele
    ziele = alle["entlassung"].value_counts().index[:4].tolist()
    filter_spalte, anzahl_spalte = st.columns([1, 2], vertical_alignment="bottom")
    with filter_spalte:
        wahl = st.selectbox("Entlassen nach", ["Alle"] + ziele)
    daten = alle if wahl == "Alle" else alle[alle["entlassung"] == wahl]
    with anzahl_spalte:
        st.markdown(f"**{zahl(len(daten))} Menschen** in den Grafiken. Anteile und Mittelwerte nur für Gruppen ab "
                    f"{MINDESTENS} Menschen.")
    insgesamt = daten["wiederaufnahme"].mean() * 100

    links, rechts = st.columns(2, gap="large")
    with links:
        # Vergleich: Anteil der Wiederaufnahmen je Altersgruppe
        je_alter = daten.groupby("age").agg(menschen=("wiederaufnahme", "count"),
                                            quote=("wiederaufnahme", "mean")).reset_index()
        je_alter = je_alter[je_alter["menschen"] >= MINDESTENS]
        je_alter["quote"] = je_alter["quote"] * 100
        oben = je_alter.loc[je_alter["quote"].idxmax()]
        fig = px.bar(je_alter, x="age", y="quote",
                     title=f"Am häufigsten kommen Menschen mit {oben['age']} Jahren wieder:<br>"
                           f"{zahl(oben['quote'], 1)} %, insgesamt {zahl(insgesamt, 1)} %",
                     labels={"age": "Altersgruppe in Jahren", "quote": "Wiederaufnahmen in %"})
        fig.update_traces(marker_color=[ROT if a == oben["age"] else GRAU for a in je_alter["age"]],
                          texttemplate="%{y:.1f} %", textposition="outside", cliponaxis=False)   # Wert am Balken
        fig.add_hline(y=insgesamt, line_dash="dash", line_color="#555555", line_width=2,
                      annotation_text=f"insgesamt {zahl(insgesamt, 1)} %", annotation_position="top left")
        fig.update_yaxes(range=[0, je_alter["quote"].max() * 1.2])            # Platz für die Werte oben
        fig.update_layout(font_size=SCHRIFT, separators=", ", height=640)
        st.plotly_chart(fig)

    with rechts:
        # Verteilung: Tage im Krankenhaus
        haelfte = daten["time_in_hospital"].median()
        fig = px.histogram(daten, x="time_in_hospital",
                           title=f"Die Hälfte der Menschen bleibt höchstens {zahl(haelfte)} Tage im Krankenhaus",
                           labels={"time_in_hospital": "Tage im Krankenhaus"})
        fig.update_traces(xbins=dict(start=0.5, end=14.5, size=1), marker_color=GRAU)   # ein Balken je ganzer Tag
        fig.update_yaxes(title_text="Menschen", tickformat=",",                 # oben Platz für die Beschriftung
                         range=[0, daten["time_in_hospital"].value_counts().max() * 1.2])
        fig.add_vline(x=haelfte, line_color=ROT, line_width=3, annotation_text=f"Hälfte: {zahl(haelfte)} Tage",
                      annotation_font_color=ROT)
        fig.update_layout(font_size=SCHRIFT, separators=", ", height=310)
        st.plotly_chart(fig)

        # Zusammenhang: mittlere Aufenthaltsdauer je Anzahl Medikamente. Die Mittelwerte im Titel kommen aus allen
        # Menschen, geteilt am Median der Anzahl Medikamente
        je_anzahl = daten.groupby("num_medications").agg(menschen=("time_in_hospital", "count"),
                                                         tage=("time_in_hospital", "mean")).reset_index()
        je_anzahl = je_anzahl[je_anzahl["menschen"] >= MINDESTENS]
        grenze = daten["num_medications"].median()
        viele = daten[daten["num_medications"] > grenze]["time_in_hospital"].mean()
        wenige = daten[daten["num_medications"] <= grenze]["time_in_hospital"].mean()
        fig = px.scatter(je_anzahl, x="num_medications", y="tage",
                         title=f"Mit mehr als {zahl(grenze)} Medikamenten im Mittel {zahl(viele, 1)} Tage "
                               f"im Krankenhaus,<br>mit {zahl(grenze)} oder weniger {zahl(wenige, 1)} Tage",
                         labels={"num_medications": "Anzahl Medikamente", "tage": "Tage (Mittelwert)"})
        fig.update_traces(marker_color=ROT, marker_size=9)
        fig.add_vline(x=grenze, line_dash="dash", line_color="#555555", line_width=2,
                      annotation_text=f"{zahl(grenze)} Medikamente", annotation_position="top right")
        fig.update_layout(font_size=SCHRIFT, separators=", ", height=310)
        st.plotly_chart(fig)


# ====================================================================== Seite 3 · Vorhersage
def seite_vorhersage():
    daten = lade_daten()
    modell = lade_modell()
    testwerte = pd.read_csv("app_daten/testwerte.csv")
    st.title("Vorhersage: Kommt die Person innerhalb von 30 Tagen wieder?")
    st.write("Eine grobe Einschätzung aus drei Angaben, die bei der Entlassung feststehen.")

    links, rechts = st.columns(2, gap="large")
    with links:
        st.subheader("Angaben bei der Entlassung")
        gruppen = sorted(daten["age"].dropna().unique())                # alle Altersgruppen aus den Daten
        alter = st.selectbox("Altersgruppe in Jahren", gruppen, index=gruppen.index("70-80"))
        tage = st.slider("Tage im Krankenhaus", 1, 14, 2)
        medikamente = st.slider("Anzahl Medikamente", 1, 80, 15)

    eingabe = pd.DataFrame([{"age": alter, "time_in_hospital": tage, "num_medications": medikamente}])
    # Die Eingabe braucht dieselben 0/1-Spalten wie beim Lernen: an die Daten anhängen, get_dummies, letzte Zeile.
    # Das passt, weil 2_modell.py die 0/1-Spalten aus denselben Zeilen gebildet hat (die Merkmale haben keine Lücken)
    X_eingabe = pd.get_dummies(pd.concat([daten[MERKMALE], eingabe])).tail(1)
    antwort = modell.predict(X_eingabe)[0]

    gewaehlt = testwerte[testwerte["Modell"] == GEWAEHLT].iloc[0]
    gruppe = daten[daten["age"] == alter]
    with rechts:
        st.subheader("Einschätzung")
        if antwort == 1:
            st.warning("**Erhöhtes Risiko:** zusätzliche Nachsorge anbieten")
        else:
            st.success("**Kein erhöhtes Risiko erkannt:** Nachsorge wie üblich")
        st.write(f"Zum Vergleich: In der Altersgruppe {alter} kamen "
                 f"{zahl(gruppe['wiederaufnahme'].mean() * 100, 1)} % innerhalb von 30 Tagen wieder.")
        st.subheader("Testwerte")
        anzeige = testwerte.copy()
        for spalte in ["Precision", "Recall"]:
            anzeige[spalte] = anzeige[spalte].map(lambda x: "–" if pd.isna(x) else zahl(x, 3))
        st.table(anzeige, hide_index=True)
        st.write(f"Recall: Von allen, die wirklich wiederkamen, erkennt das Modell "
                 f"{zahl(gewaehlt['Recall'] * 100)} %. Precision: Von den Menschen mit „erhöhtem Risiko“ kamen "
                 f"{zahl(gewaehlt['Precision'] * 100, 1)} % wieder, unter allen Menschen "
                 f"{zahl(daten['wiederaufnahme'].mean() * 100, 1)} %. Die Einschätzung ist also grob.")
        st.write("Getestet mit 20 % der Menschen, zufällig gezogen; gelernt mit den übrigen 80 %.")


# ====================================================================== Navigation: Einstieg und drei Seiten
seite = st.navigation([st.Page(seite_einstieg, title="Einstieg", default=True),
                       st.Page(seite_daten, title="Daten", url_path="daten"),
                       st.Page(seite_erkenntnisse, title="Erkenntnisse", url_path="erkenntnisse"),
                       st.Page(seite_vorhersage, title="Vorhersage", url_path="vorhersage")],
                      position="top")
seite.run()
