# 3_app.py · Diabetes: die Webseite mit den drei Seiten aus dem Leitfaden, in der einfachsten Form, dazu zwei Seiten
# für den Demo Day: Einstieg und Modellwahl
# Links ein Menü: Einstieg, dann Daten (Seite 1), Erkenntnisse (Seite 2), Vorhersage (Seite 3, davor die Modellwahl).
# Damit nichts gescrollt werden muss, verteilen sich Seite 1 und Seite 2 auf mehrere Bildschirme.
# Start im Projektordner:  streamlit run 3_app.py
# Für Ihr Projekt: Ändern Sie jede Stelle mit ANPASSEN, der Rest darf bleiben

import sqlite3

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

FRAGE = "Wem bieten wir vor der Entlassung zusätzliche Nachsorge an?"   # ANPASSEN: Ihre Frage, wie in der README
TABELLE = "aufenthalte"                                     # ANPASSEN: Name der Tabelle in projekt.db
MERKMALE = ["age", "time_in_hospital", "num_medications"]   # ANPASSEN: wie merkmale in 2_modell.py
MINDESTENS = 20         # ANPASSEN: kleinere Gruppen zeigt die Webseite nicht (Karte 5: Gesundheitsdaten)
BEREINIGT = 5           # ANPASSEN: so viele Zeilen der Vorher-nachher-Tabelle gehören zum Bereinigen
HOEHE = 330             # Höhe der Grafiken: Filter und Grafik passen zusammen auf einen Bildschirm

st.set_page_config(page_title="Diabetes · Wiederaufnahmen", layout="wide")   # ANPASSEN: Titel im Browser-Tab


def lade_daten():
    verbindung = sqlite3.connect("app_daten/projekt.db")
    daten = pd.read_sql(f"SELECT * FROM {TABELLE}", verbindung)
    verbindung.close()
    return daten


def zahl(x, stellen=0):
    """Zahl im deutschen Format: 69990 → '69 990', 8.98 → '9,0'"""
    return f"{x:,.{stellen}f}".replace(",", " ").replace(".", ",")


# ====================================================================== Einstieg (Demo Day)
# ANPASSEN: Ihre Frage und Ihre Daten. Der Leitfaden erlaubt dafür Folien oder diese zusätzliche Seite
def seite_einstieg():
    daten = lade_daten()
    st.title(FRAGE)
    st.markdown("**Wer entscheidet was?** Das Entlassmanagement eines Krankenhauses entscheidet vor der Entlassung, "
                "wem es zusätzliche Nachsorge anbietet.")
    st.markdown("**Was sagen wir vorher?** Ob eine Person innerhalb von 30 Tagen wieder ins Krankenhaus kommt. Dafür "
                "nehmen wir drei Angaben, die bei der Entlassung feststehen: Altersgruppe, Tage im Krankenhaus und "
                "Anzahl Medikamente.")
    st.markdown("**Unsere Daten:** 101 766 Aufenthalte von Menschen mit Diabetes in 130 Krankenhäusern der USA, "
                "1999 bis 2008. Eine Zeile ist ein Aufenthalt. Wir nehmen nur den ersten Aufenthalt je Person: "
                f"{zahl(len(daten))} Menschen, davon kamen {zahl(daten['wiederaufnahme'].mean() * 100, 1)} % "
                "innerhalb von 30 Tagen wieder.")


# ====================================================================== Seite 1 · Daten
# Die Frage, das Ablaufbild und die Vorher-nachher-Tabelle; die Tabelle auf zwei Bildschirmen
def seite_ablauf():
    st.title(FRAGE)
    st.image("bilder/ablauf.png")


def seite_bereinigen():
    st.title("Vorher – nachher: bereinigt")
    st.table(pd.read_csv("app_daten/vorher_nachher.csv").iloc[:BEREINIGT], hide_index=True)


def seite_verknuepfen():
    st.title("Vorher – nachher: verknüpft und gespeichert")
    st.table(pd.read_csv("app_daten/vorher_nachher.csv").iloc[BEREINIGT:], hide_index=True)


# ====================================================================== Seite 2 · Erkenntnisse
# Drei Grafiken, je ein Bildschirm, alle mit demselben Filter. Der Titel jeder Grafik ist ein Satz mit dem Ergebnis,
# ausgerechnet aus den gefilterten Daten
# ANPASSEN: Spalte und Name des Filters, wie viele Werte zur Auswahl stehen, „Menschen“
def gefilterte_daten():
    """Filter: wohin die Menschen entlassen wurden (Text aus der zweiten Quelle), die vier häufigsten Ziele."""
    alle = lade_daten()
    ziele = alle["entlassung"].value_counts().index[:4].tolist()
    wahl = st.selectbox("Entlassen nach", ["Alle"] + ziele)
    daten = alle if wahl == "Alle" else alle[alle["entlassung"] == wahl]
    st.markdown(f"**{zahl(len(daten))} Menschen** in der Grafik")
    return daten


# ANPASSEN: Spalten, Titelsatz und Achsen für Ihren Vergleich
def seite_vergleich():
    st.title("Vergleich")
    daten = gefilterte_daten()
    # Anteil der Wiederaufnahmen je Altersgruppe: Der Mittelwert einer 0/1-Spalte ist der Anteil der Einsen
    je_alter = daten.groupby("age")["wiederaufnahme"].agg(["count", "mean"]).reset_index()
    je_alter = je_alter[je_alter["count"] >= MINDESTENS]
    je_alter["prozent"] = je_alter["mean"] * 100
    oben = je_alter.sort_values("prozent").iloc[-1]                # die Gruppe mit dem höchsten Anteil
    fig = px.bar(je_alter, x="age", y="prozent", height=HOEHE,
                 title=f"Am häufigsten kommen Menschen mit {oben['age']} Jahren wieder: {zahl(oben['prozent'], 1)} %",
                 labels={"age": "Altersgruppe in Jahren", "prozent": "Wiederaufnahmen in %"})
    st.plotly_chart(fig)


# ANPASSEN: Spalte, Klassen (nbins), Titelsatz und Achsen für Ihre Verteilung
def seite_verteilung():
    st.title("Verteilung")
    daten = gefilterte_daten()
    haelfte = daten["time_in_hospital"].median()
    fig = px.histogram(daten, x="time_in_hospital", nbins=14, height=HOEHE,
                       title=f"Die Hälfte der Menschen bleibt höchstens {zahl(haelfte)} Tage im Krankenhaus",
                       labels={"time_in_hospital": "Tage im Krankenhaus"})
    fig.update_yaxes(title="Menschen")
    st.plotly_chart(fig)


# ANPASSEN: Spalten, Titelsatz und Achsen für Ihren Zusammenhang
def seite_zusammenhang():
    st.title("Zusammenhang")
    daten = gefilterte_daten()
    # Erst mitteln, dann Punkte: mittlere Aufenthaltsdauer je Anzahl Medikamente
    je_anzahl = daten.groupby("num_medications")["time_in_hospital"].agg(["count", "mean"]).reset_index()
    je_anzahl = je_anzahl[je_anzahl["count"] >= MINDESTENS]
    # Für den Titel: Wer mehr Medikamente bekommt als die Hälfte der Menschen, gegen den Rest
    grenze = daten["num_medications"].median()
    viele = daten[daten["num_medications"] > grenze]["time_in_hospital"].mean()
    wenige = daten[daten["num_medications"] <= grenze]["time_in_hospital"].mean()
    fig = px.scatter(je_anzahl, x="num_medications", y="mean", height=HOEHE,
                     title=f"Mehr als {zahl(grenze)} Medikamente: im Mittel {zahl(viele, 1)} statt {zahl(wenige, 1)} "
                           "Tage im Krankenhaus",
                     labels={"num_medications": "Anzahl Medikamente", "mean": "Tage im Krankenhaus (Mittelwert)"})
    st.plotly_chart(fig)


# ====================================================================== Seite 3 · Vorhersage
# Davor die Modellwahl für den Demo Day. Seite 3 selbst: Eingabefelder, Vorhersage von modell.joblib, Testwerte
# ANPASSEN: Ihre Abwägung, Ihre Werte aus der Ausgabe von 2_modell.py, Ihre Begründung
def seite_modellwahl():
    st.title("Warum der Random Forest?")
    st.markdown("**Welcher Fehler wiegt schwerer?** Eine übersehene Wiederaufnahme wiegt schwerer als ein "
                "Nachsorge-Angebot zu viel. Deshalb zählt vor allem der Recall.")
    # Die Werte stehen in der Ausgabe von 2_modell.py
    st.markdown("**Kreuzvalidierung auf den Lerndaten:**\n\n"
                "- kNN (k = 5, skaliert): Recall 0,007, Precision 0,110\n"
                "- Random Forest (balanced): Recall 0,526, Precision 0,110")
    st.markdown("**Wir nehmen den Random Forest, weil** er gut die Hälfte der Wiederaufnahmen findet, kNN fast "
                "keine, bei gleicher Precision.")


# ANPASSEN: Titel, je Merkmal ein Eingabefeld, die Zeile eingabe, der Satz zur Vorhersage
def seite_vorhersage():
    daten = lade_daten()
    modell = joblib.load("app_daten/modell.joblib")
    st.title("Kommt die Person innerhalb von 30 Tagen wieder?")
    gruppen = sorted(daten["age"].unique())                         # alle Altersgruppen aus den Daten
    links, mitte, rechts = st.columns(3)                            # die Eingabefelder in einer Reihe
    alter = links.selectbox("Altersgruppe in Jahren", gruppen, index=gruppen.index("70-80"))
    tage = mitte.slider("Tage im Krankenhaus", 1, 14, 2)
    medikamente = rechts.slider("Anzahl Medikamente", 1, 80, 15)

    eingabe = pd.DataFrame([{"age": alter, "time_in_hospital": tage, "num_medications": medikamente}])
    # Die Eingabe braucht dieselben 0/1-Spalten wie beim Lernen: an die Daten anhängen, get_dummies, letzte Zeile.
    # Das passt, weil 2_modell.py die 0/1-Spalten aus denselben Zeilen gebildet hat (die Merkmale haben keine Lücken)
    X_eingabe = pd.get_dummies(pd.concat([daten[MERKMALE], eingabe])).tail(1)
    if modell.predict(X_eingabe)[0] == 1:
        st.subheader("Einschätzung: erhöhtes Risiko, zusätzliche Nachsorge anbieten")
    else:
        st.subheader("Einschätzung: kein erhöhtes Risiko erkannt")

    st.subheader("Testwerte")
    # Die Baseline sagt nie „ja“, ihre Precision fehlt: alles als Text, die Lücke als „–“
    st.table(pd.read_csv("app_daten/testwerte.csv").round(4).astype(str).fillna("–"), hide_index=True)


# ====================================================================== Menü links: Einstieg und drei Kapitel
seite = st.navigation({"": [st.Page(seite_einstieg, title="Einstieg", default=True)],      # "": ohne Kapitelname
                       "Daten": [st.Page(seite_ablauf, title="Frage und Ablauf", url_path="ablauf"),
                                 st.Page(seite_bereinigen, title="Bereinigen", url_path="bereinigen"),
                                 st.Page(seite_verknuepfen, title="Verknüpfen", url_path="verknuepfen")],
                       "Erkenntnisse": [st.Page(seite_vergleich, title="Vergleich", url_path="vergleich"),
                                        st.Page(seite_verteilung, title="Verteilung", url_path="verteilung"),
                                        st.Page(seite_zusammenhang, title="Zusammenhang", url_path="zusammenhang")],
                       "Vorhersage": [st.Page(seite_modellwahl, title="Modellwahl", url_path="modellwahl"),
                                      st.Page(seite_vorhersage, title="Einschätzung", url_path="einschaetzung")]})
seite.run()
