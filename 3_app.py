# 3_app.py · Diabetes: Webseite für den Demo Day
# Links ein Menü mit vier Kapiteln: Einstieg, Daten, Erkenntnisse, Vorhersage. Jede Seite passt auf einen Bildschirm,
# wie eine Folie: Oben steht der Satz, den man dazu sagt, darunter die Grafik, die Tabelle oder die Eingabe.
# Start im Projektordner:  streamlit run 3_app.py

import sqlite3

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

FRAGE = "Wem bieten wir vor der Entlassung zusätzliche Nachsorge an?"   # die Frage des Projekts, wie in der README
TABELLE = "aufenthalte"                                     # der Name der Tabelle in projekt.db
MERKMALE = ["age", "time_in_hospital", "num_medications"]   # wie in 2_modell.py
GEWAEHLT = "Random Forest (balanced)"                       # das Modell in modell.joblib, Name wie in testwerte.csv
MINDESTENS = 20         # Gesundheitsdaten: Anteile und Mittelwerte nur für Gruppen ab 20 Menschen
BEREINIGT = 5           # die ersten fünf Zeilen der Vorher-nachher-Tabelle gehören zum Bereinigen (1_daten.py, 2)

GRAU = "#b4b4b4"        # alles, was nur zum Vergleich da ist
ROT = "#b03a2e"         # das, worauf es ankommt
SCHRIFT = 16            # Schriftgröße in den Grafiken, gut lesbar am Beamer
HOEHE = 330             # Höhe der Grafiken: Überschrift, Filter und Grafik passen zusammen auf einen Bildschirm

st.set_page_config(page_title="Diabetes · Wiederaufnahmen", layout="wide", initial_sidebar_state="expanded")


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


# ====================================================================== Kapitel Einstieg (Zusatz für den Demo Day)
# Statt Folien: zwei Seiten für den Einstieg, die Frage und die Daten
def seite_frage():
    st.title(FRAGE)
    st.markdown("**Für wen:** das Entlassmanagement eines Krankenhauses · "
                "**Vorhersage:** Kommt eine Person mit Diabetes innerhalb von 30 Tagen wieder?")
    links, rechts = st.columns(2, gap="large")
    with links.container(border=True):
        st.subheader("Bei der Entlassung bekannt")
        st.markdown("- Altersgruppe\n- Tage im Krankenhaus\n- Anzahl Medikamente")
    with rechts.container(border=True):
        st.subheader("Das sagen wir vorher")
        st.markdown("Wiederaufnahme innerhalb von 30 Tagen: **ja** oder **nein**")
    st.info("**Zum Beispiel:** eine Person zwischen 70 und 80, zwei Tage im Krankenhaus, 15 Medikamente. "
            "Bieten wir ihr zusätzliche Nachsorge an?")


def seite_datensatz():
    ganz = pd.read_csv("app_daten/vorher_nachher.csv").iloc[-1]["vorher"]    # letzte Zeile: die ganze Tabelle vorher,
    zeilen, fehlend = ganz.split(", ")                                       # „101 766 Zeilen, 374 017 fehlend“
    st.title("Eine Zeile ist ein Aufenthalt im Krankenhaus")
    links, mitte, rechts = st.columns(3)
    links.metric("Aufenthalte, 1999 bis 2008", zeilen.replace(" Zeilen", ""))
    mitte.metric("fehlende Werte", fehlend.replace(" fehlend", ""))
    rechts.metric("Krankenhäuser in den USA", "130")               # laut Beschreibung der Daten bei UCI
    st.markdown("- **Quelle:** UCI Machine Learning Repository, Lizenz CC BY 4.0\n"
                "- **Spalten:** Altersgruppe, Tage im Krankenhaus, Medikamente, Diagnosen, Codes wie die Entlassung\n"
                "- **Zweite Quelle:** `IDS_mapping.csv` übersetzt die Codes der Entlassung in Text\n"
                "- **Lücken:** „?“ steht für unbekannt, am häufigsten beim Gewicht\n"
                "- **Achtung:** Eine Person kann mehrere Aufenthalte haben")


# ====================================================================== Kapitel Daten (im Leitfaden Seite 1)
# Seite 1 zeigt laut Leitfaden die Frage, das Ablaufbild und die Vorher-nachher-Tabelle. Die Frage steht hier noch
# einmal, damit das Kapitel auch ohne den Einstieg vollständig ist. Die Tabelle steht auf zwei Seiten, damit jede auf
# einen Bildschirm passt
def seite_ablauf():
    st.title("Von den Rohdaten zur Webseite")
    st.markdown(f"**Unsere Frage:** {FRAGE}")
    st.image("bilder/ablauf.png")


def seite_bereinigen():
    st.title("Was wir bereinigt haben")
    st.table(pd.read_csv("app_daten/vorher_nachher.csv").iloc[:BEREINIGT], hide_index=True)


def seite_verknuepfen():
    st.title("Was wir verknüpft und gespeichert haben")
    st.table(pd.read_csv("app_daten/vorher_nachher.csv").iloc[BEREINIGT:], hide_index=True)


# ====================================================================== Kapitel Erkenntnisse (im Leitfaden Seite 2)
# Je Grafik eine Seite. Der Satz mit dem Ergebnis ist die Überschrift der Seite (Schritt 6: Titel = Ergebnis).
# Die Überschrift hängt vom Filter ab; deshalb hält st.empty() oben ihren Platz frei, bis sie feststeht
def gefilterte_menschen():
    """Filter unter der Überschrift: wohin die Menschen entlassen wurden, die vier häufigsten Ziele."""
    alle = lade_daten()
    ziele = alle["entlassung"].value_counts().index[:4].tolist()
    filter_spalte, anzahl_spalte = st.columns([1, 2], vertical_alignment="bottom")
    with filter_spalte:
        wahl = st.selectbox("Entlassen nach", ["Alle"] + ziele)
    daten = alle if wahl == "Alle" else alle[alle["entlassung"] == wahl]
    with anzahl_spalte:
        st.markdown(f"**{zahl(len(daten))} Menschen** in der Grafik. Anteile und Mittelwerte nur für Gruppen ab "
                    f"{MINDESTENS} Menschen.")
    return daten


def seite_vergleich():
    ueberschrift = st.empty()
    daten = gefilterte_menschen()
    # Vergleich: Anteil der Wiederaufnahmen je Altersgruppe
    insgesamt = daten["wiederaufnahme"].mean() * 100
    je_alter = daten.groupby("age").agg(menschen=("wiederaufnahme", "count"),
                                        quote=("wiederaufnahme", "mean")).reset_index()
    je_alter = je_alter[je_alter["menschen"] >= MINDESTENS]
    je_alter["quote"] = je_alter["quote"] * 100
    oben = je_alter.loc[je_alter["quote"].idxmax()]
    ueberschrift.title(f"Am häufigsten kommen Menschen mit {oben['age']} Jahren wieder: "
                       f"{zahl(oben['quote'], 1)} %")
    fig = px.bar(je_alter, x="age", y="quote",
                 labels={"age": "Altersgruppe in Jahren", "quote": "Wiederaufnahmen in %"})
    fig.update_traces(marker_color=[ROT if a == oben["age"] else GRAU for a in je_alter["age"]],
                      texttemplate="%{y:.1f} %", textposition="outside", cliponaxis=False)   # Wert am Balken
    fig.add_hline(y=insgesamt, line_dash="dash", line_color="#555555", line_width=2,
                  annotation_text=f"insgesamt {zahl(insgesamt, 1)} %", annotation_position="top left")
    fig.update_yaxes(range=[0, je_alter["quote"].max() * 1.2])            # Platz für die Werte oben
    fig.update_layout(font_size=SCHRIFT, separators=", ", height=HOEHE, margin_t=10)
    st.plotly_chart(fig)


def seite_verteilung():
    ueberschrift = st.empty()
    daten = gefilterte_menschen()
    # Verteilung: Tage im Krankenhaus
    haelfte = daten["time_in_hospital"].median()
    ueberschrift.title(f"Die Hälfte der Menschen bleibt höchstens {zahl(haelfte)} Tage im Krankenhaus")
    fig = px.histogram(daten, x="time_in_hospital", labels={"time_in_hospital": "Tage im Krankenhaus"})
    fig.update_traces(xbins=dict(start=0.5, end=14.5, size=1), marker_color=GRAU)   # ein Balken je ganzer Tag
    fig.update_yaxes(title_text="Menschen", tickformat=",",                 # oben Platz für die Beschriftung
                     range=[0, daten["time_in_hospital"].value_counts().max() * 1.2])
    fig.add_vline(x=haelfte, line_color=ROT, line_width=3, annotation_text=f"Hälfte: {zahl(haelfte)} Tage",
                  annotation_font_color=ROT)
    fig.update_layout(font_size=SCHRIFT, separators=", ", height=HOEHE, margin_t=10)
    st.plotly_chart(fig)


def seite_zusammenhang():
    ueberschrift = st.empty()
    daten = gefilterte_menschen()
    # Zusammenhang: mittlere Aufenthaltsdauer je Anzahl Medikamente. Die Mittelwerte in der Überschrift kommen aus
    # allen Menschen, auch aus den kleinen Gruppen; geteilt wird am Median der Anzahl Medikamente
    je_anzahl = daten.groupby("num_medications").agg(menschen=("time_in_hospital", "count"),
                                                     tage=("time_in_hospital", "mean")).reset_index()
    je_anzahl = je_anzahl[je_anzahl["menschen"] >= MINDESTENS]
    grenze = daten["num_medications"].median()
    viele = daten[daten["num_medications"] > grenze]["time_in_hospital"].mean()
    wenige = daten[daten["num_medications"] <= grenze]["time_in_hospital"].mean()
    ueberschrift.title(f"Mehr als {zahl(grenze)} Medikamente: im Mittel {zahl(viele, 1)} statt {zahl(wenige, 1)} "
                       "Tage im Krankenhaus")
    fig = px.scatter(je_anzahl, x="num_medications", y="tage",
                     labels={"num_medications": "Anzahl Medikamente", "tage": "Tage (Mittelwert)"})
    fig.update_traces(marker_color=ROT, marker_size=9)
    fig.add_vline(x=grenze, line_dash="dash", line_color="#555555", line_width=2,
                  annotation_text=f"{zahl(grenze)} Medikamente", annotation_position="top right")
    fig.update_layout(font_size=SCHRIFT, separators=", ", height=HOEHE, margin_t=40)
    st.plotly_chart(fig)


# ====================================================================== Kapitel Vorhersage (im Leitfaden Seite 3)
def seite_modellwahl():
    daten = lade_daten()
    testwerte = pd.read_csv("app_daten/testwerte.csv")
    gewaehlt = testwerte[testwerte["Modell"] == GEWAEHLT].iloc[0]
    knn = testwerte[testwerte["Modell"].str.startswith("kNN")].iloc[0]
    st.title(f"Wir nehmen den {GEWAEHLT}")
    links, rechts = st.columns(2, gap="large")
    with links:
        st.subheader("Testwerte")
        anzeige = testwerte.copy()
        for spalte in ["Precision", "Recall"]:
            anzeige[spalte] = anzeige[spalte].map(lambda x: "–" if pd.isna(x) else zahl(x, 3))
        st.table(anzeige, hide_index=True)
        st.markdown("Getestet mit 20 % der Menschen, zufällig gezogen.")
    with rechts:
        st.subheader("Warum?")
        st.markdown("- Welcher Fehler wiegt schwerer? Wer wiederkommt und übersehen wird, bekommt keine Nachsorge. "
                    "Deshalb zählt vor allem der Recall.\n"
                    f"- Recall: Der Random Forest erkennt {zahl(gewaehlt['Recall'] * 100)} % derer, die wiederkamen, "
                    f"kNN {zahl(knn['Recall'] * 100, 1)} %, die Baseline niemanden.\n"
                    f"- Precision: Von den Menschen, die er markiert, kamen {zahl(gewaehlt['Precision'] * 100, 1)} % "
                    f"wieder, unter allen Menschen {zahl(daten['wiederaufnahme'].mean() * 100, 1)} %. Die Einschätzung "
                    "ist also grob.")


def seite_einschaetzung():
    daten = lade_daten()
    modell = lade_modell()
    st.title("Kommt die Person innerhalb von 30 Tagen wieder?")
    # Die drei Eingabefelder stehen oben in einer Reihe: So hat die Auswahlliste der Altersgruppen darunter Platz
    gruppen = sorted(daten["age"].dropna().unique())                # alle Altersgruppen aus den Daten
    links, mitte, rechts = st.columns(3)
    alter = links.selectbox("Altersgruppe in Jahren", gruppen, index=gruppen.index("70-80"))
    tage = mitte.slider("Tage im Krankenhaus", 1, 14, 2)
    medikamente = rechts.slider("Anzahl Medikamente", 1, 80, 15)

    eingabe = pd.DataFrame([{"age": alter, "time_in_hospital": tage, "num_medications": medikamente}])
    # Die Eingabe braucht dieselben 0/1-Spalten wie beim Lernen: an die Daten anhängen, get_dummies, letzte Zeile.
    # Das passt, weil 2_modell.py die 0/1-Spalten aus denselben Zeilen gebildet hat (die Merkmale haben keine Lücken)
    X_eingabe = pd.get_dummies(pd.concat([daten[MERKMALE], eingabe])).tail(1)
    antwort = modell.predict(X_eingabe)[0]

    gruppe = daten[daten["age"] == alter]
    if antwort == 1:                                             # darunter das Ergebnis
        st.warning("**Erhöhtes Risiko:** zusätzliche Nachsorge anbieten")
    else:
        st.success("**Kein erhöhtes Risiko erkannt:** Nachsorge wie üblich")
    st.markdown(f"Zum Vergleich: In der Altersgruppe {alter} kamen "
                f"{zahl(gruppe['wiederaufnahme'].mean() * 100, 1)} % innerhalb von 30 Tagen wieder. "
                "Die Einschätzung kommt aus nur drei Angaben und ist grob.")


# ====================================================================== Menü links: vier Kapitel mit ihren Seiten
seite = st.navigation({"Einstieg": [st.Page(seite_frage, title="Frage", default=True),
                                    st.Page(seite_datensatz, title="Datensatz", url_path="datensatz")],
                       "Daten": [st.Page(seite_ablauf, title="Ablauf", url_path="ablauf"),
                                 st.Page(seite_bereinigen, title="Bereinigen", url_path="bereinigen"),
                                 st.Page(seite_verknuepfen, title="Verknüpfen", url_path="verknuepfen")],
                       "Erkenntnisse": [st.Page(seite_vergleich, title="Vergleich", url_path="vergleich"),
                                        st.Page(seite_verteilung, title="Verteilung", url_path="verteilung"),
                                        st.Page(seite_zusammenhang, title="Zusammenhang", url_path="zusammenhang")],
                       "Vorhersage": [st.Page(seite_modellwahl, title="Modellwahl", url_path="modellwahl"),
                                      st.Page(seite_einschaetzung, title="Einschätzung", url_path="einschaetzung")]},
                      expanded=True)
seite.run()
