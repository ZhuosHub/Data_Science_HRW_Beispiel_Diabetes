# 1_daten.py · Diabetes: Rohdaten lesen, bereinigen, verknüpfen und in app_daten/projekt.db speichern
# Start im Projektordner:  python 1_daten.py
# Für Ihr Projekt: Ändern Sie jede Stelle mit ANPASSEN, der Rest darf bleiben

import os
import sqlite3

import numpy as np
import pandas as pd


def zahl(x):
    """69990 → '69 990' (Tausender mit Leerzeichen)."""
    return f"{x:,}".replace(",", " ")


# ====================================================================== 1 Lesen und verstehen
aufenthalte = pd.read_csv("daten/diabetic_data.csv")          # ANPASSEN: Ihre Datei. Eine Zeile = ein Aufenthalt

# ANPASSEN: Ihre zweite Quelle. IDS_mapping.csv hat drei Tabellen untereinander. Wir brauchen die zweite,
# die Codes der Entlassung: Kopfzeile in Zeile 11, darunter 30 Zeilen
entlassungen = pd.read_csv("daten/IDS_mapping.csv", skiprows=10, nrows=30)

aufenthalte_roh = aufenthalte.copy()      # Zustand vorher, für die Vorher-nachher-Tabelle

# ANPASSEN: Verstehen. Was ist eine Zeile, wie viele gibt es, welche Datentypen, wo fehlen Werte?
print(f"{zahl(len(aufenthalte))} Aufenthalte von {zahl(aufenthalte['patient_nbr'].nunique())} Personen, "
      f"{aufenthalte.shape[1]} Spalten")
print(aufenthalte.dtypes.value_counts().to_string())             # Zahlen- und Textspalten
fragezeichen_je_spalte = (aufenthalte == "?").sum()              # „?“ steht für unbekannt
print(fragezeichen_je_spalte[fragezeichen_je_spalte > 0].to_string())
leer_je_spalte = aufenthalte.isna().sum()                        # „None“ in zwei Laborspalten liest pandas als leer
print(leer_je_spalte[leer_je_spalte > 0].to_string())
print()

# ====================================================================== 2 Bereinigen
# ANPASSEN: mindestens drei Änderungen von Ihrer Karte, je Änderung ein Schritt wie hier
# 2.1 „?“ steht für einen fehlenden Wert, z. B. in race, weight, payer_code und medical_specialty
aufenthalte = aufenthalte.replace("?", np.nan)

# 2.2 Zielgröße: Wiederaufnahme innerhalb von 30 Tagen. 1 = ja („<30“), 0 = nein („>30“ oder „NO“)
aufenthalte["wiederaufnahme"] = (aufenthalte["readmitted"] == "<30").astype(int)

# 2.3 Altersgruppe ohne Klammern: „[70-80)“ wird „70-80“, lesbar in Grafiken und im Eingabefeld
aufenthalte["age"] = aufenthalte["age"].str.replace("[", "").str.replace(")", "")

# 2.4 Wer verstorben oder ins Hospiz entlassen ist, kann nicht wiederkommen.
#     Die Codes stehen in IDS_mapping.csv: 11, 19, 20 und 21 „Expired …“, 13 und 14 „Hospice …“
aufenthalte = aufenthalte[~aufenthalte["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
zeilen_ohne_tod_hospiz = len(aufenthalte)

# 2.5 Nur der erste Aufenthalt je Person, sonst zählt eine Person mehrfach.
#     Die Aufenthalte einer Person stehen in ihrer zeitlichen Reihenfolge (encounter_id steigt)
aufenthalte = aufenthalte.drop_duplicates("patient_nbr")

# ====================================================================== 3 Verknüpfen
# ANPASSEN: Ihre zweite Quelle verknüpfen, danach mit assert die Zeilenzahl prüfen
# Code der Entlassung übersetzen, z. B. 1 → „Discharged to home“
entlassungen = entlassungen.rename(columns={"description": "entlassung"})
zeilen = len(aufenthalte)
aufenthalte = aufenthalte.merge(entlassungen, on="discharge_disposition_id", how="left", validate="many_to_one")
assert len(aufenthalte) == zeilen       # keine Zeile verloren, keine doppelt

# ANPASSEN: nur die Spalten, die Grafiken und Modell brauchen
daten = aufenthalte[["age", "time_in_hospital", "num_medications", "entlassung", "wiederaufnahme"]]

# ====================================================================== 4 Vorher-nachher-Tabelle
# ANPASSEN: je Änderung eine Zeile, zum Schluss die ganze Tabelle vorher und nachher
fragezeichen = (aufenthalte_roh == "?").sum().sum()
fehlend_vorher = aufenthalte_roh.isna().sum().sum() + fragezeichen     # „None“ (leer gelesen) und „?“
ja = daten["wiederaufnahme"].mean() * 100
vorher_nachher = pd.DataFrame([
    {"änderung": "„?“ als fehlender Wert", "spalte": "race, weight, payer_code u. a.",
     "vorher": f"{zahl(fragezeichen)} × „?“", "nachher": f"{zahl(fragezeichen)} fehlend",
     "warum": "„?“ heißt: unbekannt"},
    {"änderung": "Zielgröße 1 = ja, 0 = nein", "spalte": "wiederaufnahme aus readmitted",
     "vorher": "NO, >30, <30", "nachher": f"1 = ja: {ja:.1f} %".replace(".", ","),
     "warum": "gefragt ist nur: innerhalb von 30 Tagen"},
    {"änderung": "Altersgruppe ohne Klammern", "spalte": "age",
     "vorher": "[70-80)", "nachher": "70-80", "warum": "lesbar in Grafik und Eingabefeld"},
    {"änderung": "Verstorbene und ins Hospiz Entlassene entfernt", "spalte": "discharge_disposition_id",
     "vorher": f"{zahl(len(aufenthalte_roh))} Zeilen", "nachher": f"{zahl(zeilen_ohne_tod_hospiz)} Zeilen",
     "warum": "sie können nicht wiederkommen"},
    {"änderung": "nur der erste Aufenthalt je Person", "spalte": "patient_nbr",
     "vorher": f"{zahl(zeilen_ohne_tod_hospiz)} Zeilen", "nachher": f"{zahl(len(daten))} Zeilen",
     "warum": "jede Person zählt einmal"},
    {"änderung": "Entlassung als Text", "spalte": "entlassung aus discharge_disposition_id",
     "vorher": "Code, z. B. 1", "nachher": "Text, z. B. Discharged to home",
     "warum": "für den Filter bei den Erkenntnissen"},
    {"änderung": "nur nötige Spalten", "spalte": "alle",
     "vorher": f"{aufenthalte_roh.shape[1]} Spalten", "nachher": f"{daten.shape[1]} Spalten",
     "warum": "Grafiken und Modell brauchen nur diese"},
    {"änderung": "ganze Tabelle", "spalte": "alle",
     "vorher": f"{zahl(len(aufenthalte_roh))} Zeilen, {zahl(fehlend_vorher)} fehlend",
     "nachher": f"{zahl(len(daten))} Zeilen, {zahl(daten.isna().sum().sum())} fehlend",
     "warum": "vorher: „?“ und „None“ (nicht gemessen); nachher: Entlassung „NULL“ (Code 18)"},
])

# ====================================================================== 5 Speichern
os.makedirs("app_daten", exist_ok=True)
vorher_nachher.to_csv("app_daten/vorher_nachher.csv", index=False)

verbindung = sqlite3.connect("app_daten/projekt.db")
# ANPASSEN: Name der Tabelle, derselbe in 2_modell.py und 3_app.py
daten.to_sql("aufenthalte", verbindung, if_exists="replace", index=False)
verbindung.close()

print(vorher_nachher.to_string(index=False))
print(f"gespeichert: app_daten/projekt.db, Tabelle aufenthalte mit {zahl(len(daten))} Zeilen · "
      f"app_daten/vorher_nachher.csv")
