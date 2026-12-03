# 2_modell.py · Diabetes: Wiederaufnahme vorhersagen – zwei Modelle und die Baseline auf Testdaten vergleichen,
# ein Modell und die Testwerte speichern
# Start im Projektordner (nach 1_daten.py):  python 2_modell.py

import sqlite3

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

verbindung = sqlite3.connect("app_daten/projekt.db")
daten = pd.read_sql("SELECT * FROM aufenthalte", verbindung)
verbindung.close()

# ---------- wie in der Vorlage für Schritt 7 (Praktikum W8) ----------
ziel = "wiederaufnahme"                                     # die Spalte, die vorhergesagt wird
merkmale = ["age", "time_in_hospital", "num_medications"]   # die Eingabefelder der Vorhersage
positiv = 1                                                 # die gesuchte Klasse: 1 = ja (aus 1_daten.py, 2.2)
# Ausgeschlossen ist laut Karte nur readmitted selbst – diese Spalte steht gar nicht in projekt.db

daten = daten.dropna(subset=merkmale + [ziel])          # Zeilen mit fehlenden Werten fallen weg
X = pd.get_dummies(daten[merkmale])                     # Textspalten (hier die Altersgruppe) werden zu 0/1-Spalten
y = daten[ziel]
# Zufällig trennen, denn es gibt kein Datum. Geschichtet (stratify=y): Lern- und Testdaten haben denselben Anteil
# „ja“ wie alle Daten. Steht auf der Karte „zeitlich trennen“: wie in der Vorlage nach der Zeit sortieren,
# shuffle=False und ohne stratify (so im Taxi-Beispiel)
X_lernen, X_testen, y_lernen, y_testen = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y)
print(f"{len(X_lernen)} Zeilen zum Lernen, {len(X_testen)} zum Testen, zufällig und geschichtet geteilt")
print()

# Wiederaufnahmen sind selten. class_weight="balanced" zählt jedes „ja“ beim Lernen so viel mehr,
# dass beide Klassen gleich wichtig sind – sonst sagt der Random Forest fast immer „nein“ (W10).
# max_depth=8: höchstens 8 Ebenen je Baum, so bleibt modell.joblib klein (3 MB statt 38 MB)
# kNN misst Abstände, deshalb vorher skalieren: Sonst zählen die Medikamente (bis 81) mehr als die Tage (bis 14)
modelle = {"kNN (k = 5, skaliert)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
           "Random Forest (balanced)": RandomForestClassifier(max_depth=8, class_weight="balanced", random_state=0),
           "Baseline (häufigste Klasse)": DummyClassifier(strategy="most_frequent")}

ergebnisse = []
for name, model in modelle.items():
    model.fit(X_lernen, y_lernen)                        # lernen
    geraten = model.predict(X_testen)                    # die Testdaten vorhersagen
    recall = recall_score(y_testen, geraten, pos_label=positiv)
    if (geraten == positiv).sum() == 0:
        precision, text = float("nan"), "- (sagt nie „ja“)"
    else:
        precision = precision_score(y_testen, geraten, pos_label=positiv)
        text = f"{precision:.3f}"
    ergebnisse.append({"Modell": name, "Precision": precision, "Recall": recall})
    print(f"{name:28s} Precision: {text}   Recall: {recall:.3f}")
testwerte = pd.DataFrame(ergebnisse)                     # die Tabelle der Testwerte

# ---------- speichern (W10) ----------
testwerte.to_csv("app_daten/testwerte.csv", index=False)
# Gewählt: der Random Forest. Welcher Fehler wiegt schwerer? Eine übersehene Wiederaufnahme wiegt schwerer als ein
# Nachsorge-Angebot zu viel. Deshalb zählt der Recall, und den höchsten hat der Random Forest
joblib.dump(modelle["Random Forest (balanced)"], "app_daten/modell.joblib")
print()
print("gespeichert: app_daten/modell.joblib (Random Forest) · app_daten/testwerte.csv")
