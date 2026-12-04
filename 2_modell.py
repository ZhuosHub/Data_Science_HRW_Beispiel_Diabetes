# 2_modell.py · Diabetes: Wiederaufnahme vorhersagen – mit Kreuzvalidierung auf den Lerndaten ein Modell wählen,
# dann zwei Modelle und die Baseline einmal auf den Testdaten messen, das Modell und die Testwerte speichern
# Start im Projektordner (nach 1_daten.py):  python 2_modell.py
# Für Ihr Projekt: Ändern Sie jede Stelle mit ANPASSEN, der Rest darf bleiben

import sqlite3

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

verbindung = sqlite3.connect("app_daten/projekt.db")
daten = pd.read_sql("SELECT * FROM aufenthalte", verbindung)     # ANPASSEN: Name der Tabelle
verbindung.close()

# ---------- wie in der Vorlage für Schritt 7 (Praktikum W8) ----------
ziel = "wiederaufnahme"                                     # ANPASSEN: die Spalte, die vorhergesagt wird
merkmale = ["age", "time_in_hospital", "num_medications"]   # ANPASSEN: die Eingabefelder der Vorhersage
positiv = 1                                                 # ANPASSEN: die gesuchte Klasse, 1 = ja (1_daten.py, 2.2)
# ANPASSEN: Ausgeschlossen ist laut Karte nur readmitted selbst – diese Spalte steht gar nicht in projekt.db

daten = daten.dropna(subset=merkmale + [ziel])          # Zeilen mit fehlenden Werten fallen weg
X = pd.get_dummies(daten[merkmale])                     # Textspalten (hier die Altersgruppe) werden zu 0/1-Spalten
y = daten[ziel]
# ANPASSEN: so trennen, wie Ihre Karte sagt. Hier zufällig, denn es gibt kein Datum. stratify=y: Lern- und
# Testdaten haben denselben Anteil „ja“. Zeitlich trennen: vor X = … nach der Zeit sortieren (sort_values),
# hier shuffle=False statt stratify=y, unten cv=TimeSeriesSplit(n_splits=5), TimeSeriesSplit oben importieren
X_lernen, X_testen, y_lernen, y_testen = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y)
print(f"{len(X_lernen)} Zeilen zum Lernen, {len(X_testen)} zum Testen, zufällig und geschichtet geteilt")
print()

# class_weight="balanced": Wiederaufnahmen sind selten, so zählt jedes „ja“ beim Lernen mehr. Sonst sagt der
# Random Forest fast immer „nein“ (W10). max_depth=8 hält modell.joblib klein (3 MB statt 38 MB)
# kNN misst Abstände, deshalb vorher skalieren: Sonst zählen die Medikamente (bis 81) mehr als die Tage (bis 14)
modelle = {"kNN (k = 5, skaliert)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
           "Random Forest (balanced)": RandomForestClassifier(max_depth=8, class_weight="balanced", random_state=0),
           "Baseline (häufigste Klasse)": DummyClassifier(strategy="most_frequent")}

# ---------- wählen (W9): Kreuzvalidierung auf den Lerndaten, die Testdaten bleiben liegen ----------
# ANPASSEN: Ihre Abwägung. Zeitlich getrennt: cv=TimeSeriesSplit(n_splits=5) statt cv=5
# Welcher Fehler wiegt schwerer? Eine übersehene Wiederaufnahme wiegt schwerer als ein Nachsorge-Angebot zu viel.
# Deshalb zählt der Recall
for name in ["kNN (k = 5, skaliert)", "Random Forest (balanced)"]:
    recall = cross_val_score(modelle[name], X_lernen, y_lernen, cv=5, scoring="recall")
    precision = cross_val_score(modelle[name], X_lernen, y_lernen, cv=5, scoring="precision")
    print(f"{name:28s} Kreuzvalidierung  Precision: {precision.mean():.3f}   Recall: {recall.mean():.3f}")
print()
# ANPASSEN: Ihre Wahl und warum. Gewählt: der Random Forest. Er findet gut die Hälfte der Wiederaufnahmen,
# kNN fast keine, bei gleicher Precision

# ---------- einmal testen: die Modelle und die Baseline, an der Wahl ändert das nichts ----------
ergebnisse = []
for name, model in modelle.items():
    model.fit(X_lernen, y_lernen)                        # lernen, mit allen Lerndaten
    geraten = model.predict(X_testen)                    # die Testdaten vorhersagen
    recall = recall_score(y_testen, geraten, pos_label=positiv)
    if (geraten == positiv).sum() == 0:
        precision, text = float("nan"), "- (sagt nie „ja“)"
    else:
        precision = precision_score(y_testen, geraten, pos_label=positiv)
        text = f"{precision:.3f}"
    ergebnisse.append({"Modell": name, "Precision": precision, "Recall": recall})
    print(f"{name:28s} Test              Precision: {text}   Recall: {recall:.3f}")
testwerte = pd.DataFrame(ergebnisse)                     # die Tabelle der Testwerte

# ---------- speichern (W10) ----------
testwerte.to_csv("app_daten/testwerte.csv", index=False)
joblib.dump(modelle["Random Forest (balanced)"], "app_daten/modell.joblib")   # ANPASSEN: Ihr gewähltes Modell
print()
print("gespeichert: app_daten/modell.joblib (Random Forest) · app_daten/testwerte.csv")
