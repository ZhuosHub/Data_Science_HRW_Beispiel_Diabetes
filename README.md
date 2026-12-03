# Diabetes: Wem bieten wir vor der Entlassung zusätzliche Nachsorge an?

Beispielprojekt zum Kurs Data Science (Karte 5, Klassifikation): So sieht ein fertiger Projektordner mit Webseite aus.

## Frage

Für das Entlassmanagement eines Krankenhauses: **Wem bieten wir vor der Entlassung zusätzliche Nachsorge an?**
Vorhergesagt wird schon bei der Entlassung, ob eine Person mit Diabetes innerhalb von 30 Tagen wieder ins
Krankenhaus kommt (`wiederaufnahme`, ja oder nein, Klassifikation).

## Daten

- **Quelle:** „Diabetes 130-US Hospitals for Years 1999–2008“ aus dem UCI Machine Learning Repository,
  `archive.ics.uci.edu/dataset/296`, DOI `10.24432/C5230J`, Lizenz CC BY 4.0. Die beiden Dateien des Downloads liegen
  unverändert in `daten/`.
- **Rohdaten:** `diabetic_data.csv`, eine Zeile ist ein Aufenthalt im Krankenhaus. 101 766 Aufenthalte von 71 518
  Personen in 130 US-Krankenhäusern, 1999 bis 2008; eine Person kann mehrere Aufenthalte haben. 50 Spalten: 13 mit
  ganzen Zahlen, darunter Codes wie `discharge_disposition_id`, und 37 mit Text; auch das Alter ist Text, eine Gruppe
  wie „[70-80)“. Fehlende Werte stehen als „?“ darin, am häufigsten bei `weight` (98 569), `medical_specialty`
  (49 949) und `payer_code` (40 256). In zwei Laborspalten steht „None“ für „nicht gemessen“; pandas liest das als
  fehlenden Wert (NaN).
- **Zweite Quelle:** `IDS_mapping.csv` aus demselben Download. Darin stehen drei Tabellen untereinander; wir nehmen
  die Codes der Entlassung und verknüpfen sie über `discharge_disposition_id`.
- **Ergebnis von `1_daten.py`:** Tabelle `aufenthalte` in `app_daten/projekt.db`, eine Zeile je Person mit ihrem
  ersten Aufenthalt, 69 990 Zeilen, 5 Spalten. Verstorbene und ins Hospiz Entlassene sind entfernt: Sie können nicht
  wiederkommen. 9,0 % dieser Menschen kamen innerhalb von 30 Tagen wieder. Was beim Bereinigen geändert wurde, steht
  in `app_daten/vorher_nachher.csv` und auf der Webseite im Kapitel Daten.

## Ablaufbild

![Ablauf](bilder/ablauf.png)

## Ergebnis

- **Modell:** Random Forest mit `class_weight="balanced"`, höchstens 8 Ebenen tief, damit `modell.joblib` klein
  bleibt (3 MB). Lern- und Testdaten sind zufällig getrennt, mit gleichem Anteil „ja“ (geschichtet), denn es gibt
  kein Datum: gelernt mit 55 992 Personen, getestet mit 13 998.
- **Testwerte:** Random Forest Recall 0,522 und Precision 0,109; kNN (k = 5) Recall 0,006 und Precision 0,070;
  Baseline (immer „nein“) Recall 0, eine Precision hat sie nicht, weil sie nie „ja“ sagt.
- **Für die Frage:** Welcher Fehler wiegt schwerer? Eine übersehene Wiederaufnahme wiegt schwerer als ein
  Nachsorge-Angebot zu viel, deshalb zählt vor allem der Recall. Der Random Forest erkennt gut die Hälfte der
  Menschen, die wiederkommen, kNN fast niemanden, die Baseline niemanden. Allerdings markiert er auch viele, die
  nicht wiederkommen: Von den Markierten kommen 10,9 % wieder, kaum mehr als die 9,0 % insgesamt. Aus drei Angaben
  gelingt also nur eine grobe Einschätzung. Bietet das Entlassmanagement allen Markierten Nachsorge an, erreicht es
  gut die Hälfte derer, die wiederkommen, spricht aber auch viele an, die sie nicht bräuchten. Am häufigsten kommen
  Menschen mit 80 bis 90 Jahren wieder, 10,8 %.

## Screenshots

Die Webseite hat links ein Menü mit vier Kapiteln, in der Reihenfolge des Vortrags: **Einstieg** (Zusatz für den
Demo Day), **Daten**, **Erkenntnisse** und **Vorhersage**; die letzten drei sind die Seiten 1 bis 3 aus dem
Leitfaden. Jede Seite passt im Vollbild (Taste F11) auf einen Bildschirm mit 1280 × 720 Pixeln, wie eine Folie. Es
sind Gesundheitsdaten, deshalb zeigt die Webseite Anteile und Mittelwerte nur für Gruppen ab 20 Menschen.

![Kapitel Daten](bilder/seite1.png)
![Kapitel Erkenntnisse](bilder/seite2.png)
![Kapitel Vorhersage](bilder/seite3.png)

## Start

Alle Befehle im Ordner dieses Projekts ausführen, denn die Pfade im Code sind relativ. Getestet mit Python 3.12
und 3.14 unter Windows.

```
python -m pip install -r requirements.txt
python 1_daten.py
python 2_modell.py
streamlit run 3_app.py
```

`1_daten.py` schreibt `projekt.db` und `vorher_nachher.csv`, `2_modell.py` schreibt `modell.joblib` und
`testwerte.csv`; jedes Programm läuft unter einer Minute. Die fertigen Dateien liegen schon in `app_daten/`: Wer nur
die Webseite sehen will, startet gleich mit `streamlit run 3_app.py`. Findet der Rechner `streamlit` nicht, hilft
`python -m streamlit run 3_app.py`.

Die Versionen in `requirements.txt` sind die, mit denen `modell.joblib` gespeichert wurde; `python -m pip freeze`
zeigt sie an. Nicht in der Abgabe verlangt: das Kapitel Einstieg (für den Demo Day), `.streamlit/config.toml`
(größere Schrift für den Beamer, keine Knöpfe für Entwickler) und `.gitignore` (nur für GitHub).

## KI

Code und Texte dieses Beispiels hat ein KI-Assistent (Claude) geschrieben, nach den Vorgaben des Kurses. Die Zahlen
auf der Webseite rechnet der Code selbst aus. Die Zahlen in dieser README stammen aus den Ausgaben von `1_daten.py`
und `2_modell.py` und von der Webseite; 130 Krankenhäuser und 1999 bis 2008 aus der Beschreibung bei UCI.
