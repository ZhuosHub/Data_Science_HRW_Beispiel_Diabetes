# Diabetes: Wem bieten wir vor der Entlassung zusätzliche Nachsorge an?

Beispielprojekt zum Kurs Data Science (Karte 5, Klassifikation). Die Webseite zeigt mit Absicht nur, was der
Leitfaden verlangt, dazu zwei Seiten für den Demo Day: Einstieg und Modellwahl.

## Frage

Für das Entlassmanagement eines Krankenhauses: **Wem bieten wir vor der Entlassung zusätzliche Nachsorge an?**
Vorhergesagt wird bei der Entlassung, ob eine Person mit Diabetes innerhalb von 30 Tagen wieder ins Krankenhaus
kommt (`wiederaufnahme`, ja oder nein).

## Daten

- **Quelle:** UCI Machine Learning Repository, „Diabetes 130-US Hospitals for Years 1999–2008“,
  `archive.ics.uci.edu/dataset/296`, Lizenz CC BY 4.0. Beide Dateien liegen unverändert in `daten/`.
- **Rohdaten:** `diabetic_data.csv`. Eine Zeile ist ein Aufenthalt im Krankenhaus; 101 766 Zeilen, 50 Spalten
  (13 mit Zahlen, 37 mit Text). Fehlende Werte stehen als „?“ darin, vor allem bei `weight`, `medical_specialty` und
  `payer_code`.
- **Zweite Quelle:** `IDS_mapping.csv` aus demselben Download übersetzt den Code der Entlassung
  (`discharge_disposition_id`) in Text.
- **Nach `1_daten.py`:** Tabelle `aufenthalte` in `app_daten/projekt.db`, eine Zeile je Person (ihr erster
  Aufenthalt): 69 990 Zeilen, 5 Spalten. 9,0 % kamen innerhalb von 30 Tagen wieder.

## Ablaufbild

![Ablauf](bilder/ablauf.png)

## Ergebnis

- **Wir nehmen den Random Forest, weil** er in der Kreuzvalidierung auf den Lerndaten gut die Hälfte der
  Wiederaufnahmen findet (Recall 0,526), kNN fast keine (0,007), bei gleicher Precision (je 0,110). Auf den Recall
  kommt es an, denn eine übersehene Wiederaufnahme wiegt schwerer als ein Nachsorge-Angebot zu viel.
- **Testwerte:** Random Forest Recall 0,522 und Precision 0,109; kNN Recall 0,006 und Precision 0,070; Baseline
  (immer „nein“) Recall 0 und keine Precision, weil sie nie „ja“ sagt.
- **Für die Frage:** Nachsorge für alle Markierten erreicht gut die Hälfte derer, die wiederkommen. Von den Markierten
  kommen aber nur 10,9 % wieder, kaum mehr als die 9,0 % insgesamt. Aus drei Angaben gelingt nur eine grobe
  Einschätzung.

## Screenshots

Links im Menü stehen der Einstieg, die drei Seiten aus dem Leitfaden und vor der Einschätzung die Modellwahl. Seite 1
und 2 verteilen sich auf mehrere Bildschirme. Es sind Gesundheitsdaten, deshalb zeigen die Grafiken Anteile und
Mittelwerte nur für Gruppen ab 20 Menschen.

![Seite 1, Daten](bilder/seite1.png)
![Seite 2, Erkenntnisse](bilder/seite2.png)
![Seite 3, Vorhersage](bilder/seite3.png)

## Start

Im Projektordner ausführen, denn die Pfade im Code sind relativ:

```
python -m pip install -r requirements.txt
python 1_daten.py
python 2_modell.py
streamlit run 3_app.py
```

Zum Anschauen genügen die erste und die letzte Zeile, die Ergebnisse liegen schon in `app_daten/`. Findet der
Rechner `streamlit` nicht: `python -m streamlit run 3_app.py`. Getestet mit Python 3.12 und 3.14 unter Windows. Die
Versionen in `requirements.txt` sind die, mit denen `modell.joblib` gespeichert wurde. Nicht verlangt sind
`.streamlit/config.toml` (größere Schrift) und `.gitignore`.

## KI

Code und Texte hat ein KI-Assistent (Claude) nach den Vorgaben des Kurses geschrieben. Die Zahlen stammen aus den
Ausgaben der Programme, nicht von der KI.
