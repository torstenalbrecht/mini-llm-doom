[English](README.md) · **Deutsch**

# mini·llm doom

Eine Variante der mini·llm, die **Doom und Doom II spielt und dabei lernt**.
Gleiche Transformer-Bauweise wie das Text-Modell, aber die Tokens sind keine
Buchstaben, sondern Bildausschnitte des Spiels.

```
Spielbild 320×240 ─► 64×48 + Bewegungsbild ─► 48 Kacheln (8×8) = 48 Tokens
                                                  + Zustands-Token (Gesundheit, Munition, letzte Aktion)
                                                  + CLS-Token (der "Entscheider")
          ─► 3 Transformer-Layer (4 Heads, Breite 128)
          ─► Wahrscheinlichkeiten für 11 Aktionen  +  Erwartung (wie gut ist die Lage?)
```

Grundversion: **638.092 Parameter, 2,55 MB**.

## Start

```bash
docker compose up -d --build      # oder: podman compose up -d --build
# → http://localhost:8000
```

Lokal ohne Container:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd backend && uvicorn app:app --port 8000
```

### Doom oder Freedoom?

ViZDoom bringt **Freedoom 1 und 2** mit (freie Ersatz-Spieldaten mit denselben
Kartennamen). Wer Doom/Doom II besitzt, legt `doom.wad` bzw. `doom2.wad` in den
Ordner `wads/`. Dann werden automatisch die Originale verwendet. Oben im
Dashboard steht, welche Datei gerade läuft.

## Das Dashboard

**Steuerung (oben)**
- **Spiel:** Doom (E1M1 … E4M9) oder Doom II (MAP01 … MAP32), Karte, Schwierigkeit
- **▶ Start / ⏸ Pause**
- **Lernen an/aus:** Aus = das Modell spielt nur mit seinem aktuellen Stand und
  verändert sich nicht (gut zum Vorführen eines gespeicherten Stands).
- **Tempo:** 1× (Echtzeit), 4× oder Max (so schnell die CPU kann, ~100 Entscheidungen/s
  auf 2 Kernen ≈ 11× Echtzeit). Bei Max wird das Bild auf 25 fps gedrosselt.
- **💾 Speichern:** sichert Modell, Optimizer-Zustand und Lernverlauf unter einem Namen
- **Laden / ✕:** gespeicherten Stand laden oder löschen
- **↺ Anfangszustand:** setzt alles auf das untrainierte Modell zurück (immer dieselben
  Startgewichte, Seed 1234). Optional mit anderer Architektur, auch über 5 MB.

**Spiel (links)**
- Live-Bild mit gewählter Aktion und Belohnungs-Ereignissen
- **Blick des Modells:** Bernstein-Overlay zeigt, welche Bildbereiche mehr
  Aufmerksamkeit bekommen
- Was das Modell wirklich sieht: 64×48-Bild, Bewegungsbild, Aufmerksamkeitskarte

**Gehirn (rechts)**
- **Entscheidung:** Wahrscheinlichkeit jeder Aktion, Erwartung (Value), Unsicherheit
- **Aufmerksamkeit je Layer und Head:** 12 kleine Karten, in denen man sieht,
  wie sich Heads mit der Zeit spezialisieren
- **Lernen:** Belohnung pro Episode (mit gleitendem Schnitt), PPO-Kennzahlen
- **Letzte Episoden:** Ende (tot / Zeit / Level geschafft), Gegner, Erkundung

## Wie es lernt

Reinforcement Learning mit **PPO** (Proximal Policy Optimization):
nach je 256 Spielschritten wird geschaut, welche Aktionen *besser liefen als
erwartet*. Diese werden wahrscheinlicher, die anderen unwahrscheinlicher, in kleinen,
begrenzten Schritten.

Belohnungen (in `backend/doomenv.py` → `REWARDS` anpassbar):

| Ereignis | Belohnung |
|---|---|
| Gegner besiegt | +1,0 |
| Schaden am Gegner | +0,01 je Punkt |
| neues Kartenfeld erkundet | +0,04 |
| Gegenstand / Geheimraum | +0,1 / +0,5 |
| Level geschafft | +5,0 |
| eigener Schaden | −0,01 je Punkt |
| Tod | −1,0 |
| jeder Schritt | −0,001 |

Eine Episode endet bei Tod, Levelende oder nach 2 Minuten Spielzeit.

## Realistische Erwartungen

Das Modell startet bei null: Es weiß nicht, was eine Wand, ein Gegner oder eine
Tür ist. Erwartbarer Verlauf auf einer CPU:

1. **Erste Minuten:** zappelt zufällig, dreht sich, läuft gegen Wände.
2. **Nach ~15–60 Minuten:** bevorzugt Vorwärtsbewegung, erkundet mehr, schießt
   häufiger in Richtung Gegner.
3. **Nach Stunden:** stabileres Erkunden und Kämpfen auf der trainierten Karte.

Ein komplettes Level zu schaffen (Türen, Schalter, Schlüssel) ist für ein Modell
ohne Gedächtnis sehr schwer und eher die Ausnahme. Tipps:
- Auf **einer** Karte trainieren und Zwischenstände speichern
- Schwierigkeit 1–2 wählen, damit es nicht ständig stirbt
- Mehr CPU-Kerne über `TORCH_THREADS`

## Dateien

```
backend/
  doomenv.py  ViZDoom-Umgebung: WAD-Erkennung, Aktionen, Belohnungen, Bildaufbereitung
  model.py    DoomGPT – Transformer auf Bild-Tokens, mit Attention-Trace
  agent.py    Spiel- und Lernschleife (PPO), Speichern/Laden/Zurücksetzen
  app.py      FastAPI: REST-Steuerung + WebSocket-Livestream (/ws)
frontend/     Dashboard (reines HTML/JS)
checkpoints/  gespeicherte Spielstände
wads/         optional: doom.wad, doom2.wad
```

Hinweis: Das Dashboard hat keine Anmeldung. Öffentlich erreichbar nur hinter
einem Login (z. B. Keycloak über einen Reverse Proxy).
