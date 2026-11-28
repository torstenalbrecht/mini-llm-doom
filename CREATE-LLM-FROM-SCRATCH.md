# mini·llm – ein eigenes Sprachmodell von Grund auf programmieren

Nov 24, 2026 · @T

## Überblick: was wir bauen

Wir bauen ein GPT-artiges Sprachmodell mit 858.880 Parametern (3,4 MB), das Text Byte für Byte fortsetzt. Dazu kommen ein Trainingsprogramm, ein Webserver und drei Oberflächen: Chat, Inspector und Training. Am Ende liest du jede Zeile des Modells selbst geschrieben, ohne fertige LLM-Bibliothek. PyTorch liefert nur Grundbausteine wie Matrixmultiplikation und automatische Ableitungen.

Das Prinzip ist bei kleinen und großen Modellen gleich: Das Modell bekommt eine Folge von Tokens und schätzt für jedes mögliche nächste Token eine Wahrscheinlichkeit. Beim Training vergleicht es diese Schätzung mit dem echten nächsten Token und korrigiert seine Gewichte ein kleines Stück. Beim Generieren zieht es ein Token aus der Verteilung, hängt es an und wiederholt das.

Der Weg durch das Modell in einem Satz pro Station:

1. **Tokenizer:** Text wird zu Zahlen, hier zu UTF-8-Bytes (0–255).
2. **Embedding:** Jede Zahl wird zu einem Vektor mit 128 Werten, plus ein Vektor für die Position.
3. **4 Transformer-Blöcke:** Attention mischt Information zwischen Positionen, ein MLP verarbeitet jede Position einzeln.
4. **Ausgabe:** Der letzte Vektor wird zurück auf 256 Werte projiziert, Softmax macht daraus Wahrscheinlichkeiten.
5. **Sampling:** Ein Byte wird gezogen und an den Text gehängt.

&#91;embedded content: Aufbau der mini·llm · vom Text zum nächsten Byte\]

Der Kern sind die vier Transformer-Blöcke, alles davor übersetzt Text in Vektoren, alles danach zurück in ein Byte. Beim Training endet der Weg im Loss statt im Sampling.

Die Größe ist bewusst auf 5 MB begrenzt. So trainiert das Modell in rund 30 Minuten auf einem normalen Prozessor, und jeder Zwischenschritt bleibt sichtbar. Später (Schritt 11) heben wir die Grenze per Option auf.

Die Dokumentation folgt der Reihenfolge, in der man das Projekt am besten selbst schreibt. Jeder Schritt endet mit einem kleinen Test, damit Fehler früh auffallen.

## Voraussetzungen und Projektstruktur

Du brauchst Python 3.11 oder neuer, PyTorch (CPU reicht) und FastAPI. Eine Grafikkarte ist nicht nötig. Gute Python-Kenntnisse und ein Grundverständnis von Vektoren und Matrizen helfen, Mathematik-Vorwissen darüber hinaus nicht.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install fastapi "uvicorn[standard]" python-multipart
```

Die CPU-Variante von PyTorch ist etwa 200 MB groß, die CUDA-Variante über 2 GB.

Die Projektstruktur trennt Modell, Training und Server, damit jeder Teil einzeln testbar bleibt:

```
mini-llm/
  backend/
    model.py      Tokenizer, Modell, Speichern/Laden, Größenschätzung
    engine.py     Generieren (Sampling) und Trace-Daten für den Inspector
    trainer.py    Training in einem Hintergrund-Thread
    train_cli.py  Training über die Kommandozeile
    app.py        FastAPI: REST + WebSockets
  frontend/       index.html (Chat), inspector.html, train.html, style.css, common.js
  data/           Trainingstexte (.txt)
  models/         Checkpoints (.pt)
```

Als Startkorpus eignet sich *Tiny Shakespeare* (1,1 MB, gemeinfrei) aus dem GitHub-Repository karpathy/char-rnn. Für Deutsch eignen sich gemeinfreie Texte von Project Gutenberg, zum Beispiel Faust oder Grimms Märchen.

## Schritt 1: Der Tokenizer

Unser Tokenizer zerlegt Text in UTF-8-Bytes, das Vokabular hat also genau 256 Einträge. Große Modelle nutzen Byte-Pair-Encoding mit 50.000 bis 200.000 Tokens, die ganze Wortteile abbilden. Für ein Lernprojekt hat der Byte-Tokenizer drei Vorteile:

- **Kein Training nötig:** Der Tokenizer ist sofort fertig und ändert sich nie.
- **Jeder Text funktioniert:** Umlaute, Emojis und Code werden ohne Sonderfälle verarbeitet. Ein Modell kann deshalb später auf beliebigen Texten weitertrainiert werden.
- **Kleines Vokabular:** Die Embedding-Tabelle hat nur 256 × 128 = 32.768 Werte. Mit 50.000 Tokens wären es 6,4 Millionen, weit über dem 5-MB-Budget.

Der Preis: Das Modell muss Rechtschreibung Buchstabe für Buchstabe lernen, und ein Umlaut belegt zwei Tokens. Bei 256 Bytes Kontext passen damit nur etwa 40 Wörter in das „Gedächtnis“.

```python
def encode(text: str) -> list[int]:
    return list(text.encode("utf-8", errors="replace"))

def decode(ids: list[int]) -> str:
    # errors="replace": unvollständige Byte-Folgen werden zu � statt abzustürzen
    return bytes(ids).decode("utf-8", errors="replace")

def token_label(i: int) -> str:
    """Lesbare Anzeige eines Bytes für die Visualisierung."""
    if i == 10: return "⏎"
    if i == 32: return "␣"
    if 33 <= i < 127: return chr(i)
    return f"<{i:02X}>"   # z. B. <C3> als erstes Byte von ä
```

**Test:** `encode("ä")` ergibt `[195, 164]`, und `decode(encode("Hallo Wält"))` liefert den Originaltext zurück.

## Schritt 2: Trainingsdaten und Batches

Das gesamte Korpus wird einmal in einen langen Tensor aus Byte-Zahlen geladen, 90 % zum Training und 10 % zur Kontrolle. Ein Trainingsbeispiel ist ein zufälliger Ausschnitt von 256 Bytes. Das Ziel ist derselbe Ausschnitt, um eine Position verschoben: An jeder Stelle soll das Modell das nächste Byte vorhersagen.

```python
import torch

raw = open("data/shakespeare.txt", "rb").read()
data = torch.tensor(list(raw), dtype=torch.long)
n = int(len(data) * 0.9)
train, val = data[:n], data[n:]

def get_batch(d, batch_size=32, block_size=256):
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x, y   # beide: [32, 256]
```

Ein Ausschnitt liefert damit 256 Trainingsaufgaben auf einmal. Bei „ROMEO:“ lauten sie: nach „R“ kommt „O“, nach „RO“ kommt „M“, nach „ROM“ kommt „E“ und so weiter. Die kausale Maske in Schritt 4 sorgt dafür, dass das Modell dabei nicht in die Zukunft schauen kann.

Die Kontrolldaten am Ende des Texts sieht das Modell nie beim Lernen. Steigt ihr Fehler, während der Trainingsfehler weiter sinkt, lernt das Modell auswendig statt zu verallgemeinern (Overfitting).

**Test:** `x[0, 1:]` und `y[0, :-1]` müssen identisch sein.

## Schritt 3: Embeddings für Token und Position

Ein Embedding ist eine Nachschlagetabelle: Byte 82 („R“) bekommt Zeile 82, einen lernbaren Vektor mit 128 Zahlen. Am Anfang sind diese Zahlen zufällig. Im Training wandern ähnliche Zeichen zusammen, etwa Vokale oder Satzzeichen.

Attention allein weiß nicht, in welcher Reihenfolge Tokens stehen. Deshalb addieren wir einen zweiten Vektor, der nur von der Position (0–255) abhängt. Auch er wird gelernt.

```python
import torch.nn as nn
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 256
    block_size: int = 256   # Kontextlänge in Bytes
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1

tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # 256 × 128
pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)   # 256 × 128

# idx: [B, T] Byte-Zahlen
pos = torch.arange(T)
x = tok_emb(idx) + pos_emb(pos)   # [B, T, 128]
```

Ab hier ist jede Position ein Vektor mit 128 Werten, der Form `[Batch, Zeit, Kanäle]` = `[B, T, C]`. Diese Form behält der Datenstrom durch alle Blöcke bei.

In der Konfiguration stecken alle Stellschrauben der Größe. `n_embd` (Breite) und `n_layer` (Tiefe) bestimmen die Parameterzahl fast allein (Schritt 6).

## Schritt 4: Kausale Multi-Head-Self-Attention

Attention ist der Teil, in dem Positionen Information austauschen: Jedes Token entscheidet, welche früheren Tokens für seine Vorhersage wichtig sind. Dazu erzeugt jede Position drei Vektoren:

- **Query (q):** „Wonach suche ich?“
- **Key (k):** „Was biete ich an?“
- **Value (v):** „Was gebe ich weiter, wenn man mich auswählt?“

Das Skalarprodukt von q mit allen k ergibt eine Punktzahl pro Paar. Softmax macht daraus Gewichte, die sich zu 1 summieren. Die Ausgabe ist der gewichtete Mittelwert der v-Vektoren.

```latex
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V
```

Die Division durch die Wurzel von d\_k (hier 32) hält die Punktzahlen klein, sonst würde Softmax fast immer nur ein Token wählen. M ist die **kausale Maske**: Sie setzt alle Punktzahlen für spätere Positionen auf minus unendlich. Ohne sie könnte das Modell beim Training einfach das nächste Byte ablesen.

**Multi-Head** heißt: Die 128 Kanäle werden in 4 Köpfe zu je 32 aufgeteilt, die unabhängig rechnen. Ein Kopf kann so auf das vorige Zeichen achten, ein anderer auf den Anfang des Worts oder der Zeile.

```python
import math
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # q, k, v in einem Schritt
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size),
                             persistent=False)

    def forward(self, x, want_attn=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        hs = C // self.n_head
        # [B, T, C] -> [B, Heads, T, hs]
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        if not want_attn:   # schneller Pfad fürs Training
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                    dropout_p=self.drop.p if self.training else 0.0)
            att = None
        else:               # langsamer Pfad, liefert die Gewichte für den Inspector
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)   # Köpfe wieder zusammen
        return self.drop(self.proj(y)), att
```

Die zwei Pfade rechnen dasselbe. `scaled_dot_product_attention` ist nur schneller und speichert die Gewichtsmatrix nicht, die wir fürs Visualisieren brauchen.

**Test:** Bei `want_attn=True` muss jede Zeile von `att` die Summe 1 haben, und alles oberhalb der Diagonale muss 0 sein.

## Schritt 5: Der Transformer-Block

Ein Block besteht aus Attention und einem kleinen neuronalen Netz (MLP), jeweils mit LayerNorm davor und einer Residual-Verbindung drumherum. Vier solcher Blöcke hintereinander bilden das Modell.

- **LayerNorm** bringt jeden Vektor auf Mittelwert 0 und Streuung 1. Das hält die Zahlen in einem stabilen Bereich, egal wie tief das Netz ist.
- **Residual-Verbindung** (`x = x + ...`): Jeder Block addiert nur eine Korrektur auf den Datenstrom, statt ihn zu ersetzen. Gradienten fließen dadurch ungehindert bis zu den ersten Schichten zurück.
- **MLP:** Zwei lineare Schichten mit GELU dazwischen, die mittlere viermal so breit (512). Hier verarbeitet jede Position für sich, was Attention eingesammelt hat.

Attention verteilt Information also zwischen Positionen, das MLP verarbeitet sie an jeder Position.

```python
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x, want_attn=False):
        a, att = self.attn(self.ln1(x), want_attn)
        x = x + a                      # Residual 1
        m = self.mlp(self.ln2(x))
        x = x + m                      # Residual 2
        return x, att, m
```

Die Norm steht *vor* Attention und MLP (Pre-LN), wie bei GPT-2. Diese Variante trainiert stabiler als die ursprüngliche Post-LN-Anordnung und braucht weniger Feintuning der Lernrate.

**Dropout** (10 %) schaltet im Training zufällig Werte ab. Das bremst Auswendiglernen, was bei nur 1 MB Text spürbar hilft. Bei der Generierung ist es automatisch aus (`model.eval()`).

## Schritt 6: Das komplette Modell und seine Größe

Das Modell setzt die Teile zusammen: Embeddings, vier Blöcke, eine letzte LayerNorm und eine Ausgabeschicht auf 256 Werte. Der Kniff **Weight-Tying** nutzt für die Ausgabeschicht dieselbe Matrix wie für das Token-Embedding. Das spart 32.768 Parameter, und Ein- und Ausgabe sprechen dieselbe „Sprache“.

```python
class TinyGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight      # Weight-Tying
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)    # kleine Startwerte
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T)))
        for blk in self.blocks:
            x, _, _ = blk(x)
        logits = self.head(self.ln_f(x))          # [B, T, 256]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, 256), targets.view(-1))
        return logits, loss
```

So verteilen sich die 858.880 Parameter. Bei 4 Bytes pro Parameter (float32) sind das 3,44 MB:

| Teil | Rechnung | Parameter |
| --- | --- | --- |
| Token-Embedding | 256 × 128 | 32.768 |
| Positions-Embedding | 256 × 128 | 32.768 |
| Attention je Block | 128 × 384 + 384 + 128 × 128 + 128 | 66.048 |
| MLP je Block | 128 × 512 + 512 + 512 × 128 + 128 | 131.712 |
| LayerNorms je Block | 2 × 256 | 512 |
| 4 Blöcke zusammen | 4 × 198.272 | 793.088 |
| Letzte LayerNorm | 2 × 128 | 256 |
| Ausgabe (geteilt mit Token-Embedding) | – | 0 |
| **Summe** |  | **858.880** |

Faustregel: Ein Block kostet etwa 12 × n\_embd² Parameter. Doppelte Breite heißt also rund vierfache Größe, ein zusätzlicher Layer rund 200.000 Parameter mehr.

Die Größe lässt sich vorab schätzen, ohne Speicher zu belegen: Auf dem Gerät `meta` baut PyTorch nur die Form des Modells.

```python
def estimate_bytes(cfg) -> int:
    with torch.device("meta"):
        m = TinyGPT(cfg)
    return sum(p.numel() for p in m.parameters()) * 4
```

**Test:** `TinyGPT(GPTConfig())` muss 858.880 Parameter haben. Ein untrainiertes Modell hat einen Loss von etwa ln(256) = 5,55, also reines Raten.

## Schritt 7: Training

Training ist eine Schleife aus vier Zeilen: Batch holen, Loss berechnen, Gradienten rückwärts berechnen, Gewichte anpassen. Mit 2.000 Schritten auf Tiny Shakespeare sinkt der Kontroll-Loss von 5,55 auf 1,56. Das dauert auf 2 CPU-Kernen knapp 30 Minuten.

Der **Loss** ist die Kreuzentropie: der negative Logarithmus der Wahrscheinlichkeit, die das Modell dem richtigen Byte gegeben hat. Gibt es dem richtigen Byte 50 %, ist der Loss 0,69. Bei 1 % ist er 4,6.

```python
model = TinyGPT(GPTConfig())
opt = torch.optim.AdamW(model.parameters(), lr=3e-3,
                        weight_decay=0.1, betas=(0.9, 0.99))
steps, warmup = 2000, 100

def lr_at(it):
    if it < warmup:                            # sanft hochfahren
        return 3e-3 * (it + 1) / warmup
    r = (it - warmup) / (steps - warmup)       # dann per Kosinus absenken
    return 3e-3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r)))

model.train()
for it in range(steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(it)
    x, y = get_batch(train)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # Ausreißer kappen
    opt.step()
```

Die wichtigsten Entscheidungen:

- **AdamW** passt die Schrittweite für jeden Parameter einzeln an. `weight_decay` zieht Gewichte leicht Richtung 0 und bremst Auswendiglernen.
- **Warmup** (100 Schritte): Am Anfang sind die Gradienten wild. Eine kleine Lernrate verhindert, dass das Modell gleich zu Beginn kippt.
- **Kosinus-Abfall:** Gegen Ende werden die Schritte kleiner, damit sich das Modell in einem guten Minimum einpendelt. Die Lernrate fällt auf 10 % des Startwerts.
- **Gradient-Clipping** auf 1,0 fängt einzelne extreme Batches ab.

Alle 100 bis 500 Schritte misst eine **Evaluation** den Loss auf Trainings- und Kontrolldaten, mit `torch.no_grad()` und `model.eval()`:

```python
@torch.no_grad()
def evaluate():
    model.eval()
    out = {}
    for name, d in (("train", train), ("val", val)):
        out[name] = sum(model(*get_batch(d))[1].item() for _ in range(8)) / 8
    model.train()
    return out
```

**Speichern:** Der Checkpoint enthält Konfiguration und Gewichte. Die geteilte Ausgabematrix lassen wir weg und stellen die Verknüpfung beim Laden wieder her.

```python
def save_model(model, path, meta=None):
    sd = {k: v for k, v in model.state_dict().items() if k != "head.weight"}
    torch.save({"config": asdict(model.cfg), "state_dict": sd, "meta": meta or {}}, path)

def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyGPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"], strict=False)
    model.head.weight = model.tok_emb.weight
    return model.eval(), ck["meta"]
```

Im fertigen Projekt läuft diese Schleife in einem Hintergrund-Thread (`trainer.py`). Sie meldet alle 10 Schritte den Loss und bei jeder Evaluation eine Textprobe über eine Callback-Funktion. Die Weboberfläche zeigt das live an.

## Schritt 8: Text generieren

Generiert wird autoregressiv: Das Modell sagt ein Byte voraus, wir hängen es an und rechnen erneut. Wichtig ist nur die Vorhersage der letzten Position. Ist der Text länger als 256 Bytes, schneiden wir vorne ab.

Wie das Byte aus der Verteilung gewählt wird, bestimmt den Charakter des Texts:

| Einstellung | Wirkung | Typischer Wert |
| --- | --- | --- |
| Temperatur | Teilt die Logits vor Softmax. Unter 1 schärfer und vorhersehbarer, über 1 flacher und wirrer. 0 = immer das wahrscheinlichste Byte. | 0,8 |
| Top-k | Nur die k wahrscheinlichsten Bytes bleiben im Rennen. | 40 |
| Top-p | Nur die kleinste Gruppe von Bytes, die zusammen p Wahrscheinlichkeit erreicht. | 0,95 |

```python
@torch.no_grad()
def generate(model, prompt, max_new=200, temperature=0.8, top_k=40, top_p=0.95):
    model.eval()
    ids = encode(prompt) or [10]
    pending = []                       # unvollständige UTF-8-Zeichen sammeln
    for _ in range(max_new):
        x = torch.tensor([ids[-model.cfg.block_size:]])
        logits = model(x)[0][0, -1]    # nur die letzte Position
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[-1]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            if top_p < 1:
                sp, si = torch.sort(probs, descending=True)
                sp[(sp.cumsum(0) - sp) > top_p] = 0
                probs = torch.zeros_like(probs).scatter(0, si, sp)
                probs /= probs.sum()
            nxt = int(torch.multinomial(probs, 1))
        ids.append(nxt)
        pending.append(nxt)
        try:                           # erst ausgeben, wenn das Zeichen komplett ist
            yield bytes(pending).decode("utf-8")
            pending = []
        except UnicodeDecodeError:
            pass
```

Ein Byte-Modell erzeugt manchmal das erste Byte eines Umlauts, aber noch nicht das zweite. Deshalb sammelt `pending` Bytes, bis sie ein gültiges UTF-8-Zeichen ergeben. Als Generator (`yield`) lässt sich jedes Zeichen sofort an den Browser streamen.

**Test:** Nach 2.000 Schritten setzt das Grundmodell „KING HENRY:\\nMy lords,“ mit Versen fort wie „Though man thy best reconded for the gold.“ Die Wörter stimmen meist, der Sinn noch nicht.

## Schritt 9: Ins Modell schauen

Für den Inspector gibt der Forward-Pass auf Wunsch einen „Trace“ zurück: Zwischenergebnisse, die beim normalen Rechnen sowieso entstehen. Drei davon sind besonders aufschlussreich.

- **Attention-Gewichte** pro Layer und Head: Worauf schaut das letzte Zeichen? Typisch ist ein Head, der fast nur das vorige Zeichen beachtet, und einer, der auf Leerzeichen oder Zeilenanfänge achtet.
- **Logit-Lens:** Wir schicken den Zwischenstand nach jedem Block schon durch die Ausgabeschicht. So sieht man, ab welcher Schicht das Modell „weiß“, welches Byte kommt.
- **Residual-Norm:** die Länge des Datenstrom-Vektors nach jeder Schicht. Sie zeigt, wie stark jeder Block eingreift.

```python
def forward(self, idx, targets=None, trace=False):
    B, T = idx.shape
    x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T)))
    tr = {"attn": [], "resid_norm": [x[0, -1].norm().item()],
          "lens": [self._lens(x)]} if trace else None
    for blk in self.blocks:
        x, att, m = blk(x, want_attn=trace)
        if trace:
            tr["attn"].append(att[0].detach())          # [Heads, T, T]
            tr["resid_norm"].append(x[0, -1].norm().item())
            tr["lens"].append(self._lens(x))
    logits = self.head(self.ln_f(x))
    ...

def _lens(self, x, k=3):
    p = F.softmax(self.head(self.ln_f(x[0, -1])), dim=-1)
    top = torch.topk(p, k)
    return [(int(i), float(v)) for v, i in zip(top.values, top.indices)]
```

Beim Generieren schicken wir pro Zeichen nur das Nötigste an den Browser:

- die letzte Zeile jeder Attention-Matrix, begrenzt auf die letzten 64 Positionen, also 4 × 4 × 64 Zahlen
- die 12 wahrscheinlichsten Kandidaten und die Entropie (Unsicherheit)
- die Logit-Lens je Schicht

Feste Texte analysiert der Inspector getrennt. Er lädt dann die volle Matrix eines Layers, höchstens 96 × 96 Werte pro Head, und färbt jedes Zeichen danach ein, wie gut das Modell es vorhergesehen hätte.

## Schritt 10: Server und Weboberflächen

FastAPI verbindet Modell und Browser über REST für einzelne Befehle und WebSockets für Datenströme. Die drei Oberflächen sind reines HTML und JavaScript ohne Build-Schritt.

| Weg | Zweck |
| --- | --- |
| `WS /ws/chat` | Prompt und Einstellungen hin, generierte Zeichen einzeln zurück |
| `WS /ws/trace` | Spiegelt jede Generierung mit allen Trace-Daten an alle offenen Inspector-Fenster |
| `WS /ws/train` | Trainingsereignisse: Schritt, Loss, Evaluation, Textprobe, Ende |
| `POST /api/analyze` | Volle Attention-Matrix eines Layers für einen festen Text |
| `GET/POST /api/models`, `/api/models/activate` | Checkpoints auflisten und das aktive Modell wechseln |
| `GET/POST/DELETE /api/corpus` | Trainingstexte hochladen und verwalten |
| `POST /api/train/start`, `/stop` | Training starten oder stoppen (der Stand wird gespeichert) |
| `POST /api/estimate` | Größe eines geplanten Modells berechnen |

Die Schwierigkeit liegt im Zusammenspiel von Threads und `asyncio`. Generierung und Training laufen in normalen Threads, damit der Server nicht blockiert. Ihre Ergebnisse gelangen über `loop.call_soon_threadsafe` in die Warteschlangen der WebSocket-Verbindungen:

```python
class Hub:
    def __init__(self):
        self.subs = {"trace": set(), "train": set()}
        self.loop = None                     # beim Start gesetzt

    def publish(self, channel, msg):         # aus jedem Thread aufrufbar
        for q in list(self.subs[channel]):
            self.loop.call_soon_threadsafe(q.put_nowait, msg)

    async def serve(self, ws, channel):
        await ws.accept()
        q = asyncio.Queue(maxsize=2000)
        self.subs[channel].add(q)
        try:
            while True:
                await ws.send_json(await q.get())
        finally:
            self.subs[channel].discard(q)
```

Ein `threading.Lock` sorgt dafür, dass immer nur eine Generierung läuft. So bleibt im Inspector eindeutig, welche Anfrage gerade zu sehen ist. Ein Stopp-Endpunkt setzt ein `threading.Event`, das die Generierschleife bei jedem Zeichen prüft.

Im Browser kapselt eine kleine Funktion WebSockets mit automatischem Neuverbinden. Die Diagramme (Lernkurve, Attention-Matrix, Balken) werden direkt auf `<canvas>` gezeichnet, ohne Chart-Bibliothek.

```javascript
function liveSocket(path, onMsg) {
  let ws;
  const open = () => {
    ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`);
    ws.onmessage = (e) => onMsg(JSON.parse(e.data));
    ws.onclose = () => setTimeout(open, 1500);   // automatisch neu verbinden
  };
  open();
  return { send: (o) => ws.readyState === 1 && ws.send(JSON.stringify(o)) };
}
```

Gestartet wird mit `cd backend && uvicorn app:app --port 8000` oder über Docker Compose. Die Seiten liegen dann unter `/`, `/inspector` und `/train`.

## Schritt 11: Weitertrainieren und Modell vergrößern

Weitertrainieren (Fine-Tuning) heißt: einen gespeicherten Checkpoint laden und mit neuen Texten weiterlernen, meist mit kleinerer Lernrate (1e-3 statt 3e-3). Dank des Byte-Tokenizers funktioniert das mit jedem Text, auch wenn das Modell vorher nur Englisch kannte.

Größer als 5 MB wird ein Modell auf zwei Wegen, beide durch die Option „Größer als 5 MB erlauben“ (CLI: `--allow-large`) freigeschaltet:

1. **Neu von Null** mit größerer Architektur, zum Beispiel 8 Layer und Breite 256 (25,8 MB).
2. **Ein trainiertes Modell vergrößern**, ohne Gelerntes zu verlieren: Layer anhängen und den Kontext verlängern.

Der Trick beim Vergrößern: Neue Blöcke starten als Identität. Ihre beiden Ausgabe-Projektionen werden mit Nullen initialisiert, also addieren sie anfangs nichts zum Datenstrom. Das vergrößerte Modell liefert dadurch exakt dieselben Vorhersagen wie vorher (im Test: Abweichung 0,0) und nutzt die neue Kapazität erst beim Weiterlernen.

```python
def grow_model(old, add_layers=0, block_size=None):
    oc = old.cfg
    nc = GPTConfig(**{**asdict(oc),
                      "n_layer": oc.n_layer + add_layers,
                      "block_size": max(oc.block_size, block_size or oc.block_size)})
    new = TinyGPT(nc)
    sd_new = new.state_dict()
    for k, v in old.state_dict().items():
        if k == "pos_emb.weight":
            sd_new[k][: v.shape[0]] = v          # gelernte Positionen behalten
        elif sd_new[k].shape == v.shape:
            sd_new[k] = v.clone()
    new.load_state_dict(sd_new)
    for blk in new.blocks[oc.n_layer:]:          # neue Blöcke = Identität
        for lin in (blk.attn.proj, blk.mlp[2]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
    new.head.weight = new.tok_emb.weight
    return new
```

Neue Kontextpositionen (zum Beispiel 257 bis 512) sind dagegen untrainiert. Der Loss steigt deshalb kurz an, bis das Modell gelernt hat, sie zu nutzen.

Mehr Parameter brauchen mehr Text. Als Richtwert gilt etwa 20 Bytes Trainingstext pro Parameter: für das Grundmodell rund 17 MB, für 25 MB Modellgröße schon über 100 MB Text.

## Erweiterung: dieselbe Architektur spielt Doom

Die Transformer-Blöcke aus Schritt 4 und 5 funktionieren auch mit Bildern. Man muss nur ändern, was ein Token ist und was das Modell ausgibt. Die Doom-Variante (mini·llm doom) hat so 638.092 Parameter (2,55 MB) und spielt Doom und Doom II über ViZDoom.

Was sich gegenüber dem Text-Modell ändert:

| Baustein | Text-Modell | Doom-Modell |
| --- | --- | --- |
| Token | ein Byte | eine 8 × 8-Kachel des Spielbilds (64 × 48 Pixel, RGB + Bewegungskanal) |
| Embedding | Nachschlagetabelle | lineare Schicht: 256 Pixelwerte → 128 Werte |
| Folge | bis zu 256 Bytes | CLS + Zustand (Gesundheit, Munition, letzte Aktion) + 48 Kacheln |
| Maske | kausal | keine: jede Kachel sieht jede andere |
| Ausgabe | 256 Byte-Wahrscheinlichkeiten pro Position | am CLS-Token: 11 Aktions-Wahrscheinlichkeiten + ein Value (wie gut ist die Lage) |
| Lernen | Kreuzentropie gegen den echten Text | Reinforcement Learning (PPO) mit Belohnungen |

Das Bild wird mit einem `reshape` und `permute` in Kacheln zerlegt:

```python
def patchify(obs, p=8):            # obs: [B, 48, 64, 4]
    B, H, W, C = obs.shape
    x = obs.reshape(B, H // p, p, W // p, p, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, (H // p) * (W // p), p * p * C)   # [B, 48, 256]
```

Weil es keinen „richtigen“ Spielzug zum Vergleichen gibt, lernt das Modell aus Belohnungen. Gegner besiegt gibt +1, neues Kartenfeld +0,04, Level geschafft +5, Tod −1. **PPO** (Proximal Policy Optimization) läuft so ab:

1. 256 Schritte spielen und für jeden Bild, Aktion, Wahrscheinlichkeit, Value und Belohnung merken.
2. Mit GAE (Generalized Advantage Estimation) für jeden Schritt berechnen, ob er *besser oder schlechter als erwartet* lief (der Vorteil, Advantage).
3. Vier Durchgänge über diese Daten: bessere Aktionen wahrscheinlicher machen, schlechtere unwahrscheinlicher. Die Änderung pro Durchgang ist auf ±20 % begrenzt („Clipping“), damit nichts kippt.

```python
ratio = torch.exp(logp_neu - logp_alt)
policy_loss = -torch.min(ratio * adv,
                         torch.clamp(ratio, 0.8, 1.2) * adv).mean()
value_loss = F.mse_loss(value, returns)
entropy = -(probs * logp_all).sum(-1).mean()        # Neugier belohnen
loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
```

Der Rest folgt demselben Muster wie beim Text-Modell: ein Lern-Thread, ein Hub für WebSockets und ein Dashboard mit Canvas-Grafiken. Als Trace dient hier die Attention des CLS-Tokens auf die 48 Kacheln. Sie wird als Bernstein-Overlay über das Spielbild gelegt.

Im Test lief die Schleife mit rund 100 Entscheidungen pro Sekunde auf 2 CPU-Kernen. Nach 12 Minuten (76.300 Schritte) stieg die Belohnung pro Episode im Schnitt von −1,19 auf −0,68, und das Modell erkundete rund 27 % mehr Kartenfelder.

## Fehlersuche und typische Werte

Die häufigsten Probleme zeigen sich am Loss-Verlauf. Diese Werte galten beim Grundmodell (4 Layer, Breite 128, Tiny Shakespeare):

| Loss | Was das Modell kann |
| --- | --- |
| 5,55 | nichts, reines Raten (ln 256) |
| \~2,5 | häufige Buchstaben, Leerzeichen, Zeilenumbrüche |
| \~2,0 | kurze Wortformen, Namen in Großbuchstaben mit Doppelpunkt |
| \~1,5 | meist echte Wörter, erkennbarer Stil, kaum Sinn |

| Symptom | Wahrscheinliche Ursache | Abhilfe |
| --- | --- | --- |
| Loss fällt sofort auf fast 0 | Maske fehlt, das Modell sieht das Ziel | `is_causal=True` bzw. die Dreiecksmaske prüfen |
| Loss bleibt bei 5,5 | Lernrate 0, falsche Ziele oder Gradienten fehlen | `y` gegenüber `x` um 1 verschoben? `loss.backward()` vor `opt.step()`? |
| Loss springt auf NaN | Lernrate zu hoch | Lernrate halbieren, Warmup und Gradient-Clipping prüfen |
| Kontroll-Loss steigt, Trainings-Loss fällt | Overfitting, zu wenig Text für die Modellgröße | mehr Text, weniger Schritte oder mehr Dropout |
| Ausgabe voller �-Zeichen | unvollständige UTF-8-Folgen ausgegeben | Bytes sammeln, bis sie dekodierbar sind (Schritt 8) |
| Text wiederholt sich endlos | Temperatur zu niedrig | Temperatur 0,7–1,0 oder Top-p nutzen |
| Ladefehler „unexpected key head.weight“ | geteilte Matrix gespeichert und geladen | `head.weight` beim Speichern weglassen, nach dem Laden neu verknüpfen |

Nächste Schritte, wenn das Grundmodell läuft:

- **Byte-Pair-Encoding** statt Bytes: mehr Text pro Kontextfenster, aber ein größeres Embedding.
- **KV-Cache** beim Generieren: Keys und Values früherer Positionen speichern statt jedes Mal neu zu rechnen.
- **Rotary Position Embeddings (RoPE)** statt gelernter Positionen, damit längere Kontexte ohne Nachtraining funktionieren.
- **Instruction-Tuning** auf Frage-Antwort-Paaren, damit sich der Chat wie ein Assistent anfühlt.
- **float16 oder int8** für die Checkpoints: halbiert oder viertelt die Dateigröße bei kaum schlechterer Qualität.
