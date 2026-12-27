# mini·llm – programming your own language model from scratch

Nov 24, 2026 · @T

## Overview: what we are building

We are building a GPT-style language model with 858,880 parameters (3.4 MB) that continues text byte by byte. It comes with a training program, a web server and three interfaces: chat, inspector and training. In the end you will have written every line of the model yourself, without a ready-made LLM library. PyTorch only provides basic building blocks such as matrix multiplication and automatic differentiation.

The principle is the same for small and large models: the model receives a sequence of tokens and estimates a probability for every possible next token. In training it compares this estimate with the actual next token and corrects its weights a little. When generating, it draws a token from the distribution, appends it and repeats.

The path through the model, one sentence per station:

1. **Tokenizer:** text becomes numbers, here UTF-8 bytes (0–255).
2. **Embedding:** every number becomes a vector with 128 values, plus a vector for the position.
3. **4 transformer blocks:** attention mixes information between positions, an MLP processes each position individually.
4. **Output:** the last vector is projected back to 256 values, softmax turns them into probabilities.
5. **Sampling:** one byte is drawn and appended to the text.

&#91;embedded content: Structure of mini·llm · from text to the next byte\]

The core is the four transformer blocks. Everything before them translates text into vectors, everything after them back into a byte. In training, the path ends in the loss instead of in sampling.

The size is deliberately limited to 5 MB. That way the model trains in about 30 minutes on an ordinary processor, and every intermediate step remains visible. Later (step 11) we lift the limit with an option.

This guide follows the order in which it is best to write the project yourself. Every step ends with a small test, so that mistakes show up early.

## Requirements and project structure

You need Python 3.11 or later, PyTorch (CPU is enough) and FastAPI. A graphics card is not necessary. Good Python skills and a basic understanding of vectors and matrices help; no further mathematics is needed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install fastapi "uvicorn[standard]" python-multipart
```

The CPU version of PyTorch is about 200 MB, the CUDA version more than 2 GB.

The project structure separates model, training and server, so that each part can be tested on its own:

```
mini-llm/
  backend/
    model.py      tokenizer, model, save/load, size estimate
    engine.py     generation (sampling) and trace data for the inspector
    trainer.py    training in a background thread
    train_cli.py  training from the command line
    app.py        FastAPI: REST + WebSockets
  frontend/       index.html (Chat), inspector.html, train.html, style.css, common.js
  data/           training texts (.txt)
  models/         checkpoints (.pt)
```

A good starting corpus is *Tiny Shakespeare* (1.1 MB, public domain) from the GitHub repository karpathy/char-rnn. For German, public-domain texts from Project Gutenberg work well, for example Faust or Grimms' fairy tales.

## Step 1: The tokenizer

Our tokenizer splits text into UTF-8 bytes, so the vocabulary has exactly 256 entries. Large models use byte-pair encoding with 50,000 to 200,000 tokens that represent whole parts of words. For a learning project, the byte tokenizer has three advantages:

- **No training needed:** the tokenizer is finished immediately and never changes.
- **Any text works:** umlauts, emojis and code are processed without special cases. A model can therefore be trained further on any text later.
- **Small vocabulary:** the embedding table only has 256 × 128 = 32,768 values. With 50,000 tokens it would be 6.4 million, far beyond the 5 MB budget.

The price: the model has to learn spelling letter by letter, and an umlaut takes two tokens. With 256 bytes of context, only about 40 words fit into its "memory".

```python
def encode(text: str) -> list[int]:
    return list(text.encode("utf-8", errors="replace"))

def decode(ids: list[int]) -> str:
    # errors="replace": incomplete byte sequences become � instead of crashing
    return bytes(ids).decode("utf-8", errors="replace")

def token_label(i: int) -> str:
    """Readable display of a byte for the visualisation."""
    if i == 10: return "⏎"
    if i == 32: return "␣"
    if 33 <= i < 127: return chr(i)
    return f"<{i:02X}>"   # e.g. <C3> as the first byte of ä
```

**Test:** `encode("ä")` gives `[195, 164]`, and `decode(encode("Hallo Wält"))` returns the original text.

## Step 2: Training data and batches

The entire corpus is loaded once into a long tensor of byte numbers, 90 % for training and 10 % for validation. A training example is a random excerpt of 256 bytes. The target is the same excerpt shifted by one position: at every point the model should predict the next byte.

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
    return x, y   # both: [32, 256]
```

One excerpt thus provides 256 training tasks at once. For "ROMEO:" they are: after "R" comes "O", after "RO" comes "M", after "ROM" comes "E" and so on. The causal mask in step 4 makes sure that the model can't look into the future.

The model never sees the validation data at the end of the text while learning. If the validation error rises while the training error keeps falling, the model is memorising instead of generalising (overfitting).

**Test:** `x[0, 1:]` and `y[0, :-1]` must be identical.

## Step 3: Embeddings for token and position

An embedding is a lookup table: byte 82 ("R") gets row 82, a learnable vector with 128 numbers. At first these numbers are random. During training, similar characters move closer together, such as vowels or punctuation marks.

Attention alone doesn't know in which order tokens appear. So we add a second vector that only depends on the position (0–255). It is learned too.

```python
import torch.nn as nn
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 256
    block_size: int = 256   # context length in bytes
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1

tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # 256 × 128
pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)   # 256 × 128

# idx: [B, T] byte numbers
pos = torch.arange(T)
x = tok_emb(idx) + pos_emb(pos)   # [B, T, 128]
```

From here on every position is a vector with 128 values, in the shape `[batch, time, channels]` = `[B, T, C]`. The data stream keeps this shape through all blocks.

The configuration contains all the knobs for the size. `n_embd` (width) and `n_layer` (depth) determine the number of parameters almost on their own (step 6).

## Step 4: Causal multi-head self-attention

Attention is the part where positions exchange information: every token decides which earlier tokens matter for its prediction. For this, every position creates three vectors:

- **Query (q):** "What am I looking for?"
- **Key (k):** "What do I offer?"
- **Value (v):** "What do I pass on if I am chosen?"

The dot product of q with all k gives a score per pair. Softmax turns the scores into weights that add up to 1. The output is the weighted average of the v vectors.

```latex
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V
```

Dividing by the square root of d\_k (here 32) keeps the scores small; otherwise softmax would almost always choose just one token. M is the **causal mask**: it sets all scores for later positions to minus infinity. Without it the model could simply read off the next byte during training.

**Multi-head** means: the 128 channels are split into 4 heads of 32 each, which compute independently. One head can then pay attention to the previous character, another to the beginning of the word or line.

```python
import math
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # q, k, v in one step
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

        if not want_attn:   # fast path for training
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                    dropout_p=self.drop.p if self.training else 0.0)
            att = None
        else:               # slow path, provides the weights for the inspector
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)   # merge the heads again
        return self.drop(self.proj(y)), att
```

Both paths compute the same thing. `scaled_dot_product_attention` is just faster and doesn't store the weight matrix, which we need for the visualisation.

**Test:** with `want_attn=True`, every row of `att` must add up to 1, and everything above the diagonal must be 0.

## Step 5: The transformer block

A block consists of attention and a small neural network (MLP), each with a LayerNorm in front and a residual connection around it. Four such blocks in a row form the model.

- **LayerNorm** brings every vector to mean 0 and spread 1. That keeps the numbers in a stable range, however deep the network is.
- **Residual connection** (`x = x + ...`): each block only adds a correction to the data stream instead of replacing it. Gradients therefore flow back unhindered to the first layers.
- **MLP:** two linear layers with GELU in between, the middle one four times as wide (512). Here every position processes on its own what attention has collected.

So attention distributes information between positions, and the MLP processes it at every position.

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
        x = x + a                      # residual 1
        m = self.mlp(self.ln2(x))
        x = x + m                      # residual 2
        return x, att, m
```

The norm comes *before* attention and MLP (pre-LN), as in GPT-2. This variant trains more stably than the original post-LN arrangement and needs less fine-tuning of the learning rate.

**Dropout** (10 %) randomly switches off values during training. That slows down memorising, which helps noticeably with only 1 MB of text. It is automatically off during generation (`model.eval()`).

## Step 6: The complete model and its size

The model puts the parts together: embeddings, four blocks, a final LayerNorm and an output layer with 256 values. The **weight tying** trick uses the same matrix for the output layer as for the token embedding. That saves 32,768 parameters, and input and output speak the same "language".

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
        self.head.weight = self.tok_emb.weight      # weight tying
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)    # small initial values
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

This is how the 858,880 parameters are distributed. At 4 bytes per parameter (float32) that is 3.44 MB:

| Part | Calculation | Parameters |
| --- | --- | --- |
| Token embedding | 256 × 128 | 32,768 |
| Position embedding | 256 × 128 | 32,768 |
| Attention per block | 128 × 384 + 384 + 128 × 128 + 128 | 66,048 |
| MLP per block | 128 × 512 + 512 + 512 × 128 + 128 | 131,712 |
| LayerNorms per block | 2 × 256 | 512 |
| 4 blocks together | 4 × 198,272 | 793,088 |
| Final LayerNorm | 2 × 128 | 256 |
| Output (shared with token embedding) | – | 0 |
| **Total** |  | **858,880** |

Rule of thumb: a block costs about 12 × n\_embd² parameters. So double the width means roughly four times the size, and an additional layer about 200,000 more parameters.

The size can be estimated in advance without using memory: on the device `meta`, PyTorch only builds the shape of the model.

```python
def estimate_bytes(cfg) -> int:
    with torch.device("meta"):
        m = TinyGPT(cfg)
    return sum(p.numel() for p in m.parameters()) * 4
```

**Test:** `TinyGPT(GPTConfig())` must have 858,880 parameters. An untrained model has a loss of about ln(256) = 5.55, i.e. pure guessing.

## Step 7: Training

Training is a loop of four lines: fetch a batch, compute the loss, compute the gradients backwards, adjust the weights. With 2,000 steps on Tiny Shakespeare the validation loss drops from 5.55 to 1.56. That takes just under 30 minutes on 2 CPU cores.

The **loss** is the cross-entropy: the negative logarithm of the probability the model gave to the correct byte. If it gives the correct byte 50 %, the loss is 0.69. At 1 % it is 4.6.

```python
model = TinyGPT(GPTConfig())
opt = torch.optim.AdamW(model.parameters(), lr=3e-3,
                        weight_decay=0.1, betas=(0.9, 0.99))
steps, warmup = 2000, 100

def lr_at(it):
    if it < warmup:                            # ramp up gently
        return 3e-3 * (it + 1) / warmup
    r = (it - warmup) / (steps - warmup)       # then lower along a cosine
    return 3e-3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r)))

model.train()
for it in range(steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(it)
    x, y = get_batch(train)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # cap outliers
    opt.step()
```

The most important decisions:

- **AdamW** adapts the step size for each parameter individually. `weight_decay` pulls weights slightly towards 0 and slows down memorising.
- **Warmup** (100 steps): at the beginning the gradients are wild. A small learning rate keeps the model from going off the rails right at the start.
- **Cosine decay:** towards the end the steps get smaller, so that the model settles into a good minimum. The learning rate drops to 10 % of its initial value.
- **Gradient clipping** at 1.0 catches individual extreme batches.

Every 100 to 500 steps an **evaluation** measures the loss on training and validation data, with `torch.no_grad()` and `model.eval()`:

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

**Saving:** the checkpoint contains configuration and weights. We leave out the shared output matrix and restore the link when loading.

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

In the finished project this loop runs in a background thread (`trainer.py`). It reports the loss every 10 steps and a text sample at every evaluation through a callback function. The web interface shows this live.

## Step 8: Generating text

Generation is autoregressive: the model predicts a byte, we append it and compute again. Only the prediction at the last position matters. If the text is longer than 256 bytes, we cut it off at the front.

How the byte is chosen from the distribution determines the character of the text:

| Setting | Effect | Typical value |
| --- | --- | --- |
| Temperature | Divides the logits before softmax. Below 1 sharper and more predictable, above 1 flatter and more confused. 0 = always the most probable byte. | 0.8 |
| Top-k | Only the k most probable bytes stay in the race. | 40 |
| Top-p | Only the smallest group of bytes that together reach probability p. | 0.95 |

```python
@torch.no_grad()
def generate(model, prompt, max_new=200, temperature=0.8, top_k=40, top_p=0.95):
    model.eval()
    ids = encode(prompt) or [10]
    pending = []                       # collect incomplete UTF-8 characters
    for _ in range(max_new):
        x = torch.tensor([ids[-model.cfg.block_size:]])
        logits = model(x)[0][0, -1]    # only the last position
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
        try:                           # only output once the character is complete
            yield bytes(pending).decode("utf-8")
            pending = []
        except UnicodeDecodeError:
            pass
```

A byte model sometimes produces the first byte of an umlaut but not yet the second. That's why `pending` collects bytes until they form a valid UTF-8 character. As a generator (`yield`), every character can be streamed to the browser immediately.

**Test:** after 2,000 steps the base model continues "KING HENRY:\\nMy lords," with verses like "Though man thy best reconded for the gold." The words are mostly right, the meaning not yet.

## Step 9: Looking inside the model

For the inspector, the forward pass returns a "trace" on request: intermediate results that arise during normal computation anyway. Three of them are especially revealing.

- **Attention weights** per layer and head: what is the last character looking at? Typically there is a head that pays attention almost only to the previous character, and one that watches spaces or line beginnings.
- **Logit lens:** we send the intermediate state after each block through the output layer already. That shows from which layer on the model "knows" which byte is coming.
- **Residual norm:** the length of the data stream vector after each layer. It shows how strongly each block intervenes.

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

When generating, we only send the bare minimum per character to the browser:

- the last row of every attention matrix, limited to the last 64 positions, i.e. 4 × 4 × 64 numbers
- the 12 most probable candidates and the entropy (uncertainty)
- the logit lens per layer

The inspector analyses fixed texts separately. It then loads the full matrix of one layer, at most 96 × 96 values per head, and colours each character according to how well the model would have predicted it.

## Step 10: Server and web interfaces

FastAPI connects model and browser via REST for individual commands and WebSockets for data streams. The three interfaces are plain HTML and JavaScript without a build step.

| Path | Purpose |
| --- | --- |
| `WS /ws/chat` | prompt and settings in, generated characters back one by one |
| `WS /ws/trace` | mirrors every generation with all trace data to all open inspector windows |
| `WS /ws/train` | training events: step, loss, evaluation, text sample, end |
| `POST /api/analyze` | full attention matrix of one layer for a fixed text |
| `GET/POST /api/models`, `/api/models/activate` | list checkpoints and switch the active model |
| `GET/POST/DELETE /api/corpus` | upload and manage training texts |
| `POST /api/train/start`, `/stop` | start or stop training (the state is saved) |
| `POST /api/estimate` | calculate the size of a planned model |

The difficulty lies in the interplay of threads and `asyncio`. Generation and training run in ordinary threads so that the server doesn't block. Their results reach the queues of the WebSocket connections via `loop.call_soon_threadsafe`:

```python
class Hub:
    def __init__(self):
        self.subs = {"trace": set(), "train": set()}
        self.loop = None                     # set at startup

    def publish(self, channel, msg):         # can be called from any thread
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

A `threading.Lock` makes sure that only one generation runs at a time. So it stays clear in the inspector which request is being shown. A stop endpoint sets a `threading.Event` that the generation loop checks at every character.

In the browser, a small function wraps WebSockets with automatic reconnection. The charts (learning curve, attention matrix, bars) are drawn directly on `<canvas>`, without a chart library.

```javascript
function liveSocket(path, onMsg) {
  let ws;
  const open = () => {
    ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`);
    ws.onmessage = (e) => onMsg(JSON.parse(e.data));
    ws.onclose = () => setTimeout(open, 1500);   // reconnect automatically
  };
  open();
  return { send: (o) => ws.readyState === 1 && ws.send(JSON.stringify(o)) };
}
```

Start it with `cd backend && uvicorn app:app --port 8000` or with Docker Compose. The pages are then at `/`, `/inspector` and `/train`.

## Step 11: Continuing training and enlarging the model

Continuing training (fine-tuning) means: loading a saved checkpoint and learning on with new texts, usually with a smaller learning rate (1e-3 instead of 3e-3). Thanks to the byte tokenizer this works with any text, even if the model only knew English before.

There are two ways to get a model larger than 5 MB, both unlocked by the option "Größer als 5 MB erlauben" (allow larger than 5 MB; CLI: `--allow-large`):

1. **New from scratch** with a larger architecture, for example 8 layers and width 256 (25.8 MB).
2. **Enlarging a trained model** without losing what it has learned: append layers and extend the context.

The trick when enlarging: new blocks start as the identity. Their two output projections are initialised with zeros, so at first they add nothing to the data stream. The enlarged model therefore gives exactly the same predictions as before (in the test: deviation 0.0) and only uses the new capacity as it learns on.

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
            sd_new[k][: v.shape[0]] = v          # keep the learned positions
        elif sd_new[k].shape == v.shape:
            sd_new[k] = v.clone()
    new.load_state_dict(sd_new)
    for blk in new.blocks[oc.n_layer:]:          # new blocks = identity
        for lin in (blk.attn.proj, blk.mlp[2]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
    new.head.weight = new.tok_emb.weight
    return new
```

New context positions (for example 257 to 512), on the other hand, are untrained. So the loss rises briefly until the model has learned to use them.

More parameters need more text. As a guideline, about 20 bytes of training text per parameter: around 17 MB for the base model, and already more than 100 MB of text for a model size of 25 MB.

## Extension: the same architecture plays Doom

The transformer blocks from steps 4 and 5 also work with images. You only have to change what a token is and what the model outputs. The Doom variant (mini·llm doom) has 638,092 parameters (2.55 MB) and plays Doom and Doom II via ViZDoom.

What changes compared with the text model:

| Building block | Text model | Doom model |
| --- | --- | --- |
| Token | one byte | an 8 × 8 tile of the game image (64 × 48 pixels, RGB + motion channel) |
| Embedding | lookup table | linear layer: 256 pixel values → 128 values |
| Sequence | up to 256 bytes | CLS + state (health, ammunition, last action) + 48 tiles |
| Mask | causal | none: every tile sees every other |
| Output | 256 byte probabilities per position | at the CLS token: 11 action probabilities + a value (how good the situation is) |
| Learning | cross-entropy against the real text | reinforcement learning (PPO) with rewards |

The image is split into tiles with a `reshape` and `permute`:

```python
def patchify(obs, p=8):            # obs: [B, 48, 64, 4]
    B, H, W, C = obs.shape
    x = obs.reshape(B, H // p, p, W // p, p, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, (H // p) * (W // p), p * p * C)   # [B, 48, 256]
```

Because there is no "correct" move to compare with, the model learns from rewards. Defeating an enemy gives +1, a new map cell +0.04, completing a level +5, death −1. **PPO** (Proximal Policy Optimization) works like this:

1. Play 256 steps and remember image, action, probability, value and reward for each.
2. Use GAE (Generalized Advantage Estimation) to compute for each step whether it went *better or worse than expected* (the advantage).
3. Four passes over this data: make better actions more likely, worse ones less likely. The change per pass is limited to ±20 % ("clipping") so that nothing goes off the rails.

```python
ratio = torch.exp(logp_new - logp_old)
policy_loss = -torch.min(ratio * adv,
                         torch.clamp(ratio, 0.8, 1.2) * adv).mean()
value_loss = F.mse_loss(value, returns)
entropy = -(probs * logp_all).sum(-1).mean()        # reward curiosity
loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
```

The rest follows the same pattern as the text model: a learning thread, a hub for WebSockets and a dashboard with canvas graphics. The trace here is the attention of the CLS token on the 48 tiles. It is laid over the game image as an amber overlay.

In the test the loop ran at around 100 decisions per second on 2 CPU cores. After 12 minutes (76,300 steps) the average reward per episode rose from −1.19 to −0.68, and the model explored about 27 % more map cells.

## Troubleshooting and typical values

The most common problems show in the course of the loss. These values applied to the base model (4 layers, width 128, Tiny Shakespeare):

| Loss | What the model can do |
| --- | --- |
| 5.55 | nothing, pure guessing (ln 256) |
| \~2.5 | frequent letters, spaces, line breaks |
| \~2.0 | short word forms, names in capitals with a colon |
| \~1.5 | mostly real words, recognisable style, hardly any meaning |

| Symptom | Likely cause | Remedy |
| --- | --- | --- |
| Loss immediately drops to almost 0 | mask missing, the model sees the target | check `is_causal=True` or the triangular mask |
| Loss stays at 5.5 | learning rate 0, wrong targets or missing gradients | is `y` shifted by 1 relative to `x`? `loss.backward()` before `opt.step()`? |
| Loss jumps to NaN | learning rate too high | halve the learning rate, check warmup and gradient clipping |
| Validation loss rises, training loss falls | overfitting, too little text for the model size | more text, fewer steps or more dropout |
| Output full of � characters | incomplete UTF-8 sequences printed | collect bytes until they can be decoded (step 8) |
| Text repeats endlessly | temperature too low | use temperature 0.7–1.0 or top-p |
| Loading error "unexpected key head.weight" | shared matrix saved and loaded | leave out `head.weight` when saving, link it again after loading |

Next steps once the base model works:

- **Byte-pair encoding** instead of bytes: more text per context window, but a larger embedding.
- **KV cache** when generating: store keys and values of earlier positions instead of recomputing them every time.
- **Rotary position embeddings (RoPE)** instead of learned positions, so that longer contexts work without further training.
- **Instruction tuning** on question–answer pairs, so that the chat feels like an assistant.
- **float16 or int8** for the checkpoints: halves or quarters the file size with hardly any loss of quality.
