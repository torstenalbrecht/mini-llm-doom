# mini·llm doom

A variant of the mini·llm that **plays Doom and Doom II and learns while doing so**.
Same transformer design as the text model, but the tokens aren't
letters, they are patches of the game image.

```
Game frame 320×240 ─► 64×48 + motion image ─► 48 tiles (8×8) = 48 tokens
                                                 + state token (health, ammo, last action)
                                                 + CLS token (the "decider")
          ─► 3 transformer layers (4 heads, width 128)
          ─► probabilities for 11 actions  +  value (how good is the situation?)
```

Base version: **638,092 parameters, 2.55 MB**.

## Running

```bash
docker compose up -d --build      # or: podman compose up -d --build
# → http://localhost:8000
```

In the container the app runs as user 1000, not as root. A small helper service
in `compose.yaml` gives it the `checkpoints/` folder before each start.

Locally without a container:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd backend && uvicorn app:app --port 8000
```

### Doom or Freedoom?

ViZDoom ships **Freedoom 1 and 2** (free replacement game data with the same
map names). If you own Doom/Doom II, put `doom.wad` or `doom2.wad` into the
`wads/` folder and the originals are used automatically. The top of the
dashboard shows which file is currently running. In the container the file must be
readable for everyone (`chmod a+r wads/*.wad`).

## The dashboard

**Controls (top)**
- **Game:** Doom (E1M1 … E4M9) or Doom II (MAP01 … MAP32), map, difficulty
- **▶ Start / ⏸ Pause**
- **Learning on/off:** off = the model only plays with its current state and
  doesn't change (good for demoing a saved state).
- **Speed:** 1× (real time), 4× or Max (as fast as the CPU allows, ~100 decisions/s
  on 2 cores ≈ 11× real time). At Max the image is throttled to 25 fps.
- **💾 Save:** saves model, optimizer state and learning history under a name
- **Load / ✕:** load or delete a saved state
- **↺ Initial state:** resets everything to the untrained model (always the same
  starting weights, seed 1234). Optionally with a different architecture, also above 5 MB.

**Game (left)**
- Live image with the chosen action and reward events
- **The model's gaze:** an amber overlay shows which image areas get more
  attention
- What the model really sees: 64×48 image, motion image, attention map

**Brain (right)**
- **Decision:** probability of each action, expectation (value), uncertainty
- **Attention per layer and head:** 12 small maps where you can see
  how heads specialise over time
- **Learning:** reward per episode (with moving average), PPO metrics
- **Recent episodes:** ending (dead / time / level completed), enemies, exploration

## How it learns

Reinforcement learning with **PPO** (Proximal Policy Optimization):
after every 256 game steps it checks which actions went *better than
expected*. Those become more likely and the others less likely, in small,
bounded steps.

Rewards (adjustable in `backend/doomenv.py` → `REWARDS`):

| Event | Reward |
|---|---|
| Enemy killed | +1.0 |
| Damage dealt to an enemy | +0.01 per point |
| New map cell explored | +0.04 |
| Item / secret | +0.1 / +0.5 |
| Level completed | +5.0 |
| Damage taken | −0.01 per point |
| Death | −1.0 |
| Every step | −0.001 |

An episode ends on death, level end or after 2 minutes of game time.

## Realistic expectations

The model starts from zero: it doesn't know what a wall, an enemy or a
door is. Expected progress on a CPU:

1. **First minutes:** twitches randomly, spins, runs into walls.
2. **After ~15–60 minutes:** prefers moving forward, explores more, shoots
   towards enemies more often.
3. **After hours:** more stable exploring and fighting on the trained map.

Completing a whole level (doors, switches, keys) is very hard for a model
without memory and rather the exception. Tips:
- Train on **one** map and save checkpoints
- Choose difficulty 1–2 so it doesn't die all the time
- More CPU cores via `TORCH_THREADS`

## Files

```
backend/
  doomenv.py  ViZDoom environment: WAD detection, actions, rewards, image preprocessing
  model.py    DoomGPT – transformer on image tokens, with attention trace
  agent.py    play and learning loop (PPO), save/load/reset
  app.py      FastAPI: REST controls + WebSocket live stream (/ws)
frontend/     dashboard (plain HTML/JS)
checkpoints/  saved states
wads/         optional: doom.wad, doom2.wad
```

Saved states from other people can't run code: they are loaded with
`weights_only=True`, which needs PyTorch 2.6 or newer.

Note: the dashboard has no login. Only make it publicly reachable behind
a login (e.g. Keycloak via a reverse proxy).
