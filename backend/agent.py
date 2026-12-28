"""
Play and learning loop (runs in a thread of its own).

Sequence per step:
  image → DoomGPT → probabilities → draw an action → Doom → reward
After every ROLLOUT steps the model learns by PPO (Proximal Policy Optimization):
actions that went better than expected become more likely, worse ones
less likely – in small, "clipped" steps so that nothing gets out of balance.
"""
from __future__ import annotations

import base64
import io
import os
import queue
import threading
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from doomenv import DoomEnv, ACTIONS, GAMES, REWARDS
from model import DoomGPT, DoomConfig, estimate_bytes, MAX_MODEL_BYTES

SEED = 1234                       # fixed start value → the "initial state" is reproducible
HP = dict(rollout=256, epochs=4, minibatch=64, gamma=0.99, lam=0.95, clip=0.2,
          vf_coef=0.5, ent_coef=0.01, lr=2.5e-4, max_grad=0.5)
SPEEDS = {"1x": 4 / 35, "4x": 1 / 35, "max": 0.0}   # seconds per step
FRAME_FPS = 25                    # max. frame rate to the browser


def _b64(img: Image.Image, fmt="JPEG", **kw) -> str:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return base64.b64encode(buf.getvalue()).decode()


class Agent:
    def __init__(self, ckpt_dir: str, emit, game="doom2", map_name=None):
        self.ckpt_dir, self.emit = ckpt_dir, emit
        os.makedirs(ckpt_dir, exist_ok=True)
        self.cmds: queue.Queue = queue.Queue()
        self.running = False      # is playing right now
        self.learning = True      # PPO updates on/off
        self.speed = "max"
        self.env = DoomEnv(game, map_name or GAMES[game]["maps"][0])
        self._new_model(DoomConfig())
        self._obs_reset()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ #
    # Model / state
    # ------------------------------------------------------------------ #
    def _new_model(self, cfg: DoomConfig):
        torch.manual_seed(SEED)
        self.cfg = cfg
        self.model = DoomGPT(cfg)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=HP["lr"], eps=1e-5)
        self.stats = {"steps": 0, "episodes": 0, "updates": 0, "best_return": None,
                      "episode_hist": [], "update_hist": [], "loaded_from": "Anfangszustand"}
        self.buf = []

    def _obs_reset(self):
        self.frame, self.obs, self.state, self.vars = self.env.reset()

    def model_info(self):
        return {"config": self.cfg.to_dict(), "params": self.model.num_params(),
                "bytes": self.model.num_params() * 4, "actions": [a for a, _ in ACTIONS],
                "grid": list(self.cfg.grid)}

    def status(self):
        s = {k: v for k, v in self.stats.items() if k not in ("episode_hist", "update_hist")}
        return {"running": self.running, "learning": self.learning, "speed": self.speed,
                "env": self.env.info(), "model": self.model_info(), "stats": s,
                "episode_hist": self.stats["episode_hist"][-300:],
                "update_hist": self.stats["update_hist"][-300:],
                "hp": HP, "rewards": REWARDS,
                "games": {k: {"title": g["title"], "maps": g["maps"]} for k, g in GAMES.items()}}

    def list_checkpoints(self):
        out = []
        for f in sorted(os.listdir(self.ckpt_dir)):
            if f.endswith(".pt"):
                p = os.path.join(self.ckpt_dir, f)
                try:
                    # nosemgrep: pickles-in-pytorch -- weights_only: no code from the file is run
                    meta = torch.load(p, map_location="cpu", weights_only=True)["meta"]
                except Exception:  # noqa: BLE001
                    meta = {}
                out.append({"name": f[:-3], "bytes": os.path.getsize(p), **meta})
        return out

    # ------------------------------------------------------------------ #
    # Commands (run in the game thread → no race conditions)
    # ------------------------------------------------------------------ #
    def command(self, cmd, timeout=30, **kw):
        done = threading.Event()
        box = {}
        self.cmds.put((cmd, kw, done, box))
        if not done.wait(timeout):
            raise TimeoutError("Befehl nicht rechtzeitig ausgeführt")
        if "error" in box:
            raise ValueError(box["error"])
        return box.get("result")

    def _handle(self, name, kw):
        if name == "configure":
            self.buf = []
            self.frame, self.obs, self.state, self.vars = self.env.configure(
                kw.get("game"), kw.get("map"), kw.get("skill"))
            return self.env.info()
        if name == "save":
            safe = "".join(c for c in kw["name"] if c.isalnum() or c in "-_") or "stand"
            meta = {"saved_at": time.strftime("%Y-%m-%d %H:%M"), "steps": self.stats["steps"],
                    "episodes": self.stats["episodes"], "updates": self.stats["updates"],
                    "best_return": self.stats["best_return"], "game": self.env.game,
                    "map": self.env.map, "params": self.model.num_params()}
            # nosemgrep: pickles-in-pytorch -- only tensors and plain values
            torch.save({"cfg": self.cfg.to_dict(), "model": self.model.state_dict(),
                        "opt": self.opt.state_dict(), "stats": self.stats, "meta": meta},
                       os.path.join(self.ckpt_dir, safe + ".pt"))
            return {"name": safe, **meta}
        if name == "load":
            p = os.path.join(self.ckpt_dir, os.path.basename(kw["name"]) + ".pt")
            # weights_only: PyTorch loads tensors and plain values and runs no code from the file
            # nosemgrep: pickles-in-pytorch
            ck = torch.load(p, map_location="cpu", weights_only=True)
            self._new_model(DoomConfig(**ck["cfg"]))
            self.model.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["opt"])
            self.stats = ck["stats"]
            self.stats["loaded_from"] = kw["name"]
            self._obs_reset()
            return self.model_info()
        if name == "delete":
            os.remove(os.path.join(self.ckpt_dir, os.path.basename(kw["name"]) + ".pt"))
            return True
        if name == "reset":
            base = self.cfg.to_dict()
            cfg = DoomConfig(**{**base, **{k: int(v) for k, v in (kw.get("arch") or {}).items()
                                           if k in ("n_layer", "n_head", "n_embd")}})
            if cfg.n_embd % cfg.n_head:
                raise ValueError("Breite muss durch Heads teilbar sein.")
            if estimate_bytes(cfg) > MAX_MODEL_BYTES and not kw.get("allow_large"):
                raise ValueError(f"Modell wäre {estimate_bytes(cfg)/1e6:.1f} MB – über 5 MB. "
                                 "„Größer als 5 MB erlauben“ aktivieren.")
            self._new_model(cfg)
            self._obs_reset()
            return self.model_info()
        raise ValueError(f"Unbekannter Befehl {name}")

    def shutdown(self):
        self.running = False
        self.env.close()

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def _loop(self):
        torch.set_num_threads(max(1, int(os.getenv("TORCH_THREADS", os.cpu_count() or 2))))
        last_frame_t = 0.0
        acc_reward = 0.0
        while True:
            while not self.cmds.empty():
                name, kw, done, box = self.cmds.get()
                try:
                    box["result"] = self._handle(name, kw)
                    self.emit({"type": "status", **self.status()})
                except Exception as e:  # noqa: BLE001
                    box["error"] = str(e)
                done.set()
            if not self.running:
                time.sleep(0.05)
                continue

            t0 = time.time()
            # ---- Deciding --------------------------------------------------
            o = torch.from_numpy(self.obs).unsqueeze(0)
            s = torch.from_numpy(self.state).unsqueeze(0)
            with torch.no_grad():
                logits, value, tr = self.model(o, s, trace=True)
            probs = F.softmax(logits[0], dim=-1)
            a = int(torch.multinomial(probs, 1))
            logp = float(torch.log(probs[a] + 1e-10))
            obs_before, state_before, frame_before = self.obs, self.state, self.frame

            # ---- Acting -----------------------------------------------------
            frame, obs, state, r, done, parts, outcome = self.env.step(a)
            self.stats["steps"] += 1
            acc_reward += r
            if self.learning:
                self.buf.append((obs_before, state_before, a, logp, float(value[0]), r, done))

            # ---- Display (throttled) ---------------------------------------
            now = time.time()
            if now - last_frame_t >= 1 / FRAME_FPS or self.speed != "max":
                last_frame_t = now
                self._publish_step(frame_before, obs_before, probs, a, float(value[0]), tr,
                                   acc_reward, parts)
                acc_reward = 0.0

            if done:
                self._episode_end(outcome)
                self._obs_reset()
            else:
                self.frame, self.obs, self.state = frame, obs, state

            # ---- Learning ---------------------------------------------------
            if self.learning and len(self.buf) >= HP["rollout"]:
                self._ppo_update()

            delay = SPEEDS[self.speed] - (time.time() - t0)
            if delay > 0:
                time.sleep(delay)

    def _publish_step(self, frame, obs, probs, a, value, tr, reward, parts):
        model_view = Image.fromarray((obs[..., :3] * 255).astype(np.uint8))
        motion = np.clip(np.abs(obs[..., 3]) * 4 * 255, 0, 255).astype(np.uint8)
        attn = [layer.tolist() for layer in tr["cls_attn"]]  # [L][H][2+N]
        self.emit({
            "type": "step", "step": self.stats["steps"],
            "frame": _b64(Image.fromarray(frame), quality=72),
            "view": _b64(model_view, "PNG"), "motion": _b64(Image.fromarray(motion), "PNG"),
            "probs": probs.tolist(), "action": a, "value": value, "reward": reward,
            "parts": parts,
            "attn": [[h[2:] for h in layer] for layer in attn],
            "attn_state": [[h[1] for h in layer] for layer in attn],
            "vars": {k: self.env.last[k] for k in ("HEALTH", "ARMOR", "SELECTED_WEAPON_AMMO",
                                                     "KILLCOUNT", "ITEMCOUNT")},
            "ep": self.env.ep,
        })

    def _episode_end(self, outcome):
        self.stats["episodes"] += 1
        ep = {**self.env.ep, "n": self.stats["episodes"], "outcome": outcome,
              "map": self.env.map, "at_step": self.stats["steps"]}
        ep["return"] = round(ep["return"], 3)
        if self.stats["best_return"] is None or ep["return"] > self.stats["best_return"]:
            self.stats["best_return"] = ep["return"]
        self.stats["episode_hist"] = (self.stats["episode_hist"] + [ep])[-2000:]
        self.emit({"type": "episode", **ep, "best": self.stats["best_return"]})

    # ------------------------------------------------------------------ #
    def _ppo_update(self):
        t0 = time.time()
        obs = torch.from_numpy(np.stack([b[0] for b in self.buf]))
        st = torch.from_numpy(np.stack([b[1] for b in self.buf]))
        act = torch.tensor([b[2] for b in self.buf])
        old_logp = torch.tensor([b[3] for b in self.buf])
        val = torch.tensor([b[4] for b in self.buf])
        rew = torch.tensor([b[5] for b in self.buf])
        dones = torch.tensor([float(b[6]) for b in self.buf])

        with torch.no_grad():
            _, next_v, _ = self.model(torch.from_numpy(self.obs).unsqueeze(0),
                                      torch.from_numpy(self.state).unsqueeze(0))
        # Generalized Advantage Estimation: "Was it better than expected?"
        n = len(self.buf)
        adv = torch.zeros(n)
        last = 0.0
        for t in reversed(range(n)):
            nv = next_v[0] if t == n - 1 else val[t + 1]
            nonterm = 1.0 - dones[t]
            delta = rew[t] + HP["gamma"] * nv * nonterm - val[t]
            last = delta + HP["gamma"] * HP["lam"] * nonterm * last
            adv[t] = last
        ret = adv + val

        self.model.train()
        pl_sum = vl_sum = ent_sum = kl_sum = clipfrac = 0.0
        k = 0
        for _ in range(HP["epochs"]):
            idx = torch.randperm(n)
            for i in range(0, n, HP["minibatch"]):
                mb = idx[i:i + HP["minibatch"]]
                logits, v, _ = self.model(obs[mb], st[mb])
                logp_all = F.log_softmax(logits, dim=-1)
                logp = logp_all.gather(1, act[mb, None]).squeeze(1)
                ratio = torch.exp(logp - old_logp[mb])
                a_mb = adv[mb]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pl = -torch.min(ratio * a_mb,
                                torch.clamp(ratio, 1 - HP["clip"], 1 + HP["clip"]) * a_mb).mean()
                vl = F.mse_loss(v, ret[mb])
                ent = -(logp_all.exp() * logp_all).sum(-1).mean()
                loss = pl + HP["vf_coef"] * vl - HP["ent_coef"] * ent
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), HP["max_grad"])
                self.opt.step()
                with torch.no_grad():
                    kl_sum += float((old_logp[mb] - logp).mean())
                    clipfrac += float(((ratio - 1).abs() > HP["clip"]).float().mean())
                pl_sum += pl.item(); vl_sum += vl.item(); ent_sum += ent.item(); k += 1
        self.model.eval()

        var_y = float(ret.var())
        ev = 1 - float((ret - val).var()) / var_y if var_y > 1e-8 else 0.0
        self.stats["updates"] += 1
        u = {"n": self.stats["updates"], "at_step": self.stats["steps"],
             "policy_loss": pl_sum / k, "value_loss": vl_sum / k, "entropy": ent_sum / k,
             "kl": kl_sum / k, "clipfrac": clipfrac / k, "explained_var": ev,
             "mean_reward": float(rew.mean()), "secs": round(time.time() - t0, 2),
             "action_hist": torch.bincount(act, minlength=len(ACTIONS)).tolist()}
        self.stats["update_hist"] = (self.stats["update_hist"] + [u])[-2000:]
        self.buf = []
        self.emit({"type": "update", **u})
