"""
Doom-Umgebung auf Basis von ViZDoom.

* "doom"  → doom.wad  (Original) oder freedoom1.wad (frei, mitgeliefert)
* "doom2" → doom2.wad (Original) oder freedoom2.wad (frei, mitgeliefert)

Eigene Original-WADs einfach in WAD_DIR legen (Standard: ./wads).
"""
from __future__ import annotations

import os

import numpy as np
import vizdoom as vzd
from PIL import Image

WAD_DIR = os.getenv("WAD_DIR", os.path.join(os.path.dirname(__file__), "..", "wads"))
VZ_DIR = os.path.dirname(vzd.__file__)

GAMES = {
    "doom": {"title": "Doom", "wads": ["doom.wad", "DOOM.WAD", "doomu.wad", "doom1.wad", "DOOM1.WAD"], "free": "freedoom1.wad",
             "maps": [f"E{e}M{m}" for e in range(1, 5) for m in range(1, 10)]},
    "doom2": {"title": "Doom II", "wads": ["doom2.wad", "DOOM2.WAD"], "free": "freedoom2.wad",
              "maps": [f"MAP{i:02d}" for i in range(1, 33)]},
}

B = vzd.Button
BUTTONS = [B.MOVE_FORWARD, B.MOVE_BACKWARD, B.TURN_LEFT, B.TURN_RIGHT,
           B.MOVE_LEFT, B.MOVE_RIGHT, B.ATTACK, B.USE]
# Aktionen = Tastenkombinationen
ACTIONS = [
    ("vorwärts",          {B.MOVE_FORWARD}),
    ("links drehen",      {B.TURN_LEFT}),
    ("rechts drehen",     {B.TURN_RIGHT}),
    ("vor + links",       {B.MOVE_FORWARD, B.TURN_LEFT}),
    ("vor + rechts",      {B.MOVE_FORWARD, B.TURN_RIGHT}),
    ("schießen",          {B.ATTACK}),
    ("vor + schießen",    {B.MOVE_FORWARD, B.ATTACK}),
    ("benutzen (Tür)",    {B.USE}),
    ("seitlich links",    {B.MOVE_LEFT}),
    ("seitlich rechts",   {B.MOVE_RIGHT}),
    ("rückwärts",         {B.MOVE_BACKWARD}),
]
ACTION_VECS = [[1 if b in combo else 0 for b in BUTTONS] for _, combo in ACTIONS]

V = vzd.GameVariable
VARS = [V.HEALTH, V.ARMOR, V.SELECTED_WEAPON_AMMO, V.KILLCOUNT, V.ITEMCOUNT, V.SECRETCOUNT,
        V.DAMAGECOUNT, V.DAMAGE_TAKEN, V.POSITION_X, V.POSITION_Y, V.DEAD]

OBS_W, OBS_H = 64, 48       # Auflösung, die das Modell sieht
FRAME_SKIP = 4              # jede Aktion wird 4 Tics gehalten (≈ 8,75 Entscheidungen/s)
CELL = 96                   # Rastergröße für die Erkundungsbelohnung (Map-Einheiten)

# Belohnungen – hier lässt sich das Verhalten formen
REWARDS = {
    "kill": 1.0,            # Gegner besiegt
    "damage_dealt": 0.01,   # pro Schadenspunkt am Gegner
    "damage_taken": -0.01,  # pro eigenem Schadenspunkt
    "explore": 0.04,        # neues Kartenfeld betreten
    "item": 0.1,            # Gegenstand aufgesammelt
    "secret": 0.5,          # Geheimraum gefunden
    "death": -1.0,
    "exit": 5.0,            # Level geschafft
    "step": -0.001,         # leichter Zeitdruck
}


def find_wad(game: str) -> tuple[str, bool]:
    """Pfad zur WAD; zweiter Wert True = Original, False = Freedoom."""
    g = GAMES[game]
    for name in g["wads"]:
        p = os.path.join(WAD_DIR, name)
        if os.path.exists(p):
            return p, True
    return os.path.join(VZ_DIR, g["free"]), False


class DoomEnv:
    def __init__(self, game="doom2", map_name="MAP01", skill=2, timeout_s=120):
        self.game, self.map, self.skill, self.timeout_s = game, map_name, skill, timeout_s
        self.dg: vzd.DoomGame | None = None
        self.prev_obs = None
        self._start()

    # ------------------------------------------------------------------ #
    def _start(self):
        if self.dg:
            self.dg.close()
        wad, original = find_wad(self.game)
        self.wad_name, self.original = os.path.basename(wad), original
        g = vzd.DoomGame()
        g.set_doom_game_path(wad)
        g.set_doom_map(self.map)
        g.set_doom_skill(self.skill)
        g.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_render_hud(False)
        g.set_render_crosshair(True)
        g.set_render_weapon(True)
        g.set_render_decals(False)
        g.set_render_particles(False)
        g.set_window_visible(False)
        g.set_sound_enabled(False)
        g.set_available_buttons(BUTTONS)
        g.set_available_game_variables(VARS)
        g.set_episode_timeout(int(self.timeout_s * 35))
        g.set_mode(vzd.Mode.PLAYER)
        g.init()
        self.dg = g

    def configure(self, game=None, map_name=None, skill=None):
        if game and game not in GAMES:
            raise ValueError("Unbekanntes Spiel")
        self.game = game or self.game
        if map_name not in GAMES[self.game]["maps"]:
            map_name = GAMES[self.game]["maps"][0]
        self.map = map_name
        self.skill = skill or self.skill
        self._start()
        return self.reset()

    def close(self):
        if self.dg:
            self.dg.close()

    # ------------------------------------------------------------------ #
    def _vars(self):
        return dict(zip([v.name for v in VARS], self.dg.get_state().game_variables))

    def _obs(self):
        st = self.dg.get_state()
        frame = st.screen_buffer  # 240x320x3
        small = np.asarray(Image.fromarray(frame).resize((OBS_W, OBS_H), Image.BILINEAR),
                           dtype=np.float32) / 255.0
        gray = small.mean(axis=2)
        motion = gray - (self.prev_gray if self.prev_gray is not None else gray)
        self.prev_gray = gray
        obs = np.concatenate([small, motion[..., None]], axis=2)  # H x W x 4
        return frame, obs

    def _scalar_state(self, v, last_action):
        s = np.zeros(4 + len(ACTIONS), dtype=np.float32)
        s[0] = v["HEALTH"] / 100.0
        s[1] = v["ARMOR"] / 100.0
        s[2] = min(v["SELECTED_WEAPON_AMMO"], 200) / 50.0
        s[3] = 1.0 if v["SELECTED_WEAPON_AMMO"] <= 0 else 0.0
        if last_action is not None:
            s[4 + last_action] = 1.0
        return s

    def reset(self):
        self.dg.new_episode()
        self.prev_gray = None
        self.visited = set()
        self.last = self._vars()
        self._visit(self.last)
        self.ep = {"return": 0.0, "steps": 0, "kills": 0, "items": 0, "secrets": 0, "cells": 1,
                   "damage_dealt": 0, "damage_taken": 0}
        frame, obs = self._obs()
        return frame, obs, self._scalar_state(self.last, None), self.last

    def _visit(self, v):
        c = (int(v["POSITION_X"] // CELL), int(v["POSITION_Y"] // CELL))
        if c in self.visited:
            return False
        self.visited.add(c)
        return True

    def step(self, a: int):
        self.dg.make_action(ACTION_VECS[a], FRAME_SKIP)
        done = self.dg.is_episode_finished()
        dead = self.dg.is_player_dead()
        parts = {"step": REWARDS["step"]}
        if not done:
            v = self._vars()
            L = self.last
            d = lambda k: v[k] - L[k]  # noqa: E731
            if d("KILLCOUNT") > 0:
                parts["kill"] = REWARDS["kill"] * d("KILLCOUNT"); self.ep["kills"] += int(d("KILLCOUNT"))
            if d("DAMAGECOUNT") > 0:
                parts["damage_dealt"] = REWARDS["damage_dealt"] * d("DAMAGECOUNT")
                self.ep["damage_dealt"] += int(d("DAMAGECOUNT"))
            if d("DAMAGE_TAKEN") > 0:
                parts["damage_taken"] = REWARDS["damage_taken"] * d("DAMAGE_TAKEN")
                self.ep["damage_taken"] += int(d("DAMAGE_TAKEN"))
            if d("ITEMCOUNT") > 0:
                parts["item"] = REWARDS["item"] * d("ITEMCOUNT"); self.ep["items"] += int(d("ITEMCOUNT"))
            if d("SECRETCOUNT") > 0:
                parts["secret"] = REWARDS["secret"] * d("SECRETCOUNT"); self.ep["secrets"] += int(d("SECRETCOUNT"))
            if self._visit(v):
                parts["explore"] = REWARDS["explore"]; self.ep["cells"] += 1
            self.last = v
        else:
            if dead:
                parts["death"] = REWARDS["death"]
            elif self.dg.get_episode_time() < self.timeout_s * 35 - FRAME_SKIP:
                parts["exit"] = REWARDS["exit"]
        r = float(sum(parts.values()))
        self.ep["return"] += r
        self.ep["steps"] += 1
        outcome = None
        if done:
            outcome = "tot" if dead else ("Level geschafft" if "exit" in parts else "Zeit abgelaufen")
            return None, None, None, r, True, parts, outcome
        frame, obs = self._obs()
        return frame, obs, self._scalar_state(self.last, a), r, False, parts, outcome

    def info(self):
        return {"game": self.game, "title": GAMES[self.game]["title"], "map": self.map,
                "skill": self.skill, "wad": self.wad_name, "original": self.original}
