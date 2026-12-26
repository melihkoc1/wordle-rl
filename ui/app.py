"""Wordle RL arayüzü: 4 algoritmayı ayrı ayrı seçip çalıştırma.

    ./ui/kurulum.sh                    # branch'leri .worktrees/ altına açar (ilk sefer)
    venv/bin/python ui/app.py          # http://127.0.0.1:8000

Yalnızca standart kütüphane kullanır; algoritmalar worker.py alt süreçlerinde çalışır.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI = Path(__file__).resolve().parent
ROOT = UI.parent
TREES = ROOT / ".worktrees"

ALGOS = {
    "qlearning": {
        "name": "Q-Learning", "branch": "q-learning",
        "desc": "Kelimeyi değil stratejiyi seçer: her turda Entropy, Minimax, LetterFrequency veya "
                "RandomConsistent arasından Q değeri en yüksek olanı oynatır.",
        "model": lambda s: TREES / "q-learning/results/q_policy.csv", "seeds": [0],
        "fix": "./ui/kurulum.sh çalıştırın.",
    },
    "dqn": {
        "name": "Masked DQN", "branch": "masked-dqn",
        "desc": "Dueling Double DQN. İpuçlarıyla tutarlı kelimeler arasından Q değeri en yüksek olanı oynar. "
                "Kendi kelime listesini kullanır.",
        "model": lambda s: UI / f"models/dqn_word_features_seed{s}.pt", "seeds": range(5),
        "fix": "Model henüz eğitilmemiş. venv/bin/python ui/dqn_egit.py çalıştırın.",
    },
    "maskppo": {
        "name": "MaskablePPO", "branch": "maskppo",
        "desc": "Sıfırdan eğitilmiş politika ağı. 659 boyutlu gözlemle hangi kelimelerin aday kaldığını doğrudan görür.",
        "model": lambda s: ROOT / f"runs/mask1_ent0.01/seed_{s}/best_model.zip", "seeds": range(5),
        "fix": "runs/ altında model yok. maskppo branch'inde train_maskable_ppo.py --mode train çalıştırın.",
    },
    "bcppo": {
        "name": "BC + PPO", "branch": "behavior-cloning",
        "desc": "Önce entropi uzmanını taklit ederek öğrenir (Behavior Cloning), sonra PPO ile ince ayar yapılır.",
        "model": lambda s: TREES / f"behavior-cloning/results/bc_ppo_models/bc_ppo_seed{s}.zip", "seeds": range(5),
        "fix": "./ui/kurulum.sh çalıştırın.",
    },
}


def available_seeds(algo: str) -> list[int]:
    a = ALGOS[algo]
    if not (TREES / a["branch"]).exists():
        return []
    return [s for s in a["seeds"] if a["model"](s).exists()]


class Worker:
    """Bir algoritmanın alt süreci; ilk istekte açılır, istekler sırayla işlenir."""

    def __init__(self, algo: str):
        self.algo, self.proc, self.lock = algo, None, threading.Lock()

    def ask(self, req: dict) -> dict:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                # DONTWRITEBYTECODE: branch'ler __pycache__ dosyalarını izliyor, değişmesinler
                self.proc = subprocess.Popen(
                    [sys.executable, str(UI / "worker.py"), self.algo],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"})
            try:
                self.proc.stdin.write(json.dumps(req) + "\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
            except BrokenPipeError:
                line = ""
            return json.loads(line) if line else {"error": "Algoritma süreci kapandı; ayrıntı terminalde."}


WORKERS = {k: Worker(k) for k in ALGOS}


class Handler(BaseHTTPRequestHandler):
    def send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code: int = 200) -> None:
        self.send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/":
            self.send(200, (UI / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/algos":
            self.json([{"id": k, **{f: a[f] for f in ("name", "branch", "desc", "fix")},
                        "seeds": available_seeds(k)} for k, a in ALGOS.items()])
        else:
            self.json({"error": "Bulunamadı"}, 404)

    def do_POST(self):
        # JSON içerik türü şartı, başka sitelerin tarayıcı üzerinden istek atmasını engeller
        if self.path != "/api/run" or self.headers.get_content_type() != "application/json":
            return self.json({"error": "Geçersiz istek"}, 400)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            algo, cmd, seed = req["algo"], req["cmd"], int(req.get("seed", 0))
            word = str(req.get("word") or "")
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.json({"error": "Geçersiz istek"}, 400)
        if algo not in ALGOS:
            return self.json({"error": "Bilinmeyen algoritma"}, 400)
        if seed not in available_seeds(algo):
            return self.json({"error": ALGOS[algo]["fix"]}, 409)
        res = WORKERS[algo].ask({"cmd": cmd, "seed": seed, "word": word})
        self.json(res, 422 if "error" in res else 200)

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"Arayüz: http://127.0.0.1:{a.port}  (kapatmak için Ctrl+C)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for w in WORKERS.values():
            if w.proc:
                w.proc.terminate()


if __name__ == "__main__":
    main()
