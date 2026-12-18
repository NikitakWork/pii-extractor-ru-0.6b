"""Бенчмарк GGUF-модели через llama-server (llama.cpp).
Метрики: valid_json (строгий парс всего ответа в объект), field F1 (микро, по парам путь/значение),
exact match (полное совпадение объекта после нормализации). temperature=0.
"""
import argparse, json, subprocess, time, urllib.request, collections, re, sys, os, signal
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--caps", default="", help="src=N,src=N")
ap.add_argument("--port", type=int, default=8089)
ap.add_argument("--parallel", type=int, default=4)
ap.add_argument("--ctx", type=int, default=16384)
ap.add_argument("--max-tokens", type=int, default=1024)
ap.add_argument("--no-think", action="store_true", help="enable_thinking=false в шаблоне (для базовых Qwen3)")
a = ap.parse_args()

caps = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.caps.split(",") if kv}
rows, cnt = [], collections.Counter()
for line in open(a.test, encoding="utf-8"):
    r = json.loads(line)
    if r["src"] in caps and cnt[r["src"]] >= caps[r["src"]]:
        continue
    cnt[r["src"]] += 1
    rows.append(r)
print("samples:", dict(cnt), flush=True)


def norm(v):
    if isinstance(v, str):
        return " ".join(v.split()).lower()
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def flat(o, path="", out=None):
    out = collections.Counter() if out is None else out
    if isinstance(o, dict):
        if not o and path:
            out[(path, "{}")] += 1
        for k, v in o.items():
            flat(v, f"{path}.{k}" if path else k, out)
    elif isinstance(o, list):
        if not o:
            out[(path, "[]")] += 1
        for v in o:
            flat(v, path, out)
    else:
        out[(path, norm(o))] += 1
    return out


def lenient(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


srv = subprocess.Popen(["llama-server", "-m", a.gguf, "--port", str(a.port), "-c", str(a.ctx), "--parallel",
                        str(a.parallel), "-ngl", "99", "--jinja", "--no-webui", "--log-disable"],
                       stdout=subprocess.DEVNULL, stderr=open(a.out + ".server.log", "w"))
base = f"http://127.0.0.1:{a.port}"
try:
    for _ in range(240):
        try:
            if urllib.request.urlopen(base + "/health", timeout=2).status == 200: break
        except Exception: time.sleep(1)
    else:
        raise RuntimeError("llama-server не поднялся")

    def run(r):
        body = {"messages": r["messages"], "temperature": 0, "max_tokens": a.max_tokens, "stream": False}
        if a.no_think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = time.time()
        try:
            j = json.load(urllib.request.urlopen(req, timeout=600))
            txt = j["choices"][0]["message"]["content"] or ""
            tm = j.get("timings", {})
            return r, txt, time.time() - t, tm.get("predicted_per_second"), j.get("usage", {}).get("completion_tokens")
        except Exception as e:
            return r, "", time.time() - t, None, 0

    t0 = time.time()
    with ThreadPoolExecutor(a.parallel) as ex:
        res = list(ex.map(run, rows))
    wall = time.time() - t0
finally:
    srv.send_signal(signal.SIGTERM)
    try: srv.wait(10)
    except Exception: srv.kill()

per = collections.defaultdict(lambda: {"n": 0, "valid": 0, "exact": 0, "tp": 0, "fp": 0, "fn": 0})
samples = []
for r, txt, lat, tps, ntok in res:
    for key in (r["src"], "ALL"):
        s = per[key]
        s["n"] += 1
        gold = json.loads(r["gold"])
        try:
            strict = json.loads(txt.strip())
            ok = isinstance(strict, dict)
        except Exception:
            strict, ok = None, False
        s["valid"] += ok
        pred = strict if ok else lenient(txt)
        g, p = flat(gold), flat(pred) if pred is not None else collections.Counter()
        tp = sum((g & p).values())
        s["tp"] += tp; s["fp"] += sum(p.values()) - tp; s["fn"] += sum(g.values()) - tp
        s["exact"] += int(pred is not None and g == p)
    if len(samples) < 6:
        samples.append({"src": r["src"], "pred": txt[:600], "gold": r["gold"][:600]})

tps_vals = [x[3] for x in res if x[3]]
summary = {}
for k, s in per.items():
    P = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
    R = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
    summary[k] = {"n": s["n"], "valid_json": round(s["valid"] / s["n"], 4),
                  "field_f1": round(2 * P * R / (P + R), 4) if P + R else 0.0,
                  "precision": round(P, 4), "recall": round(R, 4), "exact_match": round(s["exact"] / s["n"], 4)}
out = {"gguf": os.path.basename(a.gguf), "metrics": summary, "wall_s": round(wall, 1),
       "gen_tok_per_s_mean": round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else None,
       "mean_latency_s": round(sum(x[2] for x in res) / len(res), 2), "samples": samples}
json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("gguf", "metrics", "wall_s", "gen_tok_per_s_mean", "mean_latency_s")},
                 ensure_ascii=False, indent=1))
