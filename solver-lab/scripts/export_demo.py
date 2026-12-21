"""把預先解好的 spot 匯出成靜態 JSON,給 ui/ 的唯讀展示版(GitHub Pages)用。

用法(先在另一個終端跑 `slab serve --port 8799`):
    python scripts/export_demo.py [--port 8799] [--only id1,id2]

輸出:ui/demo/spots.json(清單)+ ui/demo/<id>.json(每個 spot 的整棵樹節點)。
每個節點 = navigate 回的 NodeInfo + strategy(決策節點)+ values[0/1]。
機會節點(發牌)只展開 spot 裡 `cards` 指定的牌,避免檔案爆量。
"""
import argparse
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "ui", "demo")

BTN_OPEN = "22+,A2s+,K2s+,Q4s+,J6s+,T6s+,96s+,85s+,75s+,64s+,54s,A2o+,K8o+,Q9o+,J9o+,T8o+,98o"
BB_CALL = ("QQ-22,AQs-A2s,KQs-K2s,QJs-Q4s,JTs-J6s,T9s-T6s,98s-96s,87s-85s,75s+,64s+,53s+,43s,"
           "AQo-A2o,KQo-K8o,QJo-Q9o,JTo-J9o,T9o-T8o,98o")
THREEBET_BB = "TT+,AQs+,AKo,A5s-A4s,K9s,76s,65s"
THREEBET_CALL = "JJ-77,AKs-ATs,KTs+,QTs+,JTs,T9s,98s,AKo-AQo"

SPOTS = [
    {
        "id": "btn-bb-river",
        "name": "BTN vs BB 單加注・河牌",
        "desc": "T♦9♦6♥ 4♣ 2♠,BTN 開池 BB 跟注,過到河牌。下注 33%/75%/all-in,可加注。",
        "quick": "btnbb",
        "spot": {
            "oop_range": BB_CALL, "ip_range": BTN_OPEN,
            "flop": "Td9d6h", "turn": "4c", "river": "2s",
            "pot": 11, "stack": 195, "bet_sizes": "33%,75%", "raise_sizes": "2.5x",
            "initial_state": "river", "iterations": 1000, "target_exploitability": 0.03,
        },
    },
    {
        "id": "btn-bb-turn",
        "name": "BTN vs BB 單加注・轉牌",
        "desc": "K♠7♥2♦ 8♣,轉牌起始。河牌只收錄 A♥、7♣、Q♦、3♠ 四張代表牌。",
        "quick": "btnbb",
        "cards": ["Ah", "7c", "Qd", "3s"],
        "spot": {
            "oop_range": BB_CALL, "ip_range": BTN_OPEN,
            "flop": "Ks7h2d", "turn": "8c",
            "pot": 11, "stack": 195, "bet_sizes": "50%,100%", "raise_sizes": "2.5x",
            "initial_state": "turn", "iterations": 600, "target_exploitability": 0.05,
        },
    },
    {
        "id": "bb-btn-3bet-river",
        "name": "BB 3-bet vs BTN・河牌",
        "desc": "A♠J♥5♣ 5♦ 9♠,BB 3-bet、BTN 跟注的低 SPR 河牌。",
        "quick": "bb3bet",
        "spot": {
            "oop_range": THREEBET_BB, "ip_range": THREEBET_CALL,
            "flop": "AsJh5c", "turn": "5d", "river": "9s",
            "pot": 46, "stack": 176, "bet_sizes": "33%,75%", "raise_sizes": "2.5x",
            "initial_state": "river", "iterations": 1000, "target_exploitability": 0.1,
        },
    },
]


def post(port, path, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), method="POST")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}") as r:
        return json.loads(r.read())


def api(port, req):
    j = post(port, "/api", req)
    if not j.get("ok"):
        raise RuntimeError(j.get("error"))
    return j["result"]


def card_index(c):
    return "23456789TJQKA".index(c[0].upper()) * 4 + "cdhs".index(c[1].lower())


def rnd(xs, nd):
    return [round(x, nd) for x in xs]


def slim_strategy(st):
    st = dict(st)
    st["strategy"] = rnd(st["strategy"], 4)
    return st


def slim_values(v):
    v = dict(v)
    v["ev"] = rnd(v["ev"], 3)
    v["equity"] = rnd(v["equity"], 4)
    return v


def export(port, sp):
    print(f"== {sp['id']}: solving…", flush=True)
    r = post(port, "/api/solve", {"spot": sp["spot"], "gpu": False})
    if not r.get("ok"):
        raise RuntimeError(r.get("error"))
    while True:
        st = get(port, "/api/status")
        if st["phase"] in ("done", "error"):
            break
        print(f"   {st.get('iter')}/{st.get('total')} expl={st.get('exploitability')}", end="\r", flush=True)
        time.sleep(1)
    if st["phase"] == "error":
        raise RuntimeError(st.get("error"))
    result = st["result"]
    print(f"\n   done, expl={result['exploitability']:.4f}", flush=True)

    cards = set(sp.get("cards", []))
    nodes = {}
    hands = {}  # 手牌清單每位玩家固定 → 只存一次,節點內省略
    shard_of = {}  # 發牌後的子樹各自一個檔(按需載入):history key → shard 根 key
    queue = [([], "")]
    while queue:
        hist, shard = queue.pop(0)
        node = api(port, {"cmd": "navigate", "history": hist})
        entry = {"node": node}
        if not node["is_terminal"] and not node["is_chance"]:
            s = api(port, {"cmd": "strategy"})
            hands.setdefault(str(s["player"]), s["hands"])
            s = slim_strategy(s)
            del s["hands"]
            entry["strategy"] = s
        if not node["is_chance"]:
            vals = []
            for p in (0, 1):
                try:
                    v = api(port, {"cmd": "values", "player": p})
                    hands.setdefault(str(p), v["hands"])
                    v = slim_values(v)
                    del v["hands"]
                    vals.append(v)
                except RuntimeError:
                    vals.append(None)
            entry["values"] = vals
        key = ",".join(map(str, hist))
        nodes[key] = entry
        shard_of[key] = shard
        if node["is_terminal"]:
            continue
        for i, a in enumerate(node["available_actions"]):
            if a["kind"] == "chance" and a.get("card") not in cards:
                continue
            # 機會節點的 history 元素 = 牌索引(rank*4+suit),不是動作序號
            step = card_index(a["card"]) if a["kind"] == "chance" else i
            child = hist + [step]
            queue.append((child, ",".join(map(str, child)) if a["kind"] == "chance" else shard))
        print(f"   nodes={len(nodes)} queue={len(queue)}", end="\r", flush=True)

    for old in os.listdir(OUT):
        if old.startswith(sp["id"] + "."):
            os.remove(os.path.join(OUT, old))
    roots = sorted({v for v in shard_of.values() if v})
    shards = {r: f"{sp['id']}.s{n}.json" for n, r in enumerate(roots)}

    def dump(name, obj):
        path = os.path.join(OUT, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        return os.path.getsize(path)

    for r, name in shards.items():
        dump(name, {k: v for k, v in nodes.items() if shard_of[k] == r})
    size = dump(sp["id"] + ".json", {
        "result": result, "hands": hands, "shards": shards,
        "nodes": {k: v for k, v in nodes.items() if not shard_of[k]},
    })
    print(f"\n   wrote {sp['id']} (base {size / 1e6:.1f} MB, {len(shards)} shards, {len(nodes)} nodes)")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    index_path = os.path.join(OUT, "spots.json")
    index = {}
    if os.path.exists(index_path):
        index = {s["id"]: s for s in json.load(open(index_path, encoding="utf-8"))}
    for sp in SPOTS:
        if only and sp["id"] not in only:
            continue
        result = export(a.port, sp)
        index[sp["id"]] = {k: v for k, v in sp.items()} | {"exploitability": result["exploitability"]}
    ordered = [index[s["id"]] for s in SPOTS if s["id"] in index]
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
