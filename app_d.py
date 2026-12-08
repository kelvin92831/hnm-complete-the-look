# -*- coding: utf-8 -*-
"""
app_d.py — Part II(D) 應用原型：穿搭補完（Complete the Look）
=============================================================

情境：顧客正在看一件 H&M 商品（起點商品），系統從「其他品類」找出向量最相近的單品
（鞋子、包包、下身…），湊成一套穿搭。每個目標品類就是一次 Filtered ANN 查詢：
    查詢向量 ＝ 起點商品的向量
    過濾條件 ＝ product_group_name ＝ 目標品類（可再加顏色、客群）

底層直接使用繳交版的方法 C（team12_method.py 的 SelectivityRouter：ef_base=150、
bias=4、每個常用條件值一個子索引），資料、基準 A／B 也都用官方評測程式
（filtered_bench.py）的 Context、Exact、HNSWPostFilter，
所以這裡看到的路線與耗時，和官方評測的方法 C 是同一份程式。
- 只有「品類」一個條件 → 走該品類的子索引（只含該品類的商品，跨品類查詢也找得到）。
- 再加顏色／客群 → 交集後依合格數走精確比對或 HNSW＋位元圖。
- 「跨品類保護」（預設開）：目標品類 ≠ 起點品類時一律走精確比對。查詢向量離合格商品很遠時，
  子索引或 HNSW＋位元圖都可能漏掉最像的幾件（從鞋子找上身，子索引 ef 加到 2000 Recall 仍只有 0.93），
  精確比對最多掃 4.3 萬筆、約 15–50 ms，換到 Recall＝1。

執行（啟動時要建子索引，約 2 分鐘、記憶體峰值約 4–5 GB；步驟見 README.md）：
    python app_d.py            # 開啟網頁介面 http://127.0.0.1:7860
    python app_d.py --eval     # 只跑評測、印出表格
"""

# ---------------------------------------------------------------------------
# 0. 匯入與設定
# ---------------------------------------------------------------------------
import argparse
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_PY = os.path.join(HERE, "filtered_bench.py")      # 課程提供的官方評測程式（未修改）
METHOD_PY = os.path.join(HERE, "team12_method.py")      # 第 12 組繳交的方法 C

GROUP, COLOUR, AUDIENCE = "product_group_name", "perceived_colour_master_name", "index_group_name"
SHOW_FIELDS = ["prod_name", "product_type_name", GROUP, COLOUR, AUDIENCE, "detail_desc"]
ANY = "（不限）"
DEFAULT_TARGETS = ["Garment Lower body", "Shoes", "Accessories"]


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. 載入資料與三種搜尋器
# ---------------------------------------------------------------------------
class Outfitter:
    """持有資料、索引與搜尋器；介面與評測共用。"""

    def __init__(self, data_dir, ef_base=150, bias=4.0, verbose=True):
        t0 = time.perf_counter()
        bench = _load_module(BENCH_PY, "filtered_bench")
        method = _load_module(METHOD_PY, "team12_method")
        payload = bench.PayloadIndex.load(data_dir)
        X = bench.load_vectors(data_dir, "cosine")
        self.ctx = ctx = bench.Context(data_dir, X, payload, "cosine")
        self.n = ctx.n
        # 顯示用欄位：從 payloads.jsonl 讀（第 i 行＝第 i 個向量）
        self.meta = {f: [] for f in SHOW_FIELDS}
        with open(os.path.join(data_dir, "payloads.jsonl"), encoding="utf-8") as f:
            for line in f:
                p = json.loads(line)
                for k in SHOW_FIELDS:
                    self.meta[k].append(p.get(k) or "")
        self.name_lower = np.array([s.lower() for s in self.meta["prod_name"]], dtype=object)
        self.A = bench.Exact()
        self.B = bench.HNSWPostFilter(candidates=100)
        self.C = method.SelectivityRouter(ef_base=ef_base, bias=bias, sub_min=1000, sub_ef=160)
        for m in (self.A, self.B, self.C):
            m.build(ctx)
        self.groups = self._values(GROUP)
        self.colours = self._values(COLOUR)
        self.audiences = self._values(AUDIENCE)
        self.load_s = time.perf_counter() - t0

    def _values(self, field):
        cnt = {}
        for v in self.meta[field]:
            if v:
                cnt[v] = cnt.get(v, 0) + 1
        return sorted(cnt, key=lambda v: -cnt[v])

    # ---- 起點商品 ----
    def find_items(self, keyword, limit=30):
        kw = (keyword or "").strip().lower()
        if not kw:
            return []
        return [i for i, s in enumerate(self.name_lower) if kw in s][:limit]

    def label(self, i):
        m = self.meta
        return f"{m['prod_name'][i]}｜{m['product_type_name'][i]}｜{m[COLOUR][i]}｜{m[GROUP][i]}｜#{i}"

    # ---- 條件與搜尋 ----
    @staticmethod
    def condition(group, colour=None, audience=None):
        parts = [{GROUP: {"match": {"value": group}}}]
        if colour and colour != ANY:
            parts.append({COLOUR: {"match": {"value": colour}}})
        if audience and audience != ANY:
            parts.append({AUDIENCE: {"match": {"value": audience}}})
        return {"and": parts}

    def route(self, cond):
        """方法 C 對這個條件會走哪條路線（與 SelectivityRouter.search 的判斷相同）。"""
        c = self.C
        parts = c._simple_matches(cond)
        if parts is not None and len(parts) == 1 and parts[0][1] in c.sub.get(parts[0][0], {}):
            return "子索引（sub-HNSW）"
        ids, _ = c._eligible(cond)
        n = self.n if ids is None else len(ids)
        if n == 0:
            return "無合格商品"
        return "精確比對" if n <= c.exact_max else "HNSW＋位元圖"

    def search(self, method, seed, group, k, colour=None, audience=None, protect=True):
        """回傳（編號陣列, 分數陣列, 路線, 合格數, 毫秒）。起點商品本身會被排除。

        method：'A'（精確）、'B'（HNSW＋後過濾）、'C'（方法 C）、'D'（方法 C＋跨品類保護）。
        """
        q = self.ctx.X[seed]
        cond = self.condition(group, colour, audience)
        same = self.meta[GROUP][seed] == group
        kk = k + 1 if same else k                     # 同品類時多抓一個，再去掉起點商品自己
        route = {"A": "精確比對", "B": "HNSW＋後過濾"}.get(method) or self.route(cond)
        t = time.perf_counter()
        if method == "A":
            ids = self.A.search(q, cond, kk)
        elif method == "B":
            ids = self.B.search(q, cond, kk)
        elif method == "D" and protect and not same:
            ids = self.C._exact(self.C._eligible(cond)[0], q, kk)
            route = "精確比對（跨品類保護）"
        else:
            ids = self.C.search(q, cond, kk)
        ms = (time.perf_counter() - t) * 1000
        ids = np.asarray([i for i in ids if i != seed][:k], dtype=np.int64)
        sc = self.ctx.scores_rows(ids, q) if len(ids) else np.empty(0, dtype=np.float32)
        n = int(self.ctx.payload.mask(cond).sum())
        return ids, sc, route, n, ms


# ---------------------------------------------------------------------------
# 2. 評測：跨品類查詢下 A／B／C／D 的比較（文件第 4 節的數字）
# ---------------------------------------------------------------------------
def evaluate(app, n_seeds=100, k=10, seed_group="Garment Full body", targets=None, colour=None, rng_seed=0):
    targets = targets or ["Garment Full body", "Garment Upper body", "Garment Lower body", "Accessories", "Shoes"]
    pool = [i for i, g in enumerate(app.meta[GROUP]) if g == seed_group]
    seeds = np.random.default_rng(rng_seed).choice(pool, size=n_seeds, replace=False)
    rows = []
    for g in targets:
        stats = {m: {"rec": [], "ret": [], "zero": 0, "ms": []} for m in "BCD"}
        n_elig = None
        for s in seeds:
            gt, _, _, n_elig, _ = app.search("A", s, g, k, colour=colour)
            gt = set(gt.tolist())
            for m in "BCD":
                ids, _, _, _, ms = app.search(m, s, g, k, colour=colour)
                st = stats[m]
                st["ret"].append(len(ids))
                st["zero"] += len(ids) == 0
                st["ms"].append(ms)
                if gt:
                    st["rec"].append(len(gt & set(ids.tolist())) / len(gt))
        row = {"target": g, "n_elig": n_elig}
        for m in "BCD":
            st = stats[m]
            row[m] = (float(np.mean(st["rec"])) if st["rec"] else float("nan"),
                      float(np.mean(st["ret"])), st["zero"] / n_seeds, float(np.mean(st["ms"])))
        rows.append(row)
    return rows


def print_eval(rows, title):
    print(f"\n=== {title} ===")
    print(f"{'目標品類':12s} {'合格數':>7s} | {'B Recall':>8s} {'B回傳':>6s} {'B零筆':>6s} {'B ms':>6s} | "
          f"{'C Recall':>8s} {'C ms':>6s} | {'D Recall':>8s} {'D ms':>6s}")
    for r in rows:
        b, c, d = r["B"], r["C"], r["D"]
        print(f"{r['target'].replace('Garment ', ''):12s} {r['n_elig']:>7,} | {b[0]:8.3f} {b[1]:6.1f} {b[2]:6.0%} {b[3]:6.2f} | "
              f"{c[0]:8.3f} {c[3]:6.2f} | {d[0]:8.3f} {d[3]:6.2f}")


# ---------------------------------------------------------------------------
# 3. 網頁介面（Gradio）
# ---------------------------------------------------------------------------
def build_ui(app):
    import gradio as gr
    import pandas as pd

    def on_find(keyword):
        hits = app.find_items(keyword)
        choices = [(app.label(i), i) for i in hits]
        msg = f"找到 {len(hits)} 件（最多列 30 件）" if hits else "找不到，換個關鍵字（例如 dress、jeans、boot）"
        return gr.update(choices=choices, value=hits[0] if hits else None), msg

    def on_random():
        i = int(np.random.default_rng().integers(app.n))
        return gr.update(choices=[(app.label(i), i)], value=i), "隨機挑了一件"

    def seed_card(i):
        m = app.meta
        desc = m["detail_desc"][i]
        return (f"### 起點商品：{m['prod_name'][i]}\n"
                f"- 類型：{m['product_type_name'][i]}（{m[GROUP][i]}）\n"
                f"- 顏色：{m[COLOUR][i]}；客群：{m[AUDIENCE][i]}\n"
                f"- 描述：{desc[:160]}{'…' if len(desc) > 160 else ''}")

    def on_run(seed, targets, colour, audience, k, protect, compare_b):
        if seed is None:
            return "請先選一件起點商品", None, None
        seed, k = int(seed), int(k)
        result_rows, stat_rows = [], []
        for g in targets or []:
            ids, sc, route, n, ms = app.search("D", seed, g, k, colour, audience, protect=protect)
            for r, (i, s) in enumerate(zip(ids, sc), 1):
                result_rows.append({"品類": g, "名次": r, "商品": app.meta["prod_name"][i],
                                    "類型": app.meta["product_type_name"][i], "顏色": app.meta[COLOUR][i],
                                    "相似度": round(float(s), 3)})
            stat = {"品類": g, "合格數": n, "選擇率": f"{n / app.n:.2%}", "路線": route,
                    "耗時 ms": round(ms, 2), "回傳筆數": len(ids)}
            if compare_b:
                bids, _, _, _, bms = app.search("B", seed, g, k, colour, audience)
                stat["B 回傳筆數"] = len(bids)
                stat["B 耗時 ms"] = round(bms, 2)
            stat_rows.append(stat)
        return seed_card(seed), pd.DataFrame(result_rows), pd.DataFrame(stat_rows)

    with gr.Blocks(title="穿搭補完 Complete the Look") as demo:
        gr.Markdown("# 穿搭補完（Complete the Look）\n挑一件商品，從其他品類找出風格最接近的單品。"
                    "底層是 Filtered ANN：查詢向量＝起點商品，條件＝目標品類（＋顏色、客群）。")
        with gr.Row():
            with gr.Column(scale=1):
                kw = gr.Textbox(label="1. 用商品名稱找起點商品", placeholder="例如 dress、jeans、boot")
                with gr.Row():
                    btn_find = gr.Button("搜尋名稱")
                    btn_rand = gr.Button("隨機一件")
                find_msg = gr.Markdown()
                seed = gr.Dropdown(label="起點商品", choices=[], interactive=True)
                targets = gr.CheckboxGroup(app.groups[:8], value=DEFAULT_TARGETS, label="2. 要補哪些品類")
                colour = gr.Dropdown([ANY] + app.colours, value=ANY, label="顏色（選填）")
                audience = gr.Dropdown([ANY] + app.audiences, value=ANY, label="客群（選填）")
                k = gr.Slider(3, 10, value=5, step=1, label="每個品類幾件")
                protect = gr.Checkbox(value=True, label="跨品類保護（目標品類不同時走精確比對）")
                compare_b = gr.Checkbox(value=True, label="同時跑基準 B 做對照")
                btn_run = gr.Button("3. 補完穿搭", variant="primary")
            with gr.Column(scale=2):
                card = gr.Markdown()
                stats = gr.Dataframe(label="每個品類的搜尋過程（合格數、路線、耗時；B 對照）")
                results = gr.Dataframe(label="推薦結果")
        btn_find.click(on_find, kw, [seed, find_msg])
        kw.submit(on_find, kw, [seed, find_msg])
        btn_rand.click(on_random, None, [seed, find_msg])
        btn_run.click(on_run, [seed, targets, colour, audience, k, protect, compare_b], [card, results, stats])
    return demo


# ---------------------------------------------------------------------------
# 4. 主程式
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Part II(D) 穿搭補完原型")
    ap.add_argument("--data", default=os.path.join(HERE, "data", "hnm"))
    ap.add_argument("--ef-base", type=int, default=150)
    ap.add_argument("--bias", type=float, default=4.0)
    ap.add_argument("--eval", action="store_true", help="不開介面，只跑跨品類評測")
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    app = Outfitter(args.data, ef_base=args.ef_base, bias=args.bias)
    print(f"[app_d] 載入完成：{app.n:,} 件商品，{app.load_s:.1f} 秒；exact_max = {app.C.exact_max:,}", flush=True)
    if args.eval:
        print_eval(evaluate(app, n_seeds=args.n_seeds), "起點＝Full body，k=10")
        print_eval(evaluate(app, n_seeds=args.n_seeds, colour="Black"), "起點＝Full body，k=10，顏色＝Black")
        print_eval(evaluate(app, n_seeds=args.n_seeds, seed_group="Shoes",
                            targets=["Shoes", "Garment Full body", "Garment Upper body", "Garment Lower body", "Accessories"]),
                   "起點＝Shoes，k=10")
        return
    build_ui(app).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
