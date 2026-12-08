"""
Team 12 — Part II (C) 選擇率路由（Selectivity-aware routing），依助教公告的 plugin 介面實作。

執行：
    python filtered_bench.py hnm --queries 1000 --plugin team12_method.py

方法（與報告中的方法 C 相同，改用 filtered_bench 的 ctx）：
1. build()：把 ctx.payload.inverted 轉成「欄位 → 值 → 編號陣列」，並為較大的名單預先做好
   FAISS 位元圖（只處理 payload，不讀 tests.jsonl）；再實測這台電腦上「精確掃描」與
   「HNSW＋名單」的耗時，自動決定 exact_max。
   另外為常用條件欄位（--survey 列出的 6 個欄位）中合格數 > sub_min 的每個值，
   各建一個只含合格向量的小 HNSW（子索引，fp16 儲存）。這是預先處理 vectors 與 payloads，
   約需 2 分鐘、記憶體峰值約 4.3 GB。
2. search()：
   - 條件是 match.value 的 AND（H&M 全部屬於這種）→ 直接取出倒排名單（多個條件取交集）；
     其他形狀 → 交給 ctx.payload.mask()，保證語意與公告版完全相同。
   - 合格數 n = 0 → 回傳空清單。
   - 單一條件且該值有子索引 → 在子索引裡搜 3k 個候選（全部都合格，不需要 IDSelector），
     再用原始 float32 向量精確重排取前 k；候選不足時改用精確掃描。
   - n ≤ exact_max → 只對合格向量做精確計分（Recall = 1）。
   - 否則 → HNSW＋IDSelectorBitmap，efSearch = ef_base × s^(-power)（s = n / N），上限 ef_max。
   - HNSW 回傳不足 min(k, n) 個 → 改用精確掃描補齊。
   search() 不保留任何跨 query 的狀態（沒有快取），每個 query 獨立計算。
"""

import math
import time

import faiss
import numpy as np

AND_KEYS = ("and", "must")

# --survey 列出的 H&M 條件欄位；其他欄位的條件仍可正確處理，只是不走子索引
SUB_FIELDS = ("colour_group_name", "garment_group_name", "index_group_name",
              "product_group_name", "department_name", "product_type_name")


class SelectivityRouter:
    def __init__(self, ef_base=150, ef_max=1024, power=0.5, bias=4.0, exact_max=None,
                 M=32, ef_construction=80, bitmap_min=256, seed=0,
                 sub_fields=SUB_FIELDS, sub_min=1000, sub_ef=160, sub_M=32, sub_efc=200, sub_rerank=3):
        self.ef_base, self.ef_max, self.power = int(ef_base), int(ef_max), float(power)
        self.bias = float(bias)
        self.fixed_exact_max = exact_max
        self.M, self.efc = M, ef_construction
        self.bitmap_min = int(bitmap_min)
        self.seed = seed
        self.sub_fields = tuple(sub_fields or ())
        self.sub_min, self.sub_ef, self.sub_rerank = int(sub_min), int(sub_ef), int(sub_rerank)
        self.sub_M, self.sub_efc = int(sub_M), int(sub_efc)
        self.name = (f"Selectivity router + sub-HNSW (ef={ef_base}, bias={bias}, sub_ef={sub_ef})"
                     if self.sub_fields else f"Selectivity router (ef={ef_base}, bias={bias})")

    # ------------------------------------------------------------------ build
    def build(self, ctx):
        self.ctx = ctx
        self.n = ctx.n
        self.index = ctx.get_hnsw(self.M, self.efc)
        self.nbytes = (self.n + 7) // 8
        # 倒排名單（int64、遞增）；大名單預先做位元圖
        self.post, self.bits = {}, {}
        for field, inv in ctx.payload.inverted.items():
            d, b = {}, {}
            for v, ids in inv.items():
                ids = np.asarray(ids, dtype=np.int64)
                d[v] = ids
                if len(ids) >= self.bitmap_min:
                    m = np.zeros(self.n, dtype=bool)
                    m[ids] = True
                    b[v] = np.packbits(m, bitorder="little")
            self.post[field], self.bits[field] = d, b
        self.exact_max = (int(self.fixed_exact_max) if self.fixed_exact_max is not None
                          else self._calibrate())
        print(f"[{self.name}] exact_max = {self.exact_max:,}", flush=True)
        self._build_sub(ctx)

    def _build_sub(self, ctx):
        """每個常用條件值各建一個只含合格向量的 HNSW（fp16 儲存，搜尋後用 float32 重排）。"""
        t0 = time.perf_counter()
        self.sub, n_idx, n_vec = {}, 0, 0
        for field in self.sub_fields:
            d = {}
            for v, ids in self.post.get(field, {}).items():
                if len(ids) <= self.sub_min:
                    continue
                idx = faiss.IndexHNSWSQ(ctx.dim, faiss.ScalarQuantizer.QT_fp16, self.sub_M, ctx.faiss_metric())
                idx.hnsw.efConstruction = self.sub_efc
                xs = np.ascontiguousarray(ctx.X[ids])
                idx.train(xs)
                idx.add(xs)
                d[v] = (idx, ids)
                n_idx += 1
                n_vec += len(ids)
            self.sub[field] = d
        print(f"[{self.name}] {n_idx} sub-indexes, {n_vec:,} vectors, "
              f"built in {time.perf_counter() - t0:.0f}s", flush=True)

    def _search_sub(self, field, v, query, k):
        """有子索引就回傳結果清單；沒有則回傳 None。"""
        hit = self.sub.get(field, {}).get(v)
        if hit is None:
            return None
        idx, ids = hit
        kk = min(k * self.sub_rerank, len(ids))
        p = faiss.SearchParametersHNSW(efSearch=max(self.sub_ef, kk))
        _, I = idx.search(query.reshape(1, -1), kk, params=p)
        loc = I[0][I[0] >= 0]
        if len(loc) < min(k, len(ids)):
            return self._exact(ids, query, k)
        return self._exact(ids[loc], query, k)                 # 用原始向量精確重排

    def _calibrate(self, k=10, n_q=25, grid=tuple(round(0.01 * i, 2) for i in range(1, 16))):
        """隨機名單＋資料集內的隨機向量當查詢，量「精確」與「HNSW＋名單」的中位數耗時，
        找出「精確 ≤ bias × HNSW」的最大選擇率 s*，exact_max = s* × N。

        為了讓結果穩定：先暖機；每個選擇率量 n_q 次取中位數；連續兩個選擇率都不成立才停止
        （單次雜訊不會讓 exact_max 提早被截斷）。HNSW 的時間不含建位元圖，
        因為正式搜尋時大名單的位元圖已在 build() 預先做好。
        """
        rng = np.random.default_rng(self.seed)

        def sample(m):
            ids = np.sort(rng.choice(self.n, size=m, replace=False))
            q = np.ascontiguousarray(self.ctx.X[rng.integers(self.n)])
            mask = np.zeros(self.n, dtype=bool)
            mask[ids] = True
            return ids, q, np.packbits(mask, bitorder="little")

        for _ in range(5):                                     # 暖機
            ids, q, bits = sample(int(0.05 * self.n))
            self._exact(ids, q, k)
            self._ann(q, k, bits, self._ef(0.05, k))
        best, misses = 0.0, 0
        for s in grid:
            m = max(int(s * self.n), k + 1)
            t_ex, t_ann = [], []
            for _ in range(n_q):
                ids, q, bits = sample(m)
                t = time.perf_counter()
                self._exact(ids, q, k)
                t_ex.append(time.perf_counter() - t)
                t = time.perf_counter()
                self._ann(q, k, bits, self._ef(m / self.n, k))
                t_ann.append(time.perf_counter() - t)
            if float(np.median(t_ex)) <= self.bias * float(np.median(t_ann)):
                best, misses = s, 0
            else:
                misses += 1
                if misses >= 2:
                    break
        return max(int(best * self.n), 1000)

    # ------------------------------------------------------------------ helpers
    def _ef(self, s, k):
        s = min(max(s, 1e-9), 1.0)
        ef = int(math.ceil(self.ef_base * s ** (-self.power)))
        return int(min(max(ef, self.ef_base, k), max(self.ef_max, k)))

    def _exact(self, ids, q, k):
        s = self.ctx.scores_rows(ids, q)
        if len(s) > k:
            part = np.argpartition(-s, k - 1)[:k]
        else:
            part = np.arange(len(s))
        order = part[np.lexsort((ids[part], -s[part]))]   # 分數高到低，同分時編號小的在前
        return ids[order].tolist()

    def _ann(self, q, k, bits, ef):
        sel = faiss.IDSelectorBitmap(len(bits), faiss.swig_ptr(bits))
        params = faiss.SearchParametersHNSW(efSearch=int(ef), sel=sel)
        _, I = self.index.search(q.reshape(1, -1), k, params=params)
        return I[0][I[0] >= 0]

    def _simple_matches(self, cond):
        """條件若全是 {field: {"match": {"value": v}}} 的 AND，回傳 [(field, v), ...]；否則 None。"""
        if not isinstance(cond, dict) or len(cond) != 1:
            return None
        key, val = next(iter(cond.items()))
        items = val if isinstance(val, list) else [val]
        if key not in AND_KEYS:
            items, key = [cond], "and"
        out = []
        for c in items:
            if not isinstance(c, dict) or len(c) != 1 or "key" in c:
                return None
            field, rule = next(iter(c.items()))
            if field in AND_KEYS or not isinstance(rule, dict) or list(rule) != ["match"]:
                return None
            body = rule["match"]
            if not isinstance(body, dict) or list(body) != ["value"]:
                return None
            v = body["value"]
            try:
                hash(v)
            except TypeError:
                return None
            out.append((field, v))
        return out or None

    def _eligible(self, cond):
        """回傳（合格編號 int64 遞增, 位元圖或 None）。語意與 ctx.payload.mask 相同。"""
        if not cond:
            return None, None                                  # 沒有條件：全部合格
        parts = self._simple_matches(cond)
        if parts is None:
            m = self.ctx.payload.mask(cond)
            return np.flatnonzero(m), None
        empty = np.empty(0, dtype=np.int64)
        lists = []
        for field, v in parts:
            ids = self.post.get(field, {}).get(v)
            if ids is None:
                return empty, None
            lists.append((field, v, ids))
        if len(lists) == 1:
            field, v, ids = lists[0]
            return ids, self.bits[field].get(v)
        lists.sort(key=lambda t: len(t[2]))
        ids = lists[0][2]
        for _, _, other in lists[1:]:
            ids = np.intersect1d(ids, other, assume_unique=True)
            if len(ids) == 0:
                break
        return ids, None

    # ------------------------------------------------------------------ search
    def search(self, query, conditions, k):
        if conditions and self.sub:
            parts = self._simple_matches(conditions)
            if parts is not None and len(parts) == 1:
                out = self._search_sub(parts[0][0], parts[0][1], query, k)
                if out is not None:
                    return out
        ids, bits = self._eligible(conditions)
        if ids is None:                                        # 無條件：一般 HNSW
            p = faiss.SearchParametersHNSW(efSearch=max(self.ef_base, k))
            _, I = self.index.search(query.reshape(1, -1), k, params=p)
            out = I[0][I[0] >= 0]
            if len(out) < min(k, self.n):
                return self.ctx.exact_topk(np.ones(self.n, dtype=bool), query, k)
            return out.tolist()
        n = len(ids)
        if n == 0:
            return []
        if n <= self.exact_max:
            return self._exact(ids, query, k)
        if bits is None:
            m = np.zeros(self.n, dtype=bool)
            m[ids] = True
            bits = np.packbits(m, bitorder="little")
        out = self._ann(query, k, bits, self._ef(n / self.n, k))
        if len(out) < min(k, n):
            return self._exact(ids, query, k)
        return out.tolist()


METHODS = [
    # 正式版本。第 1001–2000 題：Recall 0.996，平均時間約為 HNSW post-filter 的 1.35 倍
    SelectivityRouter(ef_base=150, bias=4.0, sub_min=1000, sub_ef=160),
]
