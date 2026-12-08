# 穿搭補完（Complete the Look）— Filtered ANN 應用原型

資料科學期末專題 Part II(D)，第 12 組。

顧客正在看一件 H&M 商品時，系統從**其他品類**（下身、鞋子、配件⋯）找出向量最相近的單品，湊成一套穿搭。
每個目標品類就是一次 **Filtered ANN** 查詢：

- 查詢向量＝起點商品的向量
- 過濾條件＝`product_group_name = 目標品類`，可再加顏色、客群

底層是本組在 Part II(C) 繳交的方法（`team12_method.py`：選擇率路由＋每個常用條件值一個子索引）。
基準 A（精確）與 B（HNSW＋後過濾）直接使用課程提供的官方評測程式 `filtered_bench.py`，
所以介面裡看到的路線與耗時，和官方評測的方法 C 是同一份程式。
另外加一條「跨品類保護」：目標品類和起點商品不同時一律走精確比對，確保 Recall = 1。

---

## 需求

| 項目 | 說明 |
|---|---|
| Python | 3.10 以上（建議 3.11） |
| 記憶體 | 至少 8 GB，建議 16 GB（啟動時峰值約 4–5 GB） |
| 硬碟 | 約 3 GB（資料 1.3 GB＋下載檔 1 GB＋索引快取） |
| 網路 | 第一次要下載約 1 GB 的資料集 |

## 步驟

### 1. 取得程式

```bash
git clone https://github.com/kelvin92831/hnm-complete-the-look.git
cd hnm-complete-the-look
```

### 2. 建立環境

macOS／Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows（PowerShell）：

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. 下載資料集

```bash
python download_data.py
```

從 Qdrant 的 filtered-ANN benchmark 公開資料下載 `hnm.tgz`（約 1 GB），解壓後放到 `data/hnm/`：

```
data/hnm/
├── vectors.npy      105,100 × 2048 的商品圖片向量（約 820 MB）
├── payloads.jsonl   每件商品的欄位（名稱、品類、顏色、客群⋯）
├── tests.jsonl      官方測資（原型不會用到，保留給評測程式）
└── filters.json     資料集附帶的條件說明
```

下載中斷的話重新執行即可。

### 4. 開啟網頁介面

```bash
python app_d.py
```

看到 `Running on local URL: http://127.0.0.1:7860` 後用瀏覽器打開。

- **第一次啟動**會建全域 HNSW 索引並存到 `data/hnm/.cache/`（幾分鐘，之後直接讀取）。
- **每次啟動**都要建 112 個子索引，約 2 分鐘。

操作方式：

1. 在「用商品名稱找起點商品」輸入關鍵字（例如 `dress`、`jeans`、`boot`），按「搜尋名稱」，從下拉選單挑一件；也可以按「隨機一件」。
2. 勾選要補的品類（預設 Lower body、Shoes、Accessories），可選顏色、客群、每類幾件。
3. 按「補完穿搭」。右邊會出現：
   - 起點商品卡
   - **搜尋過程表**：每個品類的合格數、選擇率、走了哪條路線（子索引／精確比對／HNSW＋位元圖／精確比對（跨品類保護））、耗時，以及基準 B 的對照
   - 推薦結果表

建議的示範流程：選 `Newman dress`（白色洋裝）→ 用預設按「補完穿搭」，可看到 B 在鞋子、配件回傳 0 筆；
再把關鍵字改成 `boot`，從鞋子反過來找衣服，然後關掉「跨品類保護」比較路線與結果。

### 5.（選用）只跑評測

```bash
python app_d.py --eval
```

不開介面，從起點品類隨機抽 100 件商品（亂數種子 0），對 5 個目標品類各查一次（k = 10），
以精確結果為標準答案，印出 B、C（方法 C）、D（方法 C＋跨品類保護）的 Recall、回傳筆數與耗時。約 2.5 分鐘。

## 常用參數

| 參數 | 預設 | 說明 |
|---|---|---|
| `--data` | `data/hnm` | 資料夾位置 |
| `--ef-base` | 150 | 方法 C 的 ef_base（與繳交版一致） |
| `--bias` | 4.0 | 方法 C 校正 exact_max 時偏好精確比對的程度（與繳交版一致） |
| `--port` | 7860 | 網頁介面埠號 |
| `--n-seeds` | 100 | 評測時每個情境抽幾個起點 |

## 檔案

| 檔案 | 內容 |
|---|---|
| `app_d.py` | 原型主程式：載入資料、A／B／C／D 搜尋、評測、Gradio 介面 |
| `team12_method.py` | 本組 Part II(C) 繳交的方法 C（`SelectivityRouter`），原樣複製 |
| `filtered_bench.py` | 課程提供的官方評測程式（`Term_Project_Part_II_filtered_bench.py`），未修改；這裡用它的資料載入、`Context`、基準 A／B |
| `download_data.py` | 下載並解壓 H&M 資料集 |
| `requirements.txt` | 套件清單 |

## 常見問題

- **macOS 出現 `OMP: Error #15 ... libomp`**：程式已自動設定 `KMP_DUPLICATE_LIB_OK=TRUE`；若仍出現，手動執行 `KMP_DUPLICATE_LIB_OK=TRUE python app_d.py`。
- **記憶體不足、很慢**：先關掉其他大型程式。子索引約占 2.2 GB，向量本身約 0.9 GB。
- **埠號被占用**：`python app_d.py --port 7861`。
- **介面上的耗時比 `--eval` 高**：介面和瀏覽器同時在跑，數字有雜訊，看大小級距即可。

## 限制

- H&M 資料集只提供圖片向量、沒有公開編碼器，所以起點只能是資料集中既有的商品，無法用文字描述查詢。
- 跨品類的向量相似度本身偏低（洋裝對鞋子約 0.27–0.30），「向量上最像」不一定等於「最搭」；這是資料的限制，不是搜尋方法的問題。
