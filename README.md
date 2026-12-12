# Anatomy of Self-Attention

## Chapter 09 — Visualizing and Interpreting Self-Attention

## Lab 05 — Visualizing and Interpreting Self-Attention

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZIRUL-0902/anatomy-of-self-attention-ch09/blob/main/notebooks/lab05-visualizing-and-interpreting-self-attention.ipynb)

[View Source on GitHub](https://github.com/ZIRUL-0902/anatomy-of-self-attention-ch09/blob/main/notebooks/lab05-visualizing-and-interpreting-self-attention.ipynb)

從 Colab 讀取私人儲存庫時，請使用具有讀取權限的 GitHub 帳號授權。

如果只看 `robot` 的熱力圖，能否知道它的輸出變了多少？從 [Lab 05 Notebook](notebooks/lab05-visualizing-and-interpreting-self-attention.ipynb) 開始。先讀第二個橫列，再比較下圖的第一與第三欄。兩欄的熱力圖完全相同，但 `robot` 的第一個輸出分量從 0.67285937 變成 1.07290931。

![Figure 9-5. 相同權重搭配不同 Value 時的輸出比較](assets/figures/ch09/ch09-05-attention-weight-vs-value-intervention.png)

### 實驗導覽

| 實驗 | 讀者可以操作或驗證的問題 |
|---|---|
| 01 · Attention Matrix Reconstruction | 從 `the robot moves` 的 $X,W_Q,W_K,W_V$ 逐步核對 $S,L,A,Z$。 |
| 02 · Heatmap Visualization | 以同一矩陣切換色階，另以矩形範例辨認遮罩。 |
| 03 · Token Connectivity | 從 Value 來源指向 Query 輸出，核對門檻與 Top-k 過濾後的可見權重總量。 |
| 04 · Layer and Head Patterns | 比較六個合成模式、Head 平均、熵與簡化的 Attention Rollout。 |
| 05 · Attention Weight Intervention | 固定 $V$，將第二個 Query 的 0.1 權重從第三個來源移到第一個來源。 |
| 06 · Value Intervention | 從原始基準出發，固定 $A$ 並令 $V_{11}$ 增加 1，再試聯合介入。 |
| 07 · Counterfactual Distributions | 以重複 Value 構造兩組不同分布，檢查零空間條件。 |
| 08 · Interactive Attention Analyzer | 改變 Query、轉移量、Value 分量與顯示規則，比較各來源的加權向量。 |

### 數值與解釋範圍

主算例使用無遮罩、無 bias、無 dropout 的單一 Head，$(n,d_{\mathrm{model}},d_k,d_v)=(3,4,2,3)$。向量以直向量表達，序列矩陣按橫列儲存。$A$ 的橫列對應 Query，直欄對應 Key / Value 來源，沿來源軸做穩定 Softmax。$Z=AV$，每次介入都從同一組未捨入的 float64 基準重新計算。

$$
\Delta Z=\Delta A\,V+A\,\Delta V+\Delta A\,\Delta V
$$

$D_A$ 是選定橫列的總變差距離。$D_Z$ 與 $D_{\max}$ 分別是該輸出差向量的歐氏長度與最大絕對分量。權重與 Value 的介入量綱不同，不能用兩次 $D_Z$ 排出普遍的重要性順序。實驗直接改動內部陣列，沒有訓練模型、替換 token 或評估最終預測。

Notebook 的研究討論分別對照 [Jain 與 Wallace](https://aclanthology.org/N19-1357/) 及 [Wiegreffe 與 Pinter](https://aclanthology.org/D19-1002/) 的研究問題與基準。合成矩陣用來驗證數學性質，無法代替論文的實證研究或預訓練模型的語言行為評測。

### 專案檔案

| 位置 | 用途 |
|---|---|
| [Notebook](notebooks/lab05-visualizing-and-interpreting-self-attention.ipynb) | 自含的實驗、靜態輸出、控制項與練習解答 |
| [assets/figures/ch09](assets/figures/ch09/) | Figure 9-1 至 9-5，共五張 4800 × 2700 PNG |
| [scripts/generate_ch09_figures.py](scripts/generate_ch09_figures.py) | 用 Agg 後端產圖，驗算並輸出 JSON |
| [tests/test_lab05.py](tests/test_lab05.py) | unittest 數值、繪圖、互動與成品檢驗 |
| [數值結果](reports/lab05-intervention-results.json) | 原始與修改後陣列、各 Query 指標、Shape 和誤差 |
| [驗證報告](reports/lab05-validation-report.md) | 實測環境、結果、跨章稽核與限制 |
| [Obsidian 入口](integration/lab05-obsidian-integration.md) | Notebook 入口及五個圖位對照 |

### 開啟與操作

使用 Google Colab 時可直接載入本機 `.ipynb`，選用 Python 3 CPU 後依序執行。Notebook 不依賴專案模組、憑證或外部資料。已完成本機執行和本機 JupyterLab 瀏覽器測試，真實 Google Colab runtime 尚未驗證。

模式 A、B、C 分別改權重、改 Value 及同時改兩者。`Transfer all` 按目前來源的完整精度轉移，適用於鍵盤 End 鍵仍採用初始上限的前端。`Visible ≥` 只過濾面板 6 的連線清單。`Reset to Canonical Baseline` 將兩種介入量歸零。若無法呈現控制項，可改 Experiment 08 的 `analyze(...)` 參數，重新執行該格。

### 本機環境

以下指令從本專案根目錄執行，使用 Python 3.12 與 [已驗證的版本](requirements.txt)。Colab 不需要執行本機安裝段落。

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
~~~

在 Jupyter 選擇上述環境後執行 Run All，或執行以下程式。它會在暫存目錄啟動新核心，並把結果寫成另一份檔案。

~~~bash
python - <<'PY'
import os
from pathlib import Path
import tempfile
import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

source = Path("notebooks/lab05-visualizing-and-interpreting-self-attention.ipynb")
book = nbformat.read(source, as_version=4)
nbformat.validate(book)
book.metadata.pop("widgets", None)
with tempfile.TemporaryDirectory() as work:
    manager = KernelManager(kernel_name="python3", transport="ipc", ip=str(Path(work)/"kernel"))
    client = NotebookClient(book, km=manager, timeout=120, allow_errors=False,
                            resources={"metadata": {"path": work}})
    try:
        client.execute(env=dict(os.environ, MPLBACKEND="Agg"))
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
nbformat.validate(book)
target = Path(tempfile.mkdtemp(prefix="lab05-executed-")) / source.name
nbformat.write(book, target)
print(target)
PY
~~~

### 重新產圖、匯出與測試

以下指令會更新本專案的五張圖與數值 JSON，接著執行測試。

~~~bash
python scripts/generate_ch09_figures.py
python -m unittest discover -s tests -v
~~~

若只要驗算並更新 JSON，可單獨執行下列指令。

~~~bash
python scripts/generate_ch09_figures.py --results-only
~~~

可用 `--output` 指定其他圖檔資料夾，以 `--results` 指定另一個 JSON 路徑。製圖與測試只載入本專案信任的 `lab-definition` 儲存格，請先審核任何外來 Notebook 的程式碼。計算來源是標記儲存格中的函式與輸入，製圖程式不依賴既有輸出，也不必重跑完整課程。相同環境可逐位元重現圖檔，不同字型或繪圖版本可能改變像素。

### 整合至 Obsidian

將五張 PNG 放入教材使用的附件目錄，保持原檔名。正文已有圖位，無須重複嵌入。依[整合檔](integration/lab05-obsidian-integration.md)更新原有 Lab 05 的存取資訊，保留 Table 9-12 與 Table 9-13。
