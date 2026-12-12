## Code Lab — Lab 05: Visualizing and Interpreting Self-Attention

從 Chapter 07 的 `the robot moves` 重建注意力權重，對照熱力圖、來源連線和實際加權向量。接著固定其中一個變數，觀察 $A$ 或 $V$ 的改動如何影響 $Z=AV$，最後用兩組不同分布得到同一個輸出的例子，檢查解讀的界線。

### Learning Objectives

- 依 Query 橫列與來源直欄讀圖，計算門檻過濾後顯示的權重總量。
- 透過合成 Layer 與 Head 比較色階、熵及平均的效果。
- 驗算權重、Value 與聯合介入，辨識交互項。
- 區分當前聚合向量的變化和下游預測的因果解釋。

### Environment

Python 3 CPU、NumPy、Matplotlib、IPython 與 ipywidgets。Notebook 可獨立執行，內含靜態圖與參數範例，不需模型下載。

### Notebook Access

本機檔案為 `notebooks/lab05-visualizing-and-interpreting-self-attention.ipynb`。在 Jupyter 中開啟後依序執行，或在 Google Colab 開啟本機的 Notebook 檔案。

> [!NOTE] 驗證與發布狀態
> 已通過格式驗證、本機全新核心的 38 個程式碼儲存格、37 項自動測試與本機瀏覽器互動檢查。尚未在真實 Colab runtime 驗證。
>
> GitHub 儲存庫為私人。下方 Colab 按鈕會從 GitHub 的 main 分支載入 Notebook，請使用具有讀取權限的 GitHub 帳號登入並授權。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZIRUL-0902/anatomy-of-self-attention-ch09/blob/main/notebooks/lab05-visualizing-and-interpreting-self-attention.ipynb)

[View Source on GitHub](https://github.com/ZIRUL-0902/anatomy-of-self-attention-ch09/blob/main/notebooks/lab05-visualizing-and-interpreting-self-attention.ipynb)

## Chapter 09 Visual Asset Manifest

原稿已有 Lab 05 段落，更新時只需將上方的 Notebook Access 內容替換原稿同名小節，保留既有實驗表格與編號。若建立獨立 Lab 筆記，可取用上方完整入口。

下列圖位供核對。將 `assets/figures/ch09/` 的同名 PNG 放入現有 Obsidian 附件目錄，沿用原稿圖說。若原稿已存在相同嵌入，無須再貼一次。

### Section 9.2.1

![[ch09-01-attention-matrix-heatmap.png]]

*Figure 9-1. 使用 Chapter 07 的完整 Attention Matrix 建立熱力圖。縱軸為 Query Position，橫軸為 Key / Value Source Position，顏色深度表示注意力權重大小。*

### Section 9.3.2

![[ch09-02-token-to-token-connectivity.png]]

*Figure 9-2. 第二個 Query 的 Token-to-Token Connectivity Diagram。箭頭由來源 Value 指向目標位置，線條粗細與注意力聚合係數相關。*

### Section 9.4.2

![[ch09-03-layerwise-attention-patterns.png]]

*Figure 9-3. 三組人工設計的 Layer-wise Attention Patterns，使用相同色彩範圍比較局部、廣泛及特定位置集中的權重分布。此圖不是預訓練模型的實測結果，也不代表這些模式必然依照固定層級順序出現。*

### Section 9.5.2

![[ch09-04-attention-head-comparison.png]]

*Figure 9-4. 同一層中三個人工設計的 Attention Heads，分別呈現對角線、前一位置及首個來源位置集中的注意力模式。*

### Section 9.7.6

![[ch09-05-attention-weight-vs-value-intervention.png]]

*Figure 9-5. 分別控制 Attention Weight 與 Value 的數值實驗。改變權重會改變 Heatmap 與聚合結果；固定權重並修改 Value 則可在 Heatmap 完全不變的情況下改變輸出。*
