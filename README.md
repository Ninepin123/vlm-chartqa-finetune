# vlm-chartqa-finetune：小型視覺語言模型的圖表問答 LoRA 微調

> LoRA fine-tuning of small vision-language models for chart question answering, with base-vs-finetuned comparison under the ChartQA relaxed-accuracy metric.

[![CI](https://github.com/Ninepin123/vlm-chartqa-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/Ninepin123/vlm-chartqa-finetune/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## 重點成果

| | |
|---|---|
| 任務 | 看一張統計圖表，回答關於它的問題（ChartQA） |
| 模型 | SmolVLM-500M-Instruct + LoRA（只訓練 1.68% 參數，視覺編碼器凍結） |
| 硬體 | 一張 **4 GB** 筆電 GPU（RTX 3050 Ti），峰值記憶體 2.27 GiB，訓練 62 分鐘 |
| 結果 | ChartQA relaxed accuracy **35.0% → 43.3%（+8.3 個百分點）**，機器增強題 39.3% → 53.0% |
| 分析 | 逐題拆解證明進步不是「只學會回答格式」：136 題被修正中只有 10 題屬於格式問題 |

**我做了什麼**：設計只對答案 token 計算 loss 的多模態 collator（同時支援 SmolVLM 與 Qwen2-VL 的 chat template）、只對語言模型掛 LoRA 的模組篩選、ChartQA 標準的 relaxed accuracy 評估、可重現的 smoke / local / Kaggle 三段式設定，以及 Gradio 互動 demo 與 CI。

## 專案目標

圖表問答（Chart Question Answering）要求模型同時具備視覺理解與數值推理能力。本專案以 **PEFT / LoRA** 微調小型視覺語言模型（VLM），讓它針對圖表問題用「一個詞或一個數字」作答，並使用 ChartQA 論文的 **relaxed accuracy**（數值答案允許 5% 相對誤差）比較：

1. **base**：僅做推論的預訓練模型；
2. **finetuned**：掛上 LoRA adapter 的微調模型。

另外提供 human（人工出題）與 augmented（機器增強出題）兩個子集的分組準確率、訓練曲線、顯存／訓練時間摘要，以及一個可上傳圖表互動問答的 Gradio demo。

## 系統架構

```mermaid
flowchart LR
    A["ChartQA 資料集<br/>HuggingFaceM4/ChartQA"] --> B["資料載入／種子子抽樣<br/>data.py"]
    B --> C["提示建構<br/>build_messages + chat template"]
    C --> D1["base 變體<br/>預訓練 VLM"]
    C --> D2["finetuned 變體<br/>LoRA 微調 train.py"]
    D2 --> E["adapter<br/>outputs/&lt;run&gt;/adapter"]
    E --> F["批次貪婪解碼評估<br/>evaluate.py"]
    D1 --> F
    F --> G["relaxed accuracy<br/>metrics.py"]
    G --> H["報表 results.md／圖表<br/>report.py"]
    E --> I["Gradio 互動 demo<br/>app/app.py"]
```

## 資料集

[HuggingFaceM4/ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA)：以人類撰寫與程式自動生成兩種來源混合的圖表問答資料集。

| Split | 筆數 | 說明 |
|---|---|---|
| `train` | 28,299 | 訓練集（本專案依設定種子子抽樣） |
| `val` | 1,920 | 驗證集（訓練時監控 eval loss） |
| `test` | 2,500 | 測試集（評估 base 與 finetuned） |

每筆資料欄位：`image`（圖表 PIL 影像）、`query`（問題）、`label`（參考答案，取 `label[0]`）、`human_or_machine`（0 = 人工出題、1 = 機器增強出題）。影像不落地，由 `datasets` 惰性解碼。

## 方法

- **提示格式**：單一資料來源 `build_messages()` 產生多模態對話訊息 — 使用者訊息為「圖片 + 問題 + 『請用一個詞或數字回答』」；訓練時額外接上包含答案的助理訊息。
- **只學答案**：collator 以 chat template 分別渲染「完整句」與「僅提示句」，用兩者的 token 長度差把提示、影像 token 與 padding 全部遮罩為 -100，loss 只落在答案 tokens 上。
- **LoRA（僅語言模型）**：透過 `model.named_modules()` 掃描，只對語言模型的 q/k/v/o/gate/up/down projection 掛 adapter，並排除名稱含 `vision`／`visual` 的模組；視覺編碼器全程凍結。
- **硬體自適應**：`torch.cuda.is_bf16_supported()` 決定 bf16（Ampere 以上）或 fp16（T4 等），CPU 回退 float32；Kaggle 2B 模型另支援 4-bit NF4 量化（QLoRA 式載入）。
- **評估**：批次貪婪解碼（`max_new_tokens=16`、左側 padding），只解碼新生成的 tokens 並取第一行；以 relaxed accuracy 計分，並回報 human / augmented 分組。
- **可重現性**：所有步驟固定種子（預設 42），資料子抽樣具決定性，`pipeline` 會跳過已有產物的步驟。

## 專案結構

```text
vlm-chartqa-finetune/
├── configs/                  # smoke / local / kaggle 三組實驗設定（YAML）
├── src/chartqa_vlm/
│   ├── config.py             # dataclass + YAML 載入與驗證（未知鍵即報錯）
│   ├── data.py               # ChartQA 載入、種子子抽樣、build_messages
│   ├── metrics.py            # relaxed accuracy（純 Python，可離線單元測試）
│   ├── modeling.py           # 模型／processor 載入、家族特定影像設定、凍結視覺編碼器
│   ├── collator.py           # VLMCollator 與可單測的 mask_labels
│   ├── train.py              # PEFT LoRA + HF Trainer，輸出 adapter 與訓練報表
│   ├── evaluate.py           # base／finetuned 批次貪婪解碼評估
│   ├── report.py             # results.md、準確率對比圖、質性範例圖
│   └── pipeline.py           # 端到端編排（data → eval → train → eval → report）
├── app/app.py                # Gradio 圖表問答 demo（--base／--adapter）
├── notebooks/kaggle_runner.ipynb  # Kaggle T4 一鍵執行筆記本
├── tests/                    # 離線單元測試（pytest）
├── outputs/                  # 大型產物：adapter、完整預測（git 忽略）
└── reports/                  # 小型可提交產物：指標 JSON、圖表、results.md
```

## 如何執行

### 環境需求

| 設定檔 | 模型 | 規模 | 建議硬體 |
|---|---|---|---|
| `configs/smoke.yaml` | SmolVLM-256M-Instruct | 64/16/16 筆、10 步 | 任何 GPU（數分鐘） |
| `configs/local.yaml` | SmolVLM-500M-Instruct | 8000/200/1000 筆、1 epoch | 4 GB VRAM（約 1 小時） |
| `configs/kaggle.yaml` | Qwen2-VL-2B-Instruct（4-bit） | 20000/200/2500 筆 | Kaggle／Colab T4 16 GB |

### Windows（PowerShell）

```powershell
git clone https://github.com/Ninepin123/vlm-chartqa-finetune.git
cd vlm-chartqa-finetune
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU 版 PyTorch
pip install -e ".[dev]"

# 先跑冒煙測試（數分鐘）
python -m chartqa_vlm.pipeline --config configs/smoke.yaml

# 正式 4 GB 筆電訓練（約 1 小時）
python -m chartqa_vlm.pipeline --config configs/local.yaml
```

> 若不想（或無法）把套件裝進環境，也可以在專案根目錄以 `PYTHONPATH=src`（PowerShell：`$env:PYTHONPATH="src"`）直接執行 `python -m chartqa_vlm.pipeline ...`。

也可以單獨執行某一步（每個模組都有 argparse CLI）：

```powershell
python -m chartqa_vlm.train --config configs/local.yaml
python -m chartqa_vlm.evaluate --config configs/local.yaml --variant base
python -m chartqa_vlm.evaluate --config configs/local.yaml --variant finetuned
python -m chartqa_vlm.report --config configs/local.yaml
python -m chartqa_vlm.pipeline --config configs/local.yaml --steps eval_base,report
```

### Kaggle

1. 開啟新的 notebook，在 **Settings → Accelerator** 選 **GPU T4 x2**（或 T4 x1）。
2. 逐格執行 `notebooks/kaggle_runner.ipynb`（會 clone 本專案、`pip install -e .`、以 `configs/kaggle.yaml` 跑完整 pipeline）。

### Gradio 示範

```powershell
pip install -e ".[app]"
python app/app.py --base HuggingFaceTB/SmolVLM-500M-Instruct --adapter outputs/local-smolvlm-500m/adapter
```

## 實驗結果

以下為 `configs/local.yaml` 在 RTX 3050 Ti（4 GB）筆電上的實際執行結果：SmolVLM-500M-Instruct，
8,000 筆訓練資料、1 個 epoch（500 個 optimizer step），在 ChartQA 測試集的 1,000 題（固定種子抽樣）上評估。

<!-- RESULTS:START -->
設定檔 `local-smolvlm-500m`（模型 `HuggingFaceTB/SmolVLM-500M-Instruct`，測試子樣本 1000 筆）：

| 變體 | Relaxed Accuracy（全部） | 人工出題 | 機器增強 |
|---|---|---|---|
| base | 35.00% | 30.65% | 39.29% |
| finetuned | 43.30% | 33.47% | 52.98% |

微調後整體準確率變化：**+8.30 個百分點**。

詳細內容與圖表見 `reports/local-smolvlm-500m/results.md`。
<!-- RESULTS:END -->

![base vs fine-tuned](reports/local-smolvlm-500m/accuracy_comparison.png)

### 訓練成本

| 項目 | 數值 |
|---|---|
| 可訓練參數（LoRA r=16，只套在語言模型的 224 個投影層） | 8.68 M（佔全部 516 M 的 **1.68%**） |
| 訓練時間 | 61.8 分鐘（3,708 秒） |
| 峰值 GPU 記憶體 | **2.27 GiB** |
| 視覺編碼器 | 全程凍結 |

![loss curve](reports/local-smolvlm-500m/loss_curve.png)

### 進步從哪裡來？（不是只學會「回答格式」）

小模型微調後分數上升，常見的質疑是「模型只是學會了輸出格式」。我把 1,000 題逐題拆開檢查：

| 指標 | base | fine-tuned |
|---|---:|---:|
| 數值題（780 題）中，回答是乾淨數字的比例 | 96.2% | 99.1% |
| 數值題 relaxed accuracy | 33.6% | **42.4%** |
| 文字題（220 題）accuracy | 40.0% | **46.4%** |

- base 模型本來就有 96% 的數值題會直接回答數字，格式問題只佔一小部分：微調**修正了 136 題**，其中只有 10 題是「base 原本格式不對」造成的。
- 微調同時**弄錯了 53 題**原本答對的題目，淨增 83 題（+8.3 個百分點）。
- 進步主要集中在**機器增強題**（+13.7 個百分點，這類題目模板固定，例如「某年某值是多少」）；**人工出題**（需要比較、計算等推理）只進步 2.8 個百分點。這符合預期：500M 參數的模型在 1 個 epoch 內主要學到「看懂圖表、精準讀出數值」，多步推理仍是瓶頸，也是換成更大模型（`configs/kaggle.yaml` 的 Qwen2-VL-2B）時最值得觀察的地方。

### 範例：微調後修正的題目

![examples](reports/local-smolvlm-500m/examples.png)

## 授權

[MIT](LICENSE) — Copyright (c) 2026 Ninepin123
