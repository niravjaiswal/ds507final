# Financial sentiment: FinBERT vs. a TF-IDF baseline, and AI-headline sentiment vs. daily returns

DATASCI 507 final project, Nirav Jaiswal.

AI notice: used AI to format the readme and help put paper into IEEE format

## What it does

The project asks two questions:

1. **Classification.** How well does FinBERT (`ProsusAI/finbert`) label financial text as positive, negative or neutral, compared with a TF-IDF + logistic regression baseline?
2. **Markets (descriptive).** How closely does the sentiment of dated, AI-related financial headlines move with daily returns for Nvidia, the S&P 500 and the Nasdaq Composite?

Everything is in one notebook, [`final_project.ipynb`](final_project.ipynb), with one section per step:

| # | Section | Output |
|---|---|---|
| 1 | Setup | seeds; Financial PhraseBank (50% agreement, 4,846 sentences, 59.4% neutral); label counts by agreement level |
| 2 | Baseline | TF-IDF + logistic regression on a fixed stratified 80/20 split, tuned with 5-fold CV on the training set; accuracy, macro-F1, confusion matrix; majority-class check |
| 3 | FinBERT | same split and metrics, side by side with the baseline; results by annotator agreement |
| 4 | Independent headlines | 137 dated headlines (Oct 1 – Dec 4, 2026) with labels; final FinBERT vs. baseline comparison with paired bootstrap CIs and McNemar's test |
| 5 | Market data | NVDA, S&P 500, Nasdaq daily returns joined to headline trading days |
| 6 | Sentiment vs. returns | daily sentiment time series, scatter plots, Pearson/Spearman correlation at previous-day, same-day and next-day alignment (descriptive only) |
| 7 | Error analysis | where FinBERT beats or misses the baseline, focused on negative vs. neutral; direction words; baseline vocabulary; example sentences |

### Results at a glance

| | PhraseBank test (in-distribution) | AI headlines (independent) |
|---|---|---|
| majority class, accuracy | 59.4% | 46.0% (negative) |
| TF-IDF + LR, accuracy / macro-F1 | 79.8% / 0.760 | 31.4% / 0.304 |
| FinBERT, accuracy / macro-F1 | 89.7% / 0.893 | 59.9% / 0.555 |

* FinBERT was fine-tuned on the PhraseBank, so its PhraseBank score is optimistic. The headline set is the fair comparison.
* The baseline falls below the majority class on headlines because headline words (*tumble, selloff, rout, jitters, bubble…*) never appear in its PhraseBank training text. The notebook shows this in Section 4.2.
* Daily FinBERT headline sentiment has a moderate same-day correlation with returns (Pearson r = 0.36 NVDA, 0.46 S&P 500, 0.47 Nasdaq) and none at a 1-day lag.

Headline-set numbers depend on the labels in `data/headlines_labeled.csv` (see [Headline labels](#headline-labels)) and will move if labels change.

## How to run

Requires Python 3.12+ (the pinned numpy and scipy need it; tested on 3.13).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook final_project.ipynb   # then Kernel → Restart & Run All
```

Or run it headless, top to bottom, in a fresh kernel:

```bash
jupyter nbconvert --to notebook --execute --inplace final_project.ipynb
```

A full run takes about 2 minutes on a laptop CPU. No GPU is needed.

**Offline use.** All data the notebook reads is committed in `data/`. The only download is the FinBERT weights (~440 MB) from Hugging Face on the first run. After that they are cached, and you can run with `HF_HUB_OFFLINE=1`.

## Repository layout

```
final_project.ipynb              the analysis (sections 1–7)
requirements.txt
figures/                         all 9 notebook figures as 200-dpi PNGs (01_… to 09_…), rewritten on every run
data/
  financial_phrasebank.csv       PhraseBank 50% file: sentence, label, highest agreement level (100/75/66/50)
  PHRASEBANK_LICENSE.txt         CC BY-NC-SA 3.0 notice shipped with the dataset
  headlines_labeled.csv          137 dated AI headlines: label_draft, final label, reviewed_by (the independent test set)
  headlines_to_label.csv         the same sample before labeling (output of collect_headlines.py)
  market_prices.csv              daily adjusted closes: NVDA, SP500 (^GSPC), NASDAQ (^IXIC), Sep 15 – Dec 4, 2026
  raw/headline_candidates.csv    all 2,083 candidate headlines the sample was drawn from
scripts/
  fetch_market_data.py           re-downloads market_prices.csv (yfinance)
  collect_headlines.py           re-collects headline candidates (Google News RSS) and draws the sample
  review_labels.py               blind, one-at-a-time review of the headline labels
```

To rebuild the data from scratch (needs network):

```bash
python scripts/fetch_market_data.py
python scripts/collect_headlines.py --resample   # re-draw the sample from the saved candidates (reproduces headlines_to_label.csv exactly)
python scripts/collect_headlines.py --force      # re-fetch candidates from Google News (overwrites data/raw/headline_candidates.csv)
```

The notebook itself rebuilds `financial_phrasebank.csv` and `market_prices.csv` if either is missing; both rebuild byte-for-byte identical to the committed copies. Re-fetching headlines will not reproduce the exact candidate list, because Google News search results change over time. That is why the candidates and the labeled sample are committed. Neither script touches `headlines_labeled.csv`.

## Data sources

| Data | Source | Notes |
|---|---|---|
| Financial PhraseBank v1.0 | Malo et al. (2013), via the Hugging Face dataset repo [`takala/financial_phrasebank`](https://huggingface.co/datasets/takala/financial_phrasebank) (original zip) | CC BY-NC-SA 3.0. 4,846 sentences in the 50% file; 8 texts appear twice (2 with conflicting labels), so repeats are dropped before the train/test split (4,838 used for modeling). |
| FinBERT | [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) (Araci, 2019) | Used as released, no further training. Fine-tuned on the PhraseBank. |
| Market prices | Yahoo Finance via `yfinance` | Split/dividend-adjusted daily closes. Returns are simple close-to-close, in percent. |
| Headlines | Google News RSS search | Six queries ("Nvidia stock", "AI stocks", "chip stocks", "tech stocks AI", "AI selloff OR AI bubble", "stock market artificial intelligence"), searched week by week from Oct 1 to Dec 4, 2026. Kept: mainstream news and financial outlets only, AI keyword required, duplicates dropped. Up to 3 per trading day (seed 507, preferring different outlets). Only titles, outlets, dates and links are stored. |

### Headline labels

Each headline is labeled by its likely effect on the stock or market it names, from an investor's point of view. This follows the PhraseBank's rule of financial implication over general tone:

* **positive**: price up, upgrades, buy calls, strong demand or results, risk easing
* **negative**: price down, selloffs, sell calls, bubble or regulatory warnings, CEO turmoil
* **neutral**: no clear direction: questions, explainers, "worth watching" lists, or clearly mixed news




To re-check labels one at a time, run:

```bash
python scripts/review_labels.py --all
```

It hides the existing labels while you choose, so they do not anchor your choice. Press `p`, `n` or `u` to label, `s` to skip, or `q` to save and quit. Each answer is saved right away and a rerun resumes where you stopped. `--show-draft` shows the first-pass draft.

After any relabeling, rerun the notebook and look at the **consistency check** table at the end. It re-tests every label-dependent written conclusion and flags any that no longer hold.

**Trading-day mapping.** Google News gives a publication date but no reliable time. A headline is assigned to its publication date if the market was open, otherwise to the next trading day.

## References

1. Associated Press. (2026, November 20). S&P 500 sinks 3.7% and Nasdaq composite goes negative for the year as tech sell-off worsens. https://apnews.com/article/stock-markets-anthropic-ai-chips-boom-c4c3f4878b12989347f8a930ed813dad
2. Malo, P., Sinha, A., Takala, P., Korhonen, P., & Wallenius, J. (2013). Good debt or bad debt: Detecting semantic orientations in economic texts. arXiv:1307.5336. https://arxiv.org/abs/1307.5336
3. Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063. https://arxiv.org/abs/1908.10063
4. Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. *Journal of Finance, 66*(1), 35–65. https://doi.org/10.1111/j.1540-6261.2010.01625.x
5. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). BERT: Pre-training of deep bidirectional transformers for language understanding. arXiv:1810.04805. https://arxiv.org/abs/1810.04805
6. Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media in the stock market. *Journal of Finance, 62*(3), 1139–1168. https://doi.org/10.1111/j.1540-6261.2007.01232.x
7. Bollen, J., Mao, H., & Zeng, X.-J. (2010). Twitter mood predicts the stock market. arXiv:1010.3003. https://arxiv.org/abs/1010.3003
8. Takala. Financial PhraseBank [Dataset]. Hugging Face. https://huggingface.co/datasets/takala/financial_phrasebank
9. ProsusAI. FinBERT [Model card]. Hugging Face. https://huggingface.co/ProsusAI/finbert
