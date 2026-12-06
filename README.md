<div align="center">

# NLP-Driven Alpha Generation
### Can the language of an earnings call predict the next-day stock move?

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Factor Analysis](https://img.shields.io/badge/Factor_Analysis-5B4B8A?style=flat-square)
![Backtest](https://img.shields.io/badge/Walk--forward_backtest-2E9D5B?style=flat-square)

</div>

---

Financial Machine Learning analysis challenge. Team project with Mike Peng, Jingnan Chi and David Giger.

## The question

Every quarter, a quantitative portfolio manager has minutes after an earnings call to decide whether a stock goes up or down tomorrow. The reported numbers (revenue, EPS, margins) are public the moment they are filed. This project tests whether the **language management uses** (tone, confidence, evasiveness) carries information that the numbers do not. In effect it is an empirical test of the semi-strong Efficient Market Hypothesis.

- **Target:** did the stock close higher the day after the call? (1 = up, 0 = down)
- **Data:** 3,444 earnings events, 498 S&P 500 companies, 2023-08-16 to 2026-02-19. The target is near balanced (51.4% up), so accuracy is an honest metric.
- **Success, on two levels:** out-of-sample ROC-AUC above 0.50, and a positive long/short Sharpe ratio under a walk-forward backtest.

## Headline results

| Metric | Result |
|---|---|
| Best model (MLP, all features): out-of-sample AUC / accuracy / F1 | **0.528** / 0.531 / 0.563 (majority baseline 0.501) |
| Walk-forward backtest: annualized Sharpe | **0.61** |
| Cumulative return / max drawdown | +2.56% / -1.90% |
| Profitable quarters | 4 of 7 (57%) |

A small but real edge, which is what an efficient market should leave behind. It is not a deployable standalone strategy: the backtest charges no transaction costs.

## Approach

```mermaid
flowchart LR
    A[("3,444 earnings events<br/>498 companies")] --> B["Earnings-call NLP signals<br/>6 LLM-scored features"]
    A --> C["SEC fundamentals<br/>10 features"]
    A --> D["Market data<br/>11 features"]
    C --> E["Factor Analysis<br/>3 latent factors"]
    B --> F["5 models x 4 feature groups<br/>20 experiments"]
    D --> F
    E --> F
    F --> G["Chronological test<br/>1,034 future events"]
    G --> H["Walk-forward backtest<br/>long top quintile, short bottom"]

    style A fill:#eef,stroke:#88a
    style H fill:#efe,stroke:#8a8
```

![Chronological split](docs/img/split.png)

### The six NLP signals

Transcripts were scored by a transformer-based LLM (`gpt-5-mini`). The slides explain the idea with FinBERT: a transformer reads the text and emits a numeric judgment. The LLM extends that from one sentiment axis to several structured ones.

| Signal | Meaning |
|---|---|
| `guidance_direction_score` | Is forward guidance up or down? |
| `guidance_confidence_score` | How sure does management sound? |
| `fundamental_outlook_score` | View of the underlying business |
| `capital_deployment_score` | Expanding or contracting capital |
| `evasion_rate` | Fraction of Q&A answers judged evasive |
| `evasion_score` | Weighted intensity of evasiveness |

### Factor Analysis for the financial block

Ten collinear financial columns (large companies have large revenue, assets and income all at once) can numerically drown out six NLP signals, so they are compressed with Factor Analysis. FA is preferred to PCA because it separates shared variance from feature-specific noise, and these columns are noisy and partly imputed.

- Number of factors: Kaiser criterion suggests 4, parallel analysis suggests 3. **3 retained**, explaining 57.4% of the block's variance (principal-axis extraction, varimax rotation).
- FA1: operating cash flow, net income, revenue. FA2: total assets, stockholders' equity, net income. FA3: quarterly revenue and EPS growth, diluted EPS.
- Bartlett's test passes (chi-square 7,630, p < 0.001). The overall KMO is only 0.562, which counts as weak, so FA is used as a pragmatic compression and not as a clean latent-variable model.
- Before trusting it on real data, FA was run on synthetic data with a known 2-factor structure and recovered both factors.

### Protocol: no leakage

- **Chronological split:** train on the earliest 70% of events (2,410), test on the most recent 30% (1,034). No random shuffling.
- Imputers (median), scalers and the FA model are fit on training data only.
- Outcome columns (`ret_1d`, close and open prices, resolution fields) are quarantined and never used as inputs.
- Only trailing fundamentals known at call time are used.
- Fixed hyperparameters, no grid search (for example Random Forest: 200 trees, depth 5). On weak signal, tuning chases noise, and a clean ablation is more informative.
- ROC-AUC is the primary metric, with accuracy and F1 as supporting checks.

## Results

### Bake-off: does language beat the numbers?

![Bake-off heatmap](docs/img/bakeoff_heatmap.png)

Everything sits close to 0.50, as the Efficient Market Hypothesis predicts. The NLP-only models edge out the FA-only ones, and the best result overall is the MLP on all features (0.528). More complex models do not reliably win.

![AUC by feature group](docs/img/auc_by_feature_group.png)

### Evasive calls are an anomaly signal

Calls in the top 10% of evasiveness (309 events) show **higher return volatility** (6.30% vs 5.46%) but no reliable direction (49.5% up vs 51.5% for normal calls). Evasion behaves more like a risk flag than a directional one.

![Evasion](docs/img/evasion.png)

### What drives the best model

Market features (volatility, momentum, volume) lead the top five. No NLP signal appears among the top five features of the model, so language adds to the picture here but is not the dominant driver.

![Feature importance](docs/img/feature_importance.png)

### Backtest

Each quarter the model is trained only on prior events, that quarter's events are ranked by predicted probability, and the strategy goes long the top quintile and short the bottom, then rolls forward. Seven quarters were traded. The mean out-of-sample AUC across those quarters is 0.503.

![Backtest](docs/img/backtest_quarterly.png)

## Is this a good model?

It depends on the benchmark. Against "it should be accurate", no: AUC of 0.50 to 0.53 and accuracy barely above the majority baseline mean it is not a reliable next-day oracle. Against the Efficient Market Hypothesis, yes: a weak, validated edge is the correct result, and a strong fit here would point to a bug, not a breakthrough.

## Limitations and future work

- **No transaction costs** in the backtest. Daily long/short rebalancing of about 100 names could erase a thin edge.
- **Pre-scored signals.** The NLP scores were computed upstream. With raw transcripts, FinBERT or an LLM could be run end to end to validate the scoring.
- **No call-sequence model.** Each event is independent; an LSTM over a company's past calls could capture how management tone evolves.
- **Single market, large caps only.** Mid-caps or other markets may price language less efficiently.
- Short sample: 7 backtest quarters, so the Sharpe ratio has wide uncertainty.

## Repository structure

```text
nlp-alpha-generation/
├── notebooks/
│   └── nlp_alpha_generation.ipynb   # full analysis, saved with outputs
├── docs/
│   ├── presentation.pdf             # final slides
│   └── img/                         # figures used in this README
├── scripts/
│   └── make_figures.py              # draws the README figures from the notebook outputs
└── README.md
```

Course techniques used: anomaly detection (evasiveness), bagging and boosting ensembles, multi-layer perceptron, transformers.

The data files (`execution_events_llm.csv` and companions) are not included. All numbers in this README come from the notebook outputs.
