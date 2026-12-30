# Provenance, licensing and open items

## Open items that need the author's decision

1. **The license statement is inconsistent.** The previous README said "MIT License", but `LICENSE.md` is an *Educational Use License*. This refactor did not change `LICENSE.md`, and the README points to it without naming a license.
2. **How the original notebook was produced** is not recorded. Parts of its text read like assistant or textbook material (for example "I'll now expand the system..."). Treat `legacy/` as unreviewed for redistribution until documented.
3. **`Layered_Predictive_Maintenance.pdf`** (13 MB, image-only slides marked "NotebookLM") is not part of this tree. It repeats results that are wrong (see `VALIDATION.md`), so removing it or regenerating it is recommended.
4. **The video walkthrough** (<https://youtu.be/jEtGY2IeDNY>) describes the original notebook, including the flawed results. Annotate or re-record it.

## What the package was written from

| Topic | Reference | Status |
|---|---|---|
| Sequential detector | Kurt, Yilmaz, Wang, "Real-time nonparametric anomaly detection in high-dimensional settings", arXiv:1809.05250 | simplified, as in the original notebook; the paper was not re-read line by line |
| Isolation Forest, Random Forest, SVM, boosting | scikit-learn | library calls |
| LSTM, GRU, TCN, Transformer | Keras | small implementations |
| Score function | PHM 2008 challenge | implemented from the formula, constants 13 and 10 |
| Data generators | the original notebook | ported, golden-file checked |

The refactor was produced with an AI coding assistant; results were checked as described in `VALIDATION.md`. Review it before relying on it or presenting it as your own work.
