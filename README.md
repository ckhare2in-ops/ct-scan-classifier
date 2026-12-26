# Chest CT slice classifier: how much of 99% accuracy is real?

Transfer learning (MobileNetV3-Large) on 19,685 chest CT slices in three classes: negative (`nCT`),
COVID-19 positive (`pCT`) and non-informative (`NiCT`).

Tutorials on this dataset often report about 99% accuracy. They shuffle individual slices, so
near-identical slices from one scan can land in both train and test. This project trains the same
model on a random split and on a split that keeps similar neighbouring slices together, then
compares the two.

**[Try the live demo](https://ckhare2in-ops-ct-scan-classifier-app-wpgzzt.streamlit.app/)**: upload one CT slice to see the
prediction and a heatmap. Educational only, not a medical device.

## Results

Run on Kaggle (GPU T4), seed 0, 26 December 2026.

| Split | Accuracy (95% CI) | Balanced accuracy | pCT recall | pCT precision | Test slices |
|---|---|---|---|---|---|
| Random | 99.3% (99.0% to 99.6%) | 99.4% | 99.8% | 99.7% | 2,805 |
| Grouped | 96.0% (91.8% to 98.3%) | 95.5% | 94.7% | 98.5% | 3,560 |

- The error rate is about six times higher on the grouped split (4.0% against 0.7%).
- Positive slices missed: 1 of 572 on the random split, 67 of 1,253 on the grouped split.
- With the screening cut-off (0.233), the grouped model catches 96.4% of positive slices and raises
  a false alarm on 1.9% of the others.
- 55 exact duplicate files were removed.

Confusion matrices (rows are the true class, columns the prediction: nCT, pCT, NiCT):

| True class | Random split | Grouped split |
|---|---|---|
| nCT | 1415, 0, 11 | 2043, 15, 50 |
| pCT | 0, 571, 1 | 36, 1186, 31 |
| NiCT | 5, 2, 800 | 7, 3, 189 |

## Run it

1. On Kaggle, create a notebook and import `ct_scan_classifier.ipynb`.
2. Add the dataset `azaemon/preprocessed-ct-scans-for-covid19`.
3. Turn on a GPU and Internet, then *Run All*.
4. Download `model.pt`, `results.md` and the figures from `outputs/`.

To train outside Kaggle, install `requirements-train.txt` first.

Demo app: `model.pt` is the grouped-split model from the run above. To start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Method

- Exact duplicate files are removed before splitting.
- Pseudo-patients: within each class, files adjacent in file order are clustered by image similarity.
- Both splits use the same model, settings and seed. The epoch with the lowest validation loss is kept.
- The grouped split's confidence interval resamples pseudo-patients, not slices.
- The `pCT` screening cut-off is chosen on validation data, then checked on the test set.
- Grad-CAM shows which regions raise the `pCT` score, for both caught and missed slices.

## Limitations

- The dataset has no patient IDs. Pseudo-patients are a proxy, so some leakage may remain.
- The two splits have different test slices and a different class mix (199 non-informative slices in
  the grouped test set, 807 in the random one), so the gap is not caused by leakage alone.
- Only one seed was run. On the grouped split, validation loss was lowest after the first epoch.
- There is no external test set. Results may not carry over to other hospitals or scanners.
- It classifies single slices, not whole scans or patients.
- Educational only. Not a medical device.

## Credits

- Data: [CT Scans for COVID-19 Classification](https://www.kaggle.com/datasets/azaemon/preprocessed-ct-scans-for-covid19)
  by azaemon on Kaggle, understood to be repackaged from the iCTCF resource (Ning et al., 2020).
- The grouped evaluation and training settings follow the preprint
  [Beyond 99%: Auditing Leakage, Shortcuts and Calibration in COVID-19 CT Classification](https://www.preprints.org/manuscript/202610.2142).
- Project idea from a [reel by chrispathway](https://www.instagram.com/reel/DeMvhvctd0z/).
