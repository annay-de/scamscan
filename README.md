# ScamScan

**Wording can be faked. The maths inside an ID can't.**

ScamScan checks Indian job postings and offer letters in three ways. A trained language model scores wording and highlights the words that most influenced it. India-specific rules flag patterns such as advance fees and paid review tasks. The ID check decodes CIN, GSTIN and PAN and compares them against claims about the company. With a Groq key, an AI investigator searches the live web for corroboration and links to its sources.

The **Polished fake offer letter** sample shows the difference. Its language score is low, yet its GSTIN fails the checksum and its CIN contradicts its claimed incorporation date and status. All example employers and IDs are fictional.

## Run locally

Open `index.html` in a modern browser. The language model and ID checks work offline because the page includes the model export. External verification links and the optional Groq investigation require internet access.

## Model

The model was trained on the committed Kaggle *Real or Fake Job Posting Prediction* dataset (17,880 postings, 866 labelled fraudulent). An 80/20 stratified split with seed 42 was used. Metrics below refer to the held-out fraud class.

| Precision | Recall | F1 | ROC-AUC |
| ---: | ---: | ---: | ---: |
| 0.76617 | 0.89017 | 0.82353 | 0.99099 |

The classifier uses up to 5,000 TF-IDF unigrams and class-balanced logistic regression. The dataset is US-heavy, so the language score is a screening signal for Indian offers. A checksum verifies the structure of a number. Use the official records to verify that it belongs to the sender. A CIN encodes only the year, so a previous-year registration can only produce a possible recent-incorporation warning.

### Retrain and test

```sh
python -m pip install pandas scikit-learn
python train.py
node test.mjs
```

Training regenerates `model.json`, `test_rows.json` and the copy of the model embedded in `index.html` for offline use. The tests compare JavaScript predictions to Python and check the identifier decoder and sample verdicts.

## Deploy to GitHub Pages

In the repository, open **Settings → Pages → Deploy from a branch**. Select **main** and **/ (root)**, then save.

## Investigate a job link

With a Groq key saved, paste a public job URL and select **Analyse offer**. The investigator tries to open the listing, searches for the same job on the employer’s careers site, and looks for independent fraud alerts. If a listing is blocked or expired, it can look for indexed results and explain what it could verify. Paste the posting text alongside the link to run the offline language and ID checks too.

## Enable live investigation

Create a key at [Groq Console](https://console.groq.com/keys). Open **Settings** in ScamScan, paste the key and select **Save key**. The browser stores the key in localStorage and uses it to authenticate directly with Groq. With a key saved, analysing an offer sends job links, extracted details, and up to the first 2,000 characters to Groq. **Clear key** removes the saved key. Never commit an API key.

ScamScan provides screening signals. Not legal advice.
