# US Airline Sentiment Classifier (WiDS 6.0 Midterm)

**Author:** Sourish (`26b2277`)  
**Project:** NLP for Beginners: Build Your Own AI/ML-Powered Chatbot · WiDS 6.0  
**Notebook:** `midterm.ipynb`

---

## Problem and Data

The goal of this project is to classify tweets directed at US airlines into three sentiment categories: **negative**, **neutral**, or **positive**.

* **Source:** Twitter US Airline Sentiment dataset (`Tweets.csv`), loaded with `text` and `label` columns.
* **Size & Cleanup:** Started with **14,640** tweets and **0** missing values. Removing **213** duplicate tweets left **14,427** unique tweets (preventing identical tweets from leaking into both train and test sets). After preprocessing, **23** tweets became empty (e.g., only a handle or emoji) and were dropped, leaving **14,404** tweets.
* **Label Distribution (before empty-row removal):** The dataset is heavily skewed toward complaints:
  * **Negative:** 9,080 (62.94%)
  * **Neutral:** 3,057 (~21.19%)
  * **Positive:** 2,290 (~15.87%)

Because of this imbalance, simply guessing `negative` for every tweet achieves ~**63%** accuracy.

---

## What I Did

To keep evaluation honest, I used a **stratified 80/20 train/test split** (`11,523` train / `2,881` test) so label proportions stayed consistent across both sets (within `0.01%`). All text statistics, vocabularies, and models were fit strictly on the training set.

**Preprocessing choices (`preprocess`):**
* **Lowercasing:** Ensures words like `Flight` and `flight` are counted as the same token.
* **Removing URLs and `@` mentions:** Links and airline handles rarely carry sentiment on their own.
* **Stripping punctuation and numbers (`[^a-z\s]`):** Keeps only alphabetic tokens and spaces to cut down noise.
* **Removing stopwords *except* negations:** Standard filler words add little signal, but I deliberately kept negation words (`no`, `not`, `never`, `cant`, `dont`, etc.) so phrases like `"not helpful"` don't lose their meaning.
* **Lemmatizing (`WordNetLemmatizer`):** Groups inflected forms together (e.g., `flights` → `flight`).

This reduced the unique vocabulary across the dataset from **30,105** words to **10,124** words. Cleaned text was converted into **TF-IDF features** (`11,523 × 8,999` sparse matrix, `99.91%` zeros).

I then compared four approaches on the same held-out test set:
1. **Majority baseline:** Always predicts `negative`.
2. **Rule-based classifier:** Hand-picked keyword lists for each label with majority fallback.
3. **Multinomial Naive Bayes (`MultinomialNB`)**
4. **Logistic Regression (`LogisticRegression`)**

---

## Results

| Approach | Accuracy | Macro F1 |
| :--- | :---: | :---: |
| Majority baseline | 0.6300 | 0.2577 |
| Part 4 rules | 0.6581 | 0.5060 |
| Naive Bayes | 0.6900 | 0.4679 |
| **Logistic Regression** | **0.7851** | **0.7033** |

* **Train vs. Test Accuracy:** Naive Bayes scored `0.7460` train / `0.6900` test; Logistic Regression scored `0.8737` train / `0.7851` test (slight overfitting with a ~`0.09` gap, but still clearly the strongest overall).
* **Per-Class Performance (Logistic Regression):**
  * **Negative:** Precision `0.809`, Recall `0.936`, F1 `0.868`
  * **Neutral:** Precision `0.641`, Recall `0.440`, F1 `0.522`
  * **Positive:** Precision `0.811`, Recall `0.648`, F1 `0.720`

### Confusion Matrix (Naive Bayes and Logistic Regression)

![Logistic Regression Confusion Matrix]()<img width="1007" height="821" alt="LR Confusion Matrix" src="https://github.com/user-attachments/assets/8e9322dd-0b91-4244-8f62-aff30dc72a37" />


)mg width="1007" height="821" alt="LR Confusion Matrix" src="https://github.com/user-attachments/assets/e8276dc8-0b18-4ad1-b2bc-7e6d66fd5523" 


---

## What I Learned

1. **Accuracy alone is misleading on imbalanced data.** Always guessing `negative` gets `0.6300` accuracy, and Naive Bayes looks decent at `0.6900`, yet Naive Bayes only gets a `0.4679` macro F1 because it barely predicts neutral (`0.141` recall) or positive (`0.225` recall). Macro F1 gave a much fairer picture.
2. **Bag-of-words / TF-IDF models fail on negation combinations, sarcasm, and default-class bias.** When testing new sentences on Logistic Regression, `"Not bad at all, actually had a pretty decent experience."` was predicted as `negative` because it doesn't truly understand double negation, and `"The plane is scheduled to depart at 4 PM from gate 12."` was also labeled `negative` because there were no strong positive/neutral keywords and the training data leans heavily negative. Sarcastic tweets (like praising a reply after 2 hours on hold) also confuse simple word weights.
3. **Adding more features isn't always better.** Adding bigrams (`ngram_range=(1, 2)`) slightly *dropped* both accuracy (`0.7796`) and macro F1 (`0.6821`), likely because extra rare word pairs diluted the weights. In contrast, switching to `class_weight="balanced"` traded a small dip in accuracy (`0.7633`) for a noticeably higher macro F1 (`0.7203`).

---

## What I'd Try Next

* **Keep emojis and punctuation cues:** Cleaning stripped emojis and exclamation marks, which carry strong sentiment on Twitter (especially for short or sarcastic tweets).
* **Tune regularization and `min_df`:** Filtering out very rare words/bigrams before adding `ngram_range=(1, 2)` could capture useful negation pairs without exploding feature noise.
* **Move beyond word counts :** TF-IDF treats `"good"` and `"great"` as completely unrelated columns and ignores word order. Word embeddings or a lightweight transformer model would better handle synonyms, negation, and context.
* **Cross-validation instead of tuning on the test set:** Trying many ideas and picking the best test score risks overfitting to one split; a validation set or k-fold CV would give more trustworthy results.
