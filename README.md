# Risk Analysis for Offering Bank Products

<p align="center">
  <img alt="DS5002" src="https://img.shields.io/badge/course-DS5002-1F4E79">
  <img alt="Python 3.11 or newer" src="https://img.shields.io/badge/python-3.11%2B-3776AB">
  <img alt="Kept model" src="https://img.shields.io/badge/kept%20model-logistic%20regression-1B7F4E">
  <img alt="Test High recall" src="https://img.shields.io/badge/test%20High%20recall-64.2%25-B8860B">
  <img alt="Synthetic data" src="https://img.shields.io/badge/data-synthetic%2C%20not%20a%20live%20policy-B42318">
</p>

Teacher: Sir Waqas Arif.
Group: 26K-8025 Muddassir Ali Rana, 26K-8015 Shan, 26K-8027 Arman Shakil.

A bank officer needs a risk group before offering a credit card, a personal loan, car finance, home finance, or a term deposit. This project builds a synthetic Pakistani book, cleans it, scores each customer, and opens a staff screen for the offer.

Jump to [the picture of the work](#1-process), [the results](#3-results), or [how to run the screen](#4-how-to-run-it).

## At a glance

| | |
| --- | --- |
| Customers | **10,000**, with about **1 million** transactions |
| Risk mix | **60%** Low · **28%** Medium · **12%** High |
| Kept model | **Logistic regression**, checked against a random forest |
| Test High recall | **64.2%** (a model that says Low for everyone scores **0%**) |
| The two models agree | **83%** of test customers, kappa **0.705** |
| Offer line | No new financing once installments reach **50%** of income |

> Synthetic class project. These scores are not a live credit decision.

The expensive mistake is calling a High-risk customer safe. Sixty percent of the book is already Low, so accuracy alone rewards a model that finds nobody risky. The search uses High-class F1. The write-up leads with High-class recall.

## 1. Process

The work follows the proposal in six stages. Each stage has a home in the repository, and later stages read the file the previous stage saved. Modeling does not rebuild the million transactions.

| Stage | What happens | Where |
| --- | --- | --- |
| 1. Generate | 10,000 customers, their products, and 12 months of transactions. Seed 42. | `notebooks/DS5002_Project.ipynb`, Part 1 |
| 2. Clean | Duplicates, text, missing values, dates, bad amounts, and confirmed corrupt figures. | Same notebook, Part 2 |
| 3. Features | One modelling row per customer. Ratios replace raw rupee totals that only copy income. | Same notebook, Part 3 |
| 4. Explore | Which profiles and which account behaviours sit with Low, Medium, and High. | Same notebook, Part 4 |
| 5. Model | Stratified holdout, logistic regression, random forest, agreement check, one saved pipeline. | `notebooks/DS5002_Modeling.ipynb`, Parts 5–7 |
| 6. Offer screen | Officer enters a customer. The saved pipeline and the same offer rule return the decision. | `app/app.py` and `app/risk_screen.py` |

```mermaid
flowchart LR
  A["Raw tables<br/>10,000 customers"] --> B["Cleaned tables"]
  B --> C["One row per customer<br/>34 columns"]
  C --> D["80 / 20 split<br/>before any fit"]
  D --> E["Logistic regression"]
  D --> F["Random forest"]
  E --> G["Saved pipeline<br/>High recall 64.2%"]
  F --> G
  G --> H["Staff screen<br/>risk, charts, offer"]
```

## 2. Methodology

### 2.1 Synthetic book

Province shares follow State Bank of Pakistan personal-deposit figures (Statistics on Scheduled Banks, MFBs and DFIs in Pakistan, June 2026, Table 6.1, Personal deposits). Cities inside a province are split by an estimate of city size, because the SBP table does not publish a city split. Occupations are Salaried, Business, Freelancer, Retired, and Student. Each occupation has its own income level, income spread, and chance that income arrives in a given month. Account types are Saving, Current, and Islamic. Tax status is Filer or Non-filer.

Products are a credit card, a personal loan, car finance, home finance, and a term deposit. Term deposits do not create an installment. Financing products do.

The risk label is built before the transactions are written, from a noisy score:

- debt burden (active installments divided by income)
- income stability
- the count of late installment months
- a hidden discipline trait
- non-filer status
- a small random noise term

Customers at or below the 60th percentile of that score are Low, up to the 88th percentile are Medium, and the rest are High. That cut is why the book is exactly 6,000 / 2,800 / 1,200. Discipline and stability are used to generate the book. They are not saved as columns, so the model cannot read the label’s private ingredients. It has to recover the public traces: late fees, late installments, spending, debt, and how often income arrives.

A late installment is a loan installment or a credit card payment on day 15 or later. On-time payments in the generator fall on days 3–10. Repayment status on the product row (On Time, Late, Default) is stored for cleaning and exploration. It is not a model input. It is nearly the label.

Channels on a transaction are Mobile App, POS, ATM, Branch, Auto Debit, and Direct Credit. Only payments the customer started enter the digital-share feature. Mobile App and POS are digital. ATM and Branch are cash or counter. Auto Debit and Direct Credit are excluded.

### 2.2 Cleaning

Part 2 works on copies of the generated tables. The raw files stay in `data/raw/`.

1. Duplicate rows are counted and removed.
2. Text columns are stripped of extra whitespace.
3. A missing occupation becomes `Unknown`.
4. Negative income is treated as missing. It is filled with the median income of that occupation, and with the overall median when the occupation is unknown.
5. A term deposit has no repayment status, so the status is Not Applicable. A missing status on any other product becomes Unknown.
6. Transaction dates arrive as `YYYY-MM-DD` and as `DD/MM/YYYY`. Both are parsed. Product open dates are converted the same way.
7. Ages outside a plausible range become missing and are filled with the occupation median.
8. A negative transaction amount is turned into a positive amount. Direction already says whether money came in or went out.
9. A confirmed 100-times corruption in a transaction amount is divided back down.
10. Negative balances are inspected by customer, direction, and transaction type. They are kept. An account in this book can go below zero, and the screen accepts a negative balance.

Income, installment, and amount outliers are inspected by occupation and by product. They are not all deleted. A high income can be a real business customer, and that is part of the risk story in Part 4.

After cleaning the modelling inputs have no missing values.

### 2.3 Feature engineering

Transactions are rolled up to the customer. The feature table has 10,000 rows and 34 columns and is saved as `data/cleaned/customer_features.csv`.

Definitions used later by both the model and the screen:

| Feature | Definition |
| --- | --- |
| Income regularity | Distinct months with a salary, pension, foreign remittance, cash deposit, cheque deposit, or incoming transfer, divided by 12 |
| Digital share | Customer-started payments on Mobile App or POS, divided by customer-started payments on those channels plus ATM and Branch |
| Spending to income | Everyday spending divided by monthly income. Loan installments, card payments, and late fees are not spending |
| Debt burden | Sum of monthly installments on active financing products, divided by income. Term deposits and closed products add nothing |
| Late fees | Count of late-payment-fee transactions in 12 months |
| Late installments | Loan installment or credit card payment on day 15 or later |
| Average balance | Mean of the month-end balance. Month-end is the last `balance_after_pkr` in that customer-month |
| Lowest balance | Smallest balance after any transaction in the year |
| Income band | Under 50k, 50k–100k, 100k–200k, 200k–400k, Above 400k. Charts only |

The model uses 23 of the 34 columns. Dropped columns repeat a fact the model already has. Keeping both would split one logistic coefficient across two columns and split one forest importance the same way.

| Kept out | Reason |
| --- | --- |
| `customer_id` | An identifier |
| `income_band` | A bin of monthly income |
| `income_credit_months` | The same fact as income regularity |
| `salary_months` | Zero for every job that is not salaried, so it copies occupation |
| Average inflow, outflow, and spending | They scale with income. Spending-to-income is the habit |
| Active installment in rupees | Debt burden already divides it by income |
| Transaction count | Volume, not risk |
| Count of active financing products | The five product flags already say which facilities are open |
| Repayment status | Nearly the label |

Numeric inputs: age, years with the bank, monthly income, average balance, lowest balance, income regularity, utility bills, late fees, late installments, digital share, spending to income, debt burden, and the five product flags.

Categorical inputs: gender, city, province, occupation, account type, tax status.

### 2.4 Exploration

Part 4 asks the proposal’s first questions before any model is fit. Profile charts show occupation, income band, city, province, gender, age, and account type against the risk mix. Behaviour charts compare medians of regularity, spending, debt, balances, and late payments across the three classes. A correlation then treats Low as 0, Medium as 1, and High as 2. That correlation describes the table. It is not the model’s own importance ranking.

### 2.5 Models

Two classifiers are trained. A third algorithm is not added just to raise the score.

**Logistic regression** is the explainable model. Each factor has a direction on the High class. A positive contribution pushes that customer toward High. The staff screen’s reason chart is those contributions, grouped back to the original column by summing the one-hot pieces, not by taking the single largest dummy.

**Random forest** is the check. It can split on interactions a straight line misses. If the forest and the logistic regression name the same factors and mostly the same customers, the result is not an artefact of one algorithm.

Not used, and why:

| Candidate | Reason it is not the course model |
| --- | --- |
| One decision tree | The forest is the same idea with less variance. A tree is a picture, not the scored model. |
| K-nearest neighbours | One-hot city and occupation distort distance. There is no feature importance. High customers are outvoted by Low neighbours, and the features must be scaled with care. |
| Gradient boosting | A small gain is possible, but the label is mostly linear plus noise, and a boosted model is harder to read beside the proposal’s request for shared factors. |
| A neural network | Too much model for three classes built from a few known signals, and it does not name the factors. |

Training order:

1. Stratified 80/20 split first: 8,000 train, 2,000 test. Both sides stay 60% Low, 28% Medium, 12% High. Nothing is fit before this split.
2. `ColumnTransformer`: `StandardScaler` on the numeric columns, `OneHotEncoder(handle_unknown="ignore")` on the categorical columns.
3. SMOTE inside an imbalanced-learn `Pipeline`, so it runs only on the training rows of each fold. The test set is never resampled. At prediction time the SMOTE step is skipped.
4. `GridSearchCV`, 5 stratified folds, shuffled, `random_state` 42, `n_jobs` 1, refit on the full training set.
5. The search metric is High-class F1. Tuning on High recall alone would reward a model that calls everyone High.

| Model | Search | Chosen | Cross-validated High F1 |
| --- | --- | --- | --- |
| Logistic regression | `C` in {0.1, 1, 10} | `C` 0.1, lbfgs, 2,000 iterations | 0.597 |
| Random forest | depth {8, 16}, minimum leaf {5, 20} | 200 trees, depth 8, leaf 20 | 0.579 |

Reported metrics, on the untouched test set: accuracy, macro F1, High precision, High recall, High F1, and weighted one-vs-rest ROC-AUC. The baseline is “Always Low”. Train and test High recall are compared so overfitting is visible. Cohen’s kappa measures agreement between the two models. ROC-AUC uses alphabetically sorted class labels, because this version of scikit-learn requires that order.

### 2.6 Which model is kept

Among models whose High precision is within 5 points of the other, keep the one with higher test High recall. If that precision gap is wider than 5 points, keep the higher High F1. Both models stay in the notebook. Only the winner is written to `models/risk_pipeline.joblib`.

The file stores the model name, the pipeline, the column lists, the class order, the test High recall, and both sets of best parameters. A reload check predicts the first 20 test rows again and requires the same labels.

### 2.7 Offer rule

The class is not the whole decision. The same function is in the modeling notebook and in `app/risk_screen.py`.

| Condition | Band |
| --- | --- |
| Predicted High, or debt burden at least 0.50 | No new financing |
| Predicted Medium, or debt burden at least 0.35, or income regularity under 0.80 | Limited offer only |
| Otherwise | Standard offer |

- **No new financing.** No credit card, personal loan, car finance, or home finance. A term deposit can still be offered. It is the customer’s own money and adds no installment.
- **Limited offer.** A small card or personal loan only, and only if the new installment keeps total debt service under 50% of income. No home finance on top of an existing installment.
- **Standard offer.** A card and a personal loan can be offered. Car finance only inside the 50% line. Home finance only when income is regular and existing debt is low.

Warning signs, shown with the score: income regularity under 0.80, spending over 90% of income, debt at 35% or at 50%, any late fee, any late installment.

The 50% line is the SBP consumer-financing guide that monthly installments should not exceed about half of income. The 35% line is this project’s earlier caution, inside that limit.

```mermaid
flowchart TD
  A["Scored customer"] --> B{"High risk,<br/>or installments at least 50% of income?"}
  B -->|Yes| C["No new financing"]
  B -->|No| D{"Medium risk,<br/>installments at least 35%,<br/>or income in under 10 of 12 months?"}
  D -->|Yes| E["Limited offer only"]
  D -->|No| F["Standard offer"]
  C --> G["A term deposit can still be offered"]
  E --> G
  F --> G
```

### 2.8 Staff screen

`app/app.py` is the form. `app/risk_screen.py` loads the pipeline, builds one row, predicts, and applies the offer rule. Province is taken from the city, so Lahore cannot be saved as Sindh.

Sliders: age, years with the bank, how often income arrives, how the customer usually pays, late fees, late installments, utility bills. Money fields show a rupee caption while they are typed. The installment caption states the share of income and the 35% and 50% lines before the button is pressed.

**How often does income arrive?** is income regularity. Left is many empty months. Right is income in almost every month.

**How do they usually pay?** is the digital share. Left is mostly cash, ATM, or the branch. Right is mostly the mobile app or a shop card machine. Salary landing in the account is not counted.

After **Check this customer** the page shows the risk banner, the three scores, a score chart, installments against the 50% line, the five strongest pushes toward High, the offer card, and the warnings. The three example buttons load a customer whose stored label and the model’s prediction agree, then score that customer at once.

The percentages are model scores after SMOTE. They are not the share of customers in each group. The screen says so under the metrics.

## 3. Results

### 3.1 The book after cleaning

| Table | Rows | What it holds |
| --- | ---: | --- |
| Customers | 10,000 | Profile, income, city, tax status, risk label |
| Products | 5,913 | Facility, status, installment or deposit, repayment status |
| Transactions | 1,002,975 | 12 months of credits, spending, bills, fees, and balances |
| Customer features | 10,000 × 34 | Modelling table, no missing values |

```mermaid
pie showData
    title Risk mix of 10,000 customers
    "Low" : 6000
    "Medium" : 2800
    "High" : 1200
```

Customers with at least one active financing product: **3,310**. Customers already over the 50% installment line: **35**.

### 3.2 What the exploration found

These associations are partly by construction, because the label was built from debt, stability, and late payments. They show that the feature table recovered those signals. They are not a claim that a city or a job causes default.

High-risk share by occupation:

| Occupation | High-risk share |
| --- | ---: |
| Freelancer | 29.4% |
| Business | 18.3% |
| Student | 9.5% |
| Unknown | 8.7% |
| Salaried | 7.7% |
| Retired | 5.3% |

High-risk share by income band:

| Income band | High-risk share |
| --- | ---: |
| Under 50k | 9.8% |
| 50k–100k | 9.0% |
| 100k–200k | 11.6% |
| 200k–400k | 17.8% |
| Above 400k | 32.8% |

The top band is the risky one, not the bottom. Higher income is what makes car and home finance possible. The rupee figure on its own is not a sign of safety. High-risk customers are not poorer: median income is Rs 127,200, against Rs 95,100 for Low.

City, province, and gender barely separate the classes. A current account is only slightly riskier than a saving or Islamic account. Non-filers are more often Medium than filers. The High share is about the same.

Behaviour, by the stored risk label:

| | Low | Medium | High |
| --- | ---: | ---: | ---: |
| Median income regularity | 1.00 | 0.83 | 0.75 |
| Median spending / income | 0.68 | 0.78 | 0.85 |
| Median debt burden | 0 | 0 | 0.11 |
| Share with no active financing | 76.6% | 61.4% | 30.9% |
| Mean late fees | 0.04 | 0.18 | 1.18 |
| Mean late installments | 0.04 | 0.22 | 1.65 |
| Median average balance | Rs 346,445 | Rs 253,446 | Rs 211,050 |

Bill counts and the digital share barely differ, so those two are weak warning signs on their own.

Correlation with the ordered risk score (Low = 0, Medium = 1, High = 2):

| Feature | Correlation |
| --- | ---: |
| Late fees | 0.439 |
| Late installments | 0.404 |
| Debt burden | 0.374 |
| Active financing count | 0.357 |
| Spending / income | 0.350 |
| Monthly income | 0.150 |
| Income regularity | −0.280 |
| Digital share | −0.049 |

Holding home finance, car finance, or a personal loan sits with a much higher High share. A term deposit sits slightly the other way. The interesting risk in this book is not the 35 customers over the 50% line. It is irregular income, heavy spending, an existing installment, and a history of paying late.

### 3.3 Test-set model comparison

2,000 customers, of which 240 are High. The test customers were not used to choose `C`, tree depth, or leaf size.

```mermaid
xychart-beta
    title "Share of High-risk customers found on the test set"
    x-axis ["Always Low", "Random forest", "Logistic regression"]
    y-axis "High recall" 0 --> 0.8
    bar [0.000, 0.579, 0.642]
```

| Model | Split | Accuracy | Macro F1 | High precision | High recall | High F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always Low | Test | 0.600 | 0.250 | 0.000 | 0.000 | 0.000 | — |
| Logistic regression | Train | 0.690 | 0.642 | 0.543 | 0.685 | 0.606 | 0.838 |
| Logistic regression | Test | 0.676 | 0.620 | 0.522 | 0.642 | 0.576 | 0.819 |
| Random forest | Train | 0.729 | 0.683 | 0.634 | 0.697 | 0.664 | 0.860 |
| Random forest | Test | 0.676 | 0.612 | 0.556 | 0.579 | 0.567 | 0.811 |

Logistic regression on the test set, class by class:

| Class | Precision | Recall | F1 | Customers |
| --- | ---: | ---: | ---: | ---: |
| Low | 0.839 | 0.757 | 0.796 | 1,200 |
| Medium | 0.463 | 0.514 | 0.487 | 560 |
| High | 0.522 | 0.642 | 0.576 | 240 |

Both models beat “Always Low” on the High class. Accuracy is almost the same, 67.6%, and it hides the difference that matters: logistic regression finds 64.2% of High customers, the forest finds 57.9%. About half of the logistic regression’s High calls are not truly High (precision 0.522). Medium is the hard class for both models, with an F1 near 0.49.

High-recall gap, train minus test: logistic regression 0.044, random forest 0.118. The forest fits the training book more tightly.

### 3.4 Do the two algorithms agree?

On the 2,000 test customers they predict the same class 83.0% of the time. Cohen’s kappa is 0.705.

Logistic regression is the row. Random forest is the column.

|  | Forest Low | Forest Medium | Forest High |
| --- | ---: | ---: | ---: |
| Logistic Low | 1,010 | 72 | 1 |
| Logistic Medium | 162 | 431 | 29 |
| Logistic High | 4 | 71 | 220 |

Disagreement is mostly on the Medium boundary. The two models rarely swap a clear Low for a clear High.

Strongest High-class factors. Logistic figures are the largest absolute coefficient inside that original column. Forest figures are importances summed back to the original column.

| Rank | Logistic regression | | Random forest | |
| ---: | --- | ---: | --- | ---: |
| 1 | Occupation | 0.946 | Late fees | 0.153 |
| 2 | Spending / income | 0.812 | Late installments | 0.152 |
| 3 | Late fees | 0.741 | Spending / income | 0.140 |
| 4 | Tax status | 0.671 | Occupation | 0.089 |
| 5 | Late installments | 0.359 | Lowest balance | 0.074 |
| 6 | Debt burden | 0.352 | Debt burden | 0.067 |
| 7 | City | 0.258 | Income regularity | 0.065 |
| 8 | Province | 0.197 | Tax status | 0.060 |

In the top eight of both: debt burden, late fees, late installments, occupation, spending relative to income, and tax status.

City and province rank high in the logistic regression because one city dummy can carry a large coefficient. The forest does not treat place as a main factor, and Part 4 does not either. Place is not one of the factors the project recommends as a reason to refuse a product.

### 3.5 Offers on the test set

The kept logistic regression’s predicted class, passed through the offer rule:

| Predicted risk | Limited offer | No new financing | Standard offer |
| --- | ---: | ---: | ---: |
| Low | 143 | 0 | 940 |
| Medium | 622 | 0 | 0 |
| High | 0 | 295 | 0 |

Every predicted High customer is refused new financing. Every predicted Medium customer is limited. Most predicted Low customers receive a standard offer. The 143 Low customers on a limited offer are there because income is irregular or existing installments are already heavy, even though the class itself is Low.

### 3.6 Decision

Logistic regression is the saved model. High precision was within 5 points (0.522 against 0.556), and its test High recall was higher (64.2% against 57.9%), with the smaller overfit gap. Test High recall of the saved pipeline is 64.2%.

What an officer can take from the two algorithms together:

- Late fees, late installments, spending close to income, an existing debt burden, occupation, and tax-filer status are the factors both models use.
- A High call means no new card, loan, car finance, or home finance. A term deposit can still be offered.
- A Medium call, irregular income, or installments already near 35% of income means a small facility only, and only inside the 50% line.
- City, province, and gender are weak reasons to change an offer.

## 4. How to run it

Python 3.11 or newer. This machine uses Python 3.14. From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The screen, once `models/risk_pipeline.joblib` is present:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Open http://localhost:8501. Enter the customer, or press **Try a calm customer**, **Try a middle customer**, or **Try a risky customer**, then press **Check this customer**. Charts appear after that button.

The notebooks already contain their outputs, and the CSV files and the pipeline are already saved. Open either notebook from the project root or from `notebooks/`. Both locations find `data/` and `models/`.

Do not rerun Part 1 unless the book itself should be rebuilt. Generation is seeded, but it writes about a million transactions. `DS5002_Modeling.ipynb` only reads `data/cleaned/customer_features.csv`.

## 5. Repository layout

```text
README.md                  this report
requirements.txt
notebooks/
  DS5002_Project.ipynb     Parts 1–4: generate, clean, features, exploration
  DS5002_Modeling.ipynb    Parts 5–7: both models, agreement, offer, saved pipeline
app/
  app.py                   staff screen
  risk_screen.py           scoring and the offer rule, importable without Streamlit
data/
  raw/                     customers.csv, products.csv, transactions.csv
  cleaned/                 cleaned tables and customer_features.csv
models/
  risk_pipeline.joblib     logistic regression pipeline used by the screen
```

## 6. Limits

- Customers, transactions, and labels are synthetic. The same factors would need to be checked on a real book before any offer rule was used in a bank.
- The label was built from debt, stability, late payments, and noise. Recovering those signals is expected. It is not proof that the model would rank real defaults.
- Only 35 customers sit above the 50% installment line, so that threshold is rare here.
- High precision is 0.522. Roughly half of the High calls are wrong. The offer rule treats a High call as “no new financing”, which is the cautious side of that error.
- Medium F1 is about 0.49. A borderline customer can land in the wrong middle band.
- Scores on the screen are not the original 12% High rate. Training was rebalanced so the rare class would not be ignored.
- The screen is a decision aid for this project. It is not an audit trail, a policy engine, or a core-banking connection.

## 7. Tools

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, imbalanced-learn (SMOTE and its pipeline), joblib, Jupyter, Streamlit, and Altair for the charts on the screen. Package floors are in `requirements.txt`.

## 8. References

### Data sources

1. State Bank of Pakistan. *Statistics on Scheduled Banks, MFBs and DFIs in Pakistan*, June 2026, Chapter 6, Table 6.1 (Personal deposits by province). Used for the province shares of the synthetic customers. https://www.sbp.org.pk
2. State Bank of Pakistan. *Prudential Regulations for Consumer Financing*. Used for the 50% line in the offer rule: monthly installments should not be more than about half of the borrower's income. https://www.sbp.org.pk

The customer and transaction data in this repository is synthetic. It was generated in `notebooks/DS5002_Project.ipynb` (Part 1) and contains no real customer information.

### Methods

3. Chawla, N. V., Bowyer, K. W., Hall, L. O., and Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357. https://doi.org/10.1613/jair.953
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. Used for Logistic Regression, Random Forest, GridSearchCV, StratifiedKFold, the preprocessing steps and the metrics.
5. Lemaître, G., Nogueira, F., and Aridas, C. K. (2017). Imbalanced-learn: A Python Toolbox to Tackle the Curse of Imbalanced Datasets in Machine Learning. *Journal of Machine Learning Research*, 18(17), 1–5. Used for SMOTE and the imbalanced-learn `Pipeline`.
6. DS5002 Data Science Tools & Techniques lecture notebooks, Sir Waqas Arif, Fall 2026.

### Tools and libraries

7. Harris, C. R. et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
8. McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61. (pandas)
9. Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering*, 9(3), 90–95.
10. Waskom, M. L. (2021). seaborn: statistical data visualization. *Journal of Open Source Software*, 6(60), 3021.
11. Streamlit, used for the staff screen. https://streamlit.io
12. VanderPlas, J. et al. (2018). Altair: Interactive Statistical Visualizations for Python. *Journal of Open Source Software*, 3(32), 1057. Used for the charts on the staff screen.
13. joblib, used to save and load the final pipeline. https://joblib.readthedocs.io
