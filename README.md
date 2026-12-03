# Risk Analysis for Offering Bank Products

DS5002 Data Science Tools & Techniques.

Teacher: Sir Waqas Arif 

Group: 26K-8025 Muddassir Ali Rana , 26K-8015 Shan, 26K-8027 Arman Shakil.

A bank officer should know whether a customer is Low, Medium, or High risk before offering a credit card, personal loan, car finance, home finance, or term deposit. Real Pakistani customer records are not public, so this project builds a synthetic book, cleans it, engineers one row per customer, and trains two classifiers. A staff screen then loads the saved model and turns a customer’s details into a risk group, the reasons behind it, and a product offer.

This is a class project on synthetic data. It is not a live credit policy and must not be used to approve or refuse a real customer.

## What the project does

1. Generate 10,000 synthetic customers, their products, and about one million transactions over 12 months.
2. Clean the three tables and build a customer-level feature table.
3. Explore which profiles and behaviours sit with Low, Medium, and High risk.
4. Train logistic regression and a random forest, compare them on a held-out test set, and keep one model.
5. Apply an offer rule that also respects the State Bank guideline: monthly installments should stay under about 50% of income.
6. Let an officer enter a customer on a screen and see the risk, the charts, and the offer.

The expensive mistake is calling a High-risk customer safe. Accuracy is a weak headline here, because 60% of customers are already Low. A model that says “Low” for everyone scores about 60% accuracy and finds none of the risky customers. The project therefore leads with High-class recall, and it tunes the models on High-class F1 so that false alarms are punished as well as misses.

## How to run it

Python 3.11 or newer. This machine uses Python 3.14. From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The screen, once the saved model is in `models/`:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Open http://localhost:8501. Fill in the customer, or press one of the three example buttons, then press **Check this customer**. The risk group, three charts, and the offer appear under the form.

The notebooks already have saved outputs, and the CSV files and the trained pipeline are already in this folder. Open them from the project root or from `notebooks/`. Both locations resolve `data/` and `models/` correctly.

- `notebooks/DS5002_Project.ipynb` — generate, clean, engineer features, and explore.
- `notebooks/DS5002_Modeling.ipynb` — train, compare, and save the pipeline.

Do not rerun Part 1 of the first notebook unless you intend to rebuild the book. Generation is seeded (`random_state` 42) but it writes about a million transactions and takes a long time. Modeling reads `data/cleaned/customer_features.csv`. It does not rebuild the transactions.

## Project structure

```text
README.md
requirements.txt
notebooks/
  DS5002_Project.ipynb       data, cleaning, features, exploration
  DS5002_Modeling.ipynb      both models, comparison, saved pipeline
app/
  app.py                     staff screen
  risk_screen.py             scoring and the offer rule, no Streamlit import
data/
  raw/                       customers, products, transactions as first saved
  cleaned/                   cleaned tables and customer_features.csv
models/
  risk_pipeline.joblib       the model the screen loads
```

`app/risk_screen.py` can be imported and tested without starting the screen. The screen only draws the form and the charts. Both the notebook and the screen use the same offer rule.

## Data

The book is synthetic and follows a Pakistani retail pattern: cities and provinces, occupations, tax-filer status, account type, and a product mix of credit card, personal loan, car finance, home finance, and term deposit. Province mix follows published personal-deposit shares. The risk label is a noisy score of debt burden, income stability, late payments, and a hidden discipline trait. Those hidden traits are not columns in the saved table.

After cleaning:

| Table | Rows | Role |
| --- | ---: | --- |
| Customers | 10,000 | One person: profile, income, city, tax status, risk label |
| Products | 5,913 | Open and closed facilities, installment, repayment status |
| Transactions | 1,002,975 | 12 months of credits, spending, bills, fees, and balances |
| Customer features | 10,000 | One modelling row per customer, 34 columns, no missing values |

The label split is exact: Low 6,000, Medium 2,800, High 1,200.

Repayment status (On Time, Late, Default) is not used as a predictor. It is almost the label itself. Using it would make the model look strong without learning anything an officer does not already know.

## Features

The model uses 23 columns. The rest stay in `customer_features.csv` for the exploration, but they repeat a fact the model already has.

Numeric:

- age, years with the bank, monthly income
- average balance, lowest balance
- income regularity (share of the last 12 months in which salary, pension, remittance, or a deposit arrived)
- utility bills paid, late fees, installments paid on the 15th or later
- digital payment share
- spending relative to income
- debt burden (active installments divided by income)
- flags for an active credit card, personal loan, car finance, home finance, and term deposit

Categorical: gender, city, province, occupation, account type, tax status (filer or non-filer).

Left out of the model, and why:

| Column | Why it is not a model input |
| --- | --- |
| customer_id | An identifier, not a behaviour |
| income_band | A copy of monthly income, kept for charts |
| income_credit_months | The same fact as income regularity |
| salary_months | Zero for every non-salaried job, so it copies occupation |
| average inflow, outflow, spending | They grow with income; spending-to-income is the habit |
| active installment amount | Debt burden already divides it by income |
| transaction count | Volume, not risk |
| count of active financing products | The product flags already say which ones are open |

Two fields on the screen need a plain reading:

- **How often does income arrive?** is income regularity. Left means many empty months. Right means income landed almost every month. Salary credits count here.
- **How do they usually pay?** is the digital share of payments the customer started. Mobile app and a shop card machine count as digital. ATM, cash, and the branch counter do not. Salary landing in the account, auto-debit, and direct credit are excluded, because the customer did not choose that channel.

Province is filled from the city, so the screen cannot pair Lahore with Sindh.

## Why these models

The label is mostly a noisy mix of a few strong, roughly linear signals: late fees, late installments, spending against income, debt burden, how regularly income arrives, occupation, and whether the customer files a tax return. The proposal also asks for factors that two different algorithms agree on, and for a result a teacher can read.

**Logistic regression** is the first model because each factor has a direction. A positive High-class coefficient pushes that customer toward High. The screen uses those contributions as the “what pushed the score toward High” chart.

**Random forest** is the second model. It can capture splits and interactions that a straight line misses. It is there to check that the logistic regression result is not an artefact of one algorithm. The two models agreed on 83.0% of the 2,000 test customers (Cohen’s kappa 0.705). The factors they share are debt burden, late fees, late installments, occupation, spending relative to income, and tax status. City and province can look important in the logistic regression because one city dummy gets a large coefficient. The forest does not treat place as a main factor, and the exploration agrees: city, province, and gender barely separate risk.

Models that were considered and not used:

| Model | Why it was not the course choice |
| --- | --- |
| A single decision tree | The forest is the same idea with less variance. A tree is useful as a picture, not as the scored model. |
| K-nearest neighbours | City and occupation become many 0/1 columns, so distance stops meaning “similar customer”. It has no feature importance, and the rare High customers are outvoted by Low neighbours. |
| Gradient boosting | It might score a little higher, but the label is mostly linear plus noise. A small gain would be harder to explain, and the proposal wants factors two algorithms agree on. |
| A neural network | Too much model for a three-class label built from a handful of known signals, and it does not name the factors. |

## How the models were trained

The split comes first. A stratified 80/20 split (8,000 train, 2,000 test) is taken before any scaling, resampling, or fitting. Both sides keep the 60% / 28% / 12% mix.

Scaling and one-hot encoding sit inside a scikit-learn `ColumnTransformer`. SMOTE sits inside an imbalanced-learn pipeline, so it runs only on each training fold. The test set is never resampled. At prediction time SMOTE is skipped; the saved pipeline still scores one real customer.

`GridSearchCV` uses 5 stratified folds, shuffled, with `random_state` 42. The search metric is High-class F1, not raw High recall. Tuning on recall alone would reward a model that calls everyone High.

| Model | Grid | Chosen setting | Cross-validated High F1 |
| --- | --- | --- | --- |
| Logistic regression | `C` in {0.1, 1, 10} | `C` 0.1, lbfgs, 2,000 iterations | 0.597 |
| Random forest | depth {8, 16}, leaf {5, 20} | 200 trees, depth 8, leaf 20 | 0.579 |

## Results on the test set

2,000 customers, of which 240 are High.

| Model | Accuracy | Macro F1 | High precision | High recall | High F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always Low | 0.600 | 0.250 | 0.000 | 0.000 | 0.000 | — |
| Logistic regression | 0.676 | 0.620 | 0.522 | 0.642 | 0.576 | 0.819 |
| Random forest | 0.676 | 0.612 | 0.556 | 0.579 | 0.567 | 0.811 |

Logistic regression, class by class on the test set:

| Class | Precision | Recall | F1 | Customers |
| --- | ---: | ---: | ---: | ---: |
| Low | 0.839 | 0.757 | 0.796 | 1,200 |
| Medium | 0.463 | 0.514 | 0.487 | 560 |
| High | 0.522 | 0.642 | 0.576 | 240 |

Medium is the hard class for both models. High customers are recovered more often than a majority guess, at the cost of some false High calls: about half of the customers called High are not High.

Train against test, High recall: logistic regression 0.685 versus 0.642 (gap 0.044). Random forest 0.697 versus 0.579 (gap 0.118). The forest memorises the training book more.

The kept model is logistic regression. The rule is: when High precision is within 5 points, keep the model with higher test High recall; otherwise keep the higher High F1. Precision was within 5 points (0.522 against 0.556), and logistic regression found more of the High customers, with a smaller train-to-test gap.

The screen’s percentages are model scores after SMOTE. They are not the share of customers in each group. The caption on the screen says this.

## The offer rule

Risk class is not the only input. The same rule is in the modeling notebook and in `app/risk_screen.py`.

| Condition | Offer |
| --- | --- |
| High risk, or installments already at least 50% of income | No new financing |
| Medium risk, or installments at least 35% of income, or income in fewer than about 10 of the last 12 months | Limited offer only |
| Otherwise | Standard offer |

- **No new financing.** No credit card, personal loan, car finance, or home finance. A term deposit can still be offered, because it is the customer’s own money and adds no installment.
- **Limited offer.** A small card or personal loan only, and only if the new installment keeps total debt service under 50% of income. No home finance on top of an existing installment.
- **Standard offer.** A card and a personal loan can be offered. Car finance only inside the 50% line. Home finance only when income is regular and existing debt is low.

The screen also lists warning signs: irregular income, spending near or above income, debt at 35% or at the 50% line, any late fee, and any installment paid on the 15th or later.

On the test set, using the logistic regression prediction, Low customers fell into limited or standard offers, Medium customers into limited offers, and High customers into no new financing.

## The staff screen

`app/app.py` is the form. Age, years with the bank, income regularity, payment channel, late fees, late installments, and utility bills are sliders. Money fields show a rupee caption as they are typed. The debt caption explains the 35% and 50% lines before the button is pressed.

After **Check this customer** the page shows:

- the risk group and the three scores
- a bar chart of those scores
- installments against the 50% line
- the five strongest pushes toward High, from the logistic regression contributions
- the offer card and any warnings

The three example buttons load a real customer from the feature table whose saved label and the model’s prediction agree, then score that customer immediately.

## What the exploration already showed

These links are partly by construction, because the label was built from debt, stability, and late payments. They still show that the feature table recovered the signals it was given.

- Freelancers are High more often (about 29%) than business owners (about 18%), students (about 10%), salaried customers (about 8%), or retired customers (about 5%).
- Higher income bands are High more often, because that income is what makes car and home finance possible. Above 400k is about 33% High; under 50k is about 10% High.
- City, province, and gender barely separate the classes.
- High versus Low medians: income regularity about 0.75 versus 1.00, spending about 85% of income versus about 68%, and debt burden about 11% versus none.
- About 77% of Low customers and 61% of Medium customers have no active financing, against about 31% of High customers.
- The strongest rank correlations with the ordered risk label are late fees, late installments, debt burden, the number of active financing products, and spending relative to income. Income regularity moves the other way.

## Limits

- The customers, transactions, and labels are synthetic. A real book would need to be tested again before any offer rule was used.
- The label was built from the same kinds of signals the model then “discovers”. Agreement with those signals is expected. It is not proof that the model would rank real defaults.
- Only 35 customers have a debt burden above 50%, so that SBP threshold is rare in this book.
- High precision on the test set is 0.522. Roughly half of the High calls are wrong. The rule treats a High call as “no new financing”, which is the cautious side of that error.
- Medium F1 is about 0.49. The screen can place a borderline customer in the wrong middle band.
- Scores are not probabilities of the original 12% High rate, because training was rebalanced.
- One officer screen is not an audit trail, a policy engine, or a core-banking integration.

## Tools

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, imbalanced-learn (SMOTE and its pipeline), joblib, Jupyter, Streamlit, and Altair for the charts on the screen. Versions are pinned loosely in `requirements.txt`.
