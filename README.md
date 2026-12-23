# Call-Campaign Lead Scoring

**Business question:** a bank's call centre phones customers to sell a term deposit. Only about 1 in 9 calls ends in a sale. Can a model rank customers so agents phone the likeliest buyers first, and how far down the list should they go?

**Answer in one line:** calling the **top 20% of the model's list finds 64% of all sales**. With £8 per call and £120 margin per sale, the best plan is to call only the **top third of customers**: that makes **£62k instead of £45k** from calling everyone (+36%), with 67% fewer calls.

![Gains chart: calling the top 20% finds 64% of sales](outputs/gains_chart.png)

## The data

41,188 real phone calls from a Portuguese bank's marketing campaigns, May 2008 to November 2010 (UCI *Bank Marketing* dataset). For each call there is information on the customer (age, job, marital status, education, loans), the contact (mobile or landline, month, day, how many times they'd been called), their history with earlier campaigns, and the state of the economy at the time. 4,640 calls (11.3%) ended in a sale.

**One field is deliberately left out:** call duration. A long call nearly always means a sale, so including it makes a model look brilliant, but you only know the duration *after* the call. A model for deciding whom to call can't use it. Spotting this kind of "leakage" is one of the most common things interviewers ask about.

## Key findings

**1. Ranking works.** On 8,238 calls held back from training:

| Model | Ranking quality (AUC) | Top 10% converts … | Top 20% converts … |
|---|---:|---:|---:|
| Gradient boosting | **0.81** | 4.6 × the average | 3.2 × the average |
| Logistic regression | 0.79 | 4.3 × the average | 3.1 × the average |

*AUC is the chance the model scores a random buyer above a random non-buyer: 0.5 is a coin toss, 1.0 is perfect.*

**2. Stop at about a third of the list.** Each call costs money, so past a point the extra sales don't cover the extra calls. Profit peaks at the top 33%, and the curve is flat between about 20% and 50%. A team short of agents can stop at 20% and lose very little.

![Profit by how far down the list you call](outputs/profit_curve.png)

**3. Simple rules for the call centre, straight from the data:**

| Who | Bought |
|---|---:|
| Customers who said yes to the *previous* campaign | **65%** |
| Customers never contacted before | 9% |
| Called on a mobile | 15% |
| Called on a landline | 5% |
| First call in this campaign | 13% |
| Fifth call or later to the same person | 6% |

- **Call past buyers first.** They are 7 times more likely to say yes.
- **Prefer mobiles.** They convert at almost three times the landline rate.
- **Cap repeat calls at about three.** Each extra call to the same person converts worse and costs the same.

![Each extra call to the same customer converts worse](outputs/calls_vs_conversion.png)

**4. Timing matters more than the customer.** The fields the model leans on most are the economy indicators (employment, consumer prices, interest rates) and the month. Campaigns run when the economy is uncertain did much better. That leads to the biggest warning:

**5. Models trained on the past can break when the world changes.** Trained on the first 80% of calls and tested on the last 20%, when the economy and the campaign had changed (subscription rates jumped from 6% to 31%), gradient boosting's AUC fell from 0.81 to **0.60**, while the simpler logistic regression held up at **0.75**. In production, retrain often and keep an eye on ranking quality, and keep a simple model as a fallback.

![What the model relies on most](outputs/drivers.png)

## How it works

1. **Prepare** ([`src/scoring.py`](src/scoring.py)): drop call duration, and turn the "999 = never contacted" code into a clear yes/no flag.
2. **Split**: hold back a random 20% of calls for testing; the stress test trains on earlier calls and tests on later ones.
3. **Train two models**: logistic regression (one-hot encoded categories, scaled numbers) and gradient boosting (scikit-learn's HistGradientBoosting). The model is chosen by 5-fold cross-validation on the training data only.
4. **Gains and profit**: sort the held-back customers by score, count the sales captured at every 1% of the list, and turn that into profit using the cost-per-call and margin settings at the top of [`src/run.py`](src/run.py).
5. **Explain**: permutation importance, which measures how much worse the ranking gets when each field is shuffled.

Outputs in `outputs/`: the charts, `gains_table.csv` (sales captured at every 1% of the list), `drivers.csv`, `call_list_top500.csv` (the 500 best-scored test customers) and `results.json`.

## Run it yourself

```bash
pip install -r requirements.txt
python src/run.py
```

Change `COST_PER_CALL` and `VALUE_PER_SALE` at the top of `src/run.py` to see how the best cut-off moves.

## Tests

```bash
pytest
```

5 tests check that call duration is removed and the "never contacted" flag is built correctly, that the time split keeps calls in order, the gains, lift and profit maths on a hand-worked example, and that both models clearly beat random ordering on real data (AUC above 0.72, top 10% converting at more than 2.5 times the average).

## Limits

- £8 per call and £120 per sale are assumptions; the real figures would change where the line should stop, but not the ranking.
- The data is from 2008 to 2010 and from one bank. The method carries over; the exact rates don't.
- A lead score says who is likely to buy, not who is likely to buy *because* they were called. Measuring that needs an experiment with a group that isn't called (uplift modelling).

## Tools

Python, pandas, scikit-learn, matplotlib, pytest.

## Data

S. Moro, P. Cortez and P. Rita, *Bank Marketing* dataset, UCI Machine Learning Repository (2014). https://doi.org/10.24432/C5K306. Licensed CC BY 4.0.
