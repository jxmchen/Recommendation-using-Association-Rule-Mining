# Beyond association rules: other methods, and a plan for a bigger version

This project asked a narrow question: would association rules, mined the textbook way ([Agrawal et al. 1993](#references)), have made useful "customers also bought" suggestions for this retailer? The [results](results.md) say yes against best-sellers, but a post-hoc check found something more useful. A plain co-occurrence table, with no support or confidence thresholds and no significance test, did a little better than the rules (17.7% against 16.1% of hidden products found among five suggestions). Rules with two-product antecedents made things slightly worse.

So the useful signal is "bought together". The rule-mining machinery (thresholds, rule lengths, Fisher tests) mostly decides what to throw away. This note covers what else could use that signal better, and how a more ambitious version of this project could test it properly. It is a plan, not a result: nothing below has been run on this data.

## What association rules can't do

- **No ranking model.** A rule list is a filtered co-occurrence table. Evidence from a 15-product order is combined by a fixed rule (here, the highest confidence among the rules that fire). Nothing is learned about how to combine evidence.
- **Hard thresholds.** Support and confidence cut-offs throw away weak but real associations, and the best setting sat at the edge of the grid. A model that weights evidence by how much there is avoids the choice.
- **No personalisation.** Rules look only at the current order. Many of this retailer's customers are shops that reorder the same products. Their history is likely the strongest signal there is, and rules ignore it.
- **No cold start.** 8.6% of products in test orders had never been sold in final training. Rules, like any method built on co-occurrence alone, can't suggest them.
- **They go stale.** Only 24% of rules mined on one nine-month window were found again in the same nine months a year later. Rules need regular re-mining, and nothing in the method says how often.

## Methods worth trying

Roughly in order of effort, with the reason each fits this data.

### 1. Better item-to-item models

These are closest to what worked here, and they are cheap.

- **Item-based nearest neighbours** ([Sarwar et al. 2001](#references); [Deshpande & Karypis 2004](#references); [Linden et al. 2003](#references) describe Amazon's version). Score each candidate by summing its similarity to every product in the query. Similarity can be cosine, conditional probability with a popularity penalty, or lift. The summed baseline here did poorly, probably because raw conditional probabilities favour products bought with many things. Normalised similarities may fix that, though whether to sum or take the highest similarity is itself open: here, the highest beat the sum. This is the standard first thing to try.
- **Sparse linear models: SLIM and EASE** ([Ning & Karypis 2011](#references); [Steck 2019](#references)). These learn an item-to-item weight matrix that predicts each product from the rest of the basket, which is exactly the leave-one-out task used here. EASE has a closed-form solution. With about 4,700 products it is one matrix inversion, so it takes seconds. In published comparisons it is often hard to beat.

### 2. Personalised models

- **Implicit-feedback matrix factorisation** ([Hu, Koren & Volinsky 2008](#references)) and **Bayesian personalised ranking** ([Rendle et al. 2009](#references)). These learn a vector for each customer and each product from purchase history. They fit repeat wholesale buyers well, and they can be combined with the current basket.
- **Next-basket models.** These predict a customer's next order from their past orders: [Rendle et al. 2010](#references) (factorising personalised Markov chains) and TIFU-KNN ([Hu et al. 2020](#references)), which blends a customer's own purchase frequencies, weighted toward recent orders, with similar customers'. [Li et al. 2023](#references) found that much of the measured skill of next-basket models comes from simply predicting repeat purchases. Any new model should therefore be scored separately on repeat products and on new ones.

### 3. Sequence and graph models

- **Self-attention over a customer's history:** SASRec ([Kang & McAuley 2018](#references)) and BERT4Rec ([Sun et al. 2019](#references)).
- **Graph models of the product co-purchase network,** such as LightGCN ([He et al. 2020](#references)).

These are the most expressive options, and the least likely to pay off at this size. Several careful reproductions found tuned simple baselines matching or beating neural recommenders ([Ferrari Dacrema et al. 2019](#references); [Ludewig & Jannach 2018](#references) for session-based models). They belong at the end of the list, and only if the simpler models leave a clear gap.

### 4. Cold start from product descriptions

A hybrid model such as LightFM ([Kula 2015](#references)) learns from product features as well as purchases, so a new product can be suggested from day one. The features could be description text, the shared 5-digit stem of colour variants, and price. Text embeddings of the descriptions would make a stronger feature. Since these descriptions are short catalogue names, a small sentence-embedding model would do.

### 5. Two-stage retrieval and ranking

Production systems usually split the job ([Covington et al. 2016](#references)). Cheap models (co-occurrence, EASE, the customer's own history) propose a few hundred candidates. A learned ranker, such as gradient-boosted trees, then orders them using features like co-occurrence strength, recency, the customer's past purchases, price, and season. This is also where business rules belong, such as stock levels and margin.

## Evaluating it properly

- **A fresh test period.** This project's test (September to December 2011) has been used, and the data ends there. A new round should either pre-register again and evaluate on rolling time windows, treating the old test as one window among several, or move to a dataset with a longer history. Candidates are dunnhumby's *The Complete Journey* and Ta-Feng, which have dates. Instacart has only the days between orders, so it doesn't suit rolling time windows.
- **A task closer to use.** Leave-one-out within an order ignores the order in which products went into the basket. Next-basket prediction (predict a customer's next order from their history) is closer to email or homepage suggestions. In-session completion is closer to "also bought" on a product page. The project should pick the task that matches where the suggestions would appear.
- **More than hit rate.** Hit rate and recall should come with NDCG for rank order, catalogue coverage, and a repeat-versus-new split. Every metric should use the full candidate list: sampled-negative metrics can reverse rankings ([Krichene & Rendle 2020](#references)).
- **The same discipline as here.** That means a pre-registered primary comparison against the strongest simple baseline, which is now the co-occurrence table, not best-sellers. It also means a cluster bootstrap over customers, and a dated record of every deviation.
- **Then an experiment.** An offline hit isn't a sale. The [A/B sizing](results.md#sizing-an-ab-test) shows that this retailer's customer base could only detect large lifts in revenue per order. A real test would need a metric with less noise than revenue, such as click-through on suggestions or add-to-basket rate, or a much larger retailer.

## A plan for the bigger version

1. **Baselines on the same harness.** Add item-kNN with normalised similarity, EASE, and a "your usual products" repeat baseline to the existing scorer, and check each against brute force as was done here. If EASE beats co-occurrence clearly, that alone is a useful result.
2. **Change the task.** Add next-basket evaluation with rolling time windows, and report repeat and new products separately.
3. **Personalise.** Add implicit ALS, BPR, and TIFU-KNN. This is where wholesale reordering should show up.
4. **Cold start.** Add LightFM with description and variant features, scored on products never sold before. Every current method scores zero on them.
5. **Only then, sequence models.** Add SASRec, tuned as carefully as the baselines. Keep it only if it wins by more than the bootstrap interval.
6. **Write up the business case.** Pair the best model with an experiment design sized on a metric the retailer could actually move.

## References

- Agrawal, R., Imieliński, T., & Swami, A. (1993). Mining association rules between sets of items in large databases. *SIGMOD*.
- Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. *RecSys*.
- Deshpande, M., & Karypis, G. (2004). Item-based top-N recommendation algorithms. *ACM TOIS*, 22(1).
- Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019). Are we really making much progress? A worrying analysis of recent neural recommendation approaches. *RecSys*.
- He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., & Wang, M. (2020). LightGCN: Simplifying and powering graph convolution network for recommendation. *SIGIR*.
- Hu, H., He, X., Gao, J., & Zhang, Z.-L. (2020). Modeling personalized item frequency information for next-basket recommendation. *SIGIR*.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. *ICDM*.
- Kang, W.-C., & McAuley, J. (2018). Self-attentive sequential recommendation. *ICDM*.
- Krichene, W., & Rendle, S. (2020). On sampled metrics for item recommendation. *KDD*.
- Kula, M. (2015). Metadata embeddings for user and item cold-start recommendations. *CBRecSys workshop, RecSys*.
- Li, M., Jullien, S., Ariannezhad, M., & de Rijke, M. (2023). A next basket recommendation reality check. *ACM TOIS*.
- Linden, G., Smith, B., & York, J. (2003). Amazon.com recommendations: Item-to-item collaborative filtering. *IEEE Internet Computing*, 7(1).
- Ludewig, M., & Jannach, D. (2018). Evaluation of session-based recommendation algorithms. *User Modeling and User-Adapted Interaction*, 28.
- Ning, X., & Karypis, G. (2011). SLIM: Sparse linear methods for top-N recommender systems. *ICDM*.
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). BPR: Bayesian personalized ranking from implicit feedback. *UAI*.
- Rendle, S., Freudenthaler, C., & Schmidt-Thieme, L. (2010). Factorizing personalized Markov chains for next-basket recommendation. *WWW*.
- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. *WWW*.
- Steck, H. (2019). Embarrassingly shallow autoencoders for sparse data. *WWW*.
- Sun, F., Liu, J., Wu, J., Pei, C., Lin, X., Ou, W., & Jiang, P. (2019). BERT4Rec: Sequential recommendation with bidirectional encoder representations from transformer. *CIKM*.
