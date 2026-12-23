# The 98% Model That Was Worth 74%

An e-commerce fraud team once showed me a model scoring 0.98 AUC on a benchmark that should have topped out near 0.85. Where was the magic? The row count: transactions from the same order appeared in both train and test folds, and one feature was the order's final chargeback status - a column computed after the fact.

The model was not predicting fraud; it was reading the future. We removed the column, deduplicated by order, split by time, and the honest score was 0.74 - which, unlike 0.98, shipped, monitored, and worked.