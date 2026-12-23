# The Bangkok Loan Desk

A consumer-lending team in Bangkok once asked for "the most accurate model" for loan defaults. The candidate list they had been shown - a 30-layer neural network with 400k parameters - would have been slower to train than every traditional alternative, harder to explain to a regulator, and, on their 40,000-row table, almost certainly no better than gradient boosting.

Accuracy was also the wrong target: with a 6% default rate, predicting "no default" for everyone is 94% accurate and costs the bank its deposit base.

The lesson stuck with every team I have trained since: pick the simplest model that answers the business question, and pick metrics that lie to nobody.