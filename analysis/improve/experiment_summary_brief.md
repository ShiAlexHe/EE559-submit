# Brief Experiment Summary

## Ablation and K-Fold Checks

Single-split ablation suggested that dropping a few features might improve performance, but 5-fold checks showed that these gains were mostly not stable. For Task 3, removing features generally hurt performance, so ablation is more useful for interpretation than for selecting a smaller final feature set.

## Voting Ensembles

Several voting methods were tested, including hard voting, soft averaging, weighted voting, and rank averaging. Voting did not improve threshold-based accuracy or balanced accuracy over the best single model. For Task 3, voting improved ranking metrics such as ROC-AUC, but this did not translate into better final classification performance.

## Regularization Experiments

For Task 3, lower model complexity and feature dropout were the most promising MLP improvements. Input noise and label smoothing did not provide consistent gains. Early stopping looked good on one split, but 5-fold validation did not support it.

## Combined Useful Methods

Combining lower model complexity with feature dropout gave the best average 5-fold result among the tested MLP variants:

- Original MLP mean balanced accuracy: `0.5884`
- Combined method mean balanced accuracy: `0.6152`
- Average improvement: `+0.0268`

The gain is promising but not fully stable, since it improved 3 out of 5 folds and the confidence interval still crossed zero.

## Overall Takeaway

The most defensible improvement is a smaller, more regularized MLP with feature dropout. It modestly improves average balanced accuracy, but the evidence is not strong enough to claim a robust performance gain. The final report should present this as a promising regularization direction rather than a confirmed new best model.
