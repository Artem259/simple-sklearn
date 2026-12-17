"""Supervised machine learning algorithms for classification tasks.

This subpackage contains implementations of standard classification models.
All estimators in this module inherit from
[`sklearn.base.BaseEstimator`][] and [`sklearn.base.ClassifierMixin`][].

Available models:

 - [`OneRClassifier`][.OneRClassifier]:
    1R (One Rule) classification.
 - [`NaiveBayesClassifier`][.NaiveBayesClassifier]:
    Categorical Naive Bayes classification.
 - [`KNeighborsClassifier`][.KNeighborsClassifier]:
    K-Nearest Neighbors classification.
 - [`ID3DecisionTreeClassifier`][.ID3DecisionTreeClassifier]:
    Decision Tree classification using the ID3 algorithm.
"""

from ._id3_decision_tree import ID3DecisionTreeClassifier
from ._k_neighbors import KNeighborsClassifier
from ._naive_bayes import NaiveBayesClassifier
from ._one_r import OneRClassifier

__all__ = [
    "ID3DecisionTreeClassifier",
    "KNeighborsClassifier",
    "NaiveBayesClassifier",
    "OneRClassifier",
]
