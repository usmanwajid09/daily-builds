"""SGD classifier with modified Huber loss."""
from .sgd_classifier_huber import SGDClassifierHuber, modified_huber_loss
__all__ = ["SGDClassifierHuber", "modified_huber_loss"]
