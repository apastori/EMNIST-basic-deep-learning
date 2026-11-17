"""Provide a neural network for EMNIST balanced character classification.

Ensemble members are configured in ``member_nn_config.ENSEMBLE_MEMBERS`` and
built as ``MemberNeuralNetwork`` instances. Recipes differ by width, dropout,
learning rate, weight decay, epochs, label smoothing, and augmentation.

Default entry point trains five diverse members, saves weights under
``models/``, and reports the soft-voted prediction accuracy.
"""
