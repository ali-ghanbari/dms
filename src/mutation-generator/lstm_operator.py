# Credit: code reused from DeepMutation (by Ma et al.) source code

import numpy as np
from keras.layers import LSTM, Dense


def lstm_operator(model, operator, ratio=0.01, standard_deviation=0.5, precision_num=2):
    """

    :param model:
    :param operator:
        0  - static gaussian fuzzing
        1+ - static weight precision reduction
    :param ratio:
    :param standard_deviation:
    :param precision_num:
    :return:
    """
    if operator == 0:
        for layer in model.layers:
            if isinstance(layer, LSTM) or isinstance(layer, Dense):
                weights = layer.get_weights()
                weights[0] = weights_gaussian_fuzzing(weights[0], ratio, standard_deviation)
                layer.set_weights(weights)
    else:
        for layer in model.layers:
            if isinstance(layer, LSTM):
                weights = layer.get_weights()
                weights[0] = weights_precision_reduction(weights[0], ratio, precision_num)
                layer.set_weights(weights)
    return model


def weights_gaussian_fuzzing(weights, ratio, standard_deviation=0.5):
    """

    :param weights:
    :param ratio:
    :param standard_deviation:
    :return:
    """
    weights_shape = weights.shape
    flatten_weights = weights.flatten()
    weights_len = len(flatten_weights)
    weights_select = np.random.choice(weights_len, int(weights_len * ratio), replace=False)
    for index in weights_select:
        fuzz = np.random.normal(loc=0.0, scale=standard_deviation, size=None)
        flatten_weights[index] = flatten_weights[index] * (1 + fuzz)
    flatten_weights = np.clip(flatten_weights, -1.0, 1.0)
    weights = flatten_weights.reshape(weights_shape)
    return weights


def weights_precision_reduction(weights, ratio, precision_num=2):
    """

    :param weights:
    :param ratio:
    :param precision_num:
    :return:
    """
    weights_shape = weights.shape
    flatten_weights = weights.flatten()
    weights_len = len(flatten_weights)
    change_len = int(weights_len * ratio)
    if change_len < 1:
        change_len = 1
    weights_select = np.random.choice(weights_len, change_len, replace=False)
    for index in weights_select:
        flatten_weights[index] = round(flatten_weights[index], precision_num)
    weights = flatten_weights.reshape(weights_shape)
    return weights
