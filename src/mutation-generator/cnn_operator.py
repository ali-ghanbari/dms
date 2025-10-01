# Credit: code reused from DeepMutation (by Ma et al.) source code

from keras.layers import Dense, Flatten, Conv2D
import numpy as np
import random


def get_type_layers(model):
    """
    get each type of layer name
    :param model:
    :return: dense layer list, convolution layer list
    """
    dense_layer_list = []
    convolution_layer_list = []
    dense_con_layer_list = []
    flatten_layer_list = []
    for layer in model.layers:
        # choose dense, convolution and flatten layer
        if isinstance(layer, Dense):
            dense_layer_list.append(layer.name)
            dense_con_layer_list.append(layer.name)
        elif isinstance(layer, Conv2D):
            convolution_layer_list.append(layer.name)
            dense_con_layer_list.append(layer.name)
        elif isinstance(layer, Flatten):
            flatten_layer_list.append(layer.name)
    return dense_layer_list, convolution_layer_list, dense_con_layer_list, flatten_layer_list


def summary_model(model):
    """

    :param model:
    :return:
    """
    weights_dict = {}
    neuron_dict = {}
    weight_count = 0
    neuron_count = 0
    for layer in model.layers:
        # we only calculate dense later and conv layer
        if isinstance(layer, Dense) or isinstance(layer, Conv2D):
            layer_weights = layer.get_weights()
            w_n = layer_weights[0].size
            n_n = layer_weights[0].shape[-1]
            weight_count += w_n
            neuron_count += n_n
            weights_dict[layer.name] = weight_count
            neuron_dict[layer.name] = neuron_count
    return weight_count, neuron_count, weights_dict, neuron_dict


def cnn_operator(model, operator, ratio, standard_deviation=0.5):
    """

    :param model:
    :param operator: GF = 0
                     WS = 1
                     NEB = 2
                     NAI = 3
                     NS = 4+
    :param ratio:
    :param standard_deviation:
    :return:
    """
    dense_layer_list, convolution_layer_list, dense_con_layer_list, flatten_layer_list = get_type_layers(model)
    weight_count, neuron_count, weights_dict, neuron_dict = summary_model(model)
    process_weights_num = int(weight_count * ratio) if int(weight_count * ratio) > 0 else 1
    process_neuron_num = int(neuron_count * ratio) if int(neuron_count * ratio) > 0 else 1
    if operator == 0:
        # GF
        process_num_list = random_select(weight_count, process_weights_num, dense_con_layer_list, weights_dict)
        for layer_index in range(len(dense_con_layer_list)):
            if process_num_list[layer_index] == 0:
                continue
            layer_name = dense_con_layer_list[layer_index]
            l_weights = model.get_layer(layer_name).get_weights()
            new_l_weights = weights_gaussian_fuzzing(l_weights, process_num_list[layer_index], standard_deviation)
            model.get_layer(layer_name).set_weights(new_l_weights)

    elif operator == 1:
        # WS
        process_num_list = random_select(neuron_count, process_neuron_num, dense_con_layer_list, neuron_dict)
        for layer_index in range(len(dense_con_layer_list)):
            if process_num_list[layer_index] == 0:
                continue
            layer_name = dense_con_layer_list[layer_index]
            l_weights = model.get_layer(layer_name).get_weights()
            new_l_weights = weights_shuffle(l_weights, process_num_list[layer_index])
            model.get_layer(layer_name).set_weights(new_l_weights)

    elif operator == 2:
        # NEB
        process_num_list = random_select(neuron_count, process_neuron_num, dense_con_layer_list, neuron_dict)
        for layer_index in range(len(dense_con_layer_list)):
            if process_num_list[layer_index] == 0:
                continue
            layer_name = dense_con_layer_list[layer_index]
            l_weights = model.get_layer(layer_name).get_weights()
            new_l_weights = neural_delete_random(l_weights, process_num_list[layer_index])
            model.get_layer(layer_name).set_weights(new_l_weights)
    elif operator == 3:
        # NAI
        process_num_list = random_select(neuron_count, process_neuron_num, dense_con_layer_list, neuron_dict)
        for layer_index in range(len(dense_con_layer_list)):
            if process_num_list[layer_index] == 0:
                continue
            layer_name = dense_con_layer_list[layer_index]
            l_weights = model.get_layer(layer_name).get_weights()
            new_l_weights = neuron_activation_inverse(l_weights, process_num_list[layer_index])
            model.get_layer(layer_name).set_weights(new_l_weights)
    else:
        # NS
        process_num_list = random_select(neuron_count, process_neuron_num, dense_con_layer_list, neuron_dict)
        for layer_index in range(len(dense_con_layer_list)):
            if process_num_list[layer_index] == 0:
                continue
            layer_name = dense_con_layer_list[layer_index]
            l_weights = model.get_layer(layer_name).get_weights()
            new_l_weights = neuron_switch(l_weights, process_num_list[layer_index])
            model.get_layer(layer_name).set_weights(new_l_weights)
    return model


def random_select(total_num, select_num, layer_list, layer_dict):
    """

    :param total_num:
    :param select_num:
    :param layer_list:
    :param layer_dict:
    :return:
    """
    indices = np.random.choice(total_num, select_num, replace=False)
    process_num_list = []
    process_num_total = 0
    for i in range(len(layer_list)):
        if i == 0:
            num = len(np.where(indices < layer_dict[layer_list[i]])[0])
            process_num_list.append(num)
            process_num_total += num
        else:
            num = len(np.where(indices < layer_dict[layer_list[i]])[0])
            num -= process_num_total
            process_num_total += num
            process_num_list.append(num)
    return process_num_list


def weights_gaussian_fuzzing(weights, process_num, standard_deviation=0.5):
    """

    :param weights:
    :param process_num:
    :param standard_deviation:
    :return:
    """
    weights = weights.copy()
    layer_weights = weights[0]
    weights_shape = layer_weights.shape
    flatten_weights = layer_weights.flatten()
    weights_len = len(flatten_weights)
    weights_select = np.random.choice(weights_len, process_num, replace=False)
    for index in weights_select:
        fuzz = np.random.normal(loc=0.0, scale=standard_deviation, size=None)
        flatten_weights[index] = flatten_weights[index] * (1 + fuzz)
    flatten_weights = np.clip(flatten_weights, -1.0, 1.0)
    weights[0] = flatten_weights.reshape(weights_shape)
    return weights


def weights_shuffle(weights, process_num):
    """

    :param weights:
    :param process_num:
    :return:
    """
    weights = weights.copy()
    layer_weights = weights[0].T
    neural_num = len(layer_weights)
    neural_select = random.sample(range(0, neural_num - 1), process_num)
    weights_shape = layer_weights[0].shape
    for neural_index in neural_select:
        flatten_weights = layer_weights[neural_index].flatten()
        np.random.shuffle(flatten_weights)
        flatten_weights = flatten_weights.reshape(weights_shape)
        layer_weights[neural_index] = flatten_weights
    weights[0] = layer_weights.T
    return weights


def neuron_activation_inverse(weights, process_num):
    """
    neuron activation inverse
    weights = -1 * weights
    bias = -1 * bias
    :param weights: one layer weights
    :param process_num:
    :return: mutant model
    """
    weights = weights.copy()
    layer_weights = weights[0].T
    bias = weights[1]
    weights_len = len(layer_weights)
    neural_select = random.sample(range(0, weights_len - 1), process_num)
    weights_shape = layer_weights[0].shape
    for neural_index in neural_select:
        flatten_weights = layer_weights[neural_index].flatten()
        flatten_weights = np.array([-x for x in flatten_weights])
        flatten_weights = flatten_weights.reshape(weights_shape)
        layer_weights[neural_index] = flatten_weights
        bias[neural_index] = -1 * bias[neural_index]
    weights[0] = layer_weights.T
    weights[1] = bias
    return weights


def neural_delete_random(weights, process_num):
    """
    random delete one neural
    weights -> 0
    bias -> 0
    :param weights: layer weights
    :param process_num: mutation ratio
    :return: mutant model
    """
    weights = weights.copy()
    layer_weights = weights[0].T
    bias = weights[1]
    neural_num = len(layer_weights)
    neural_select = random.sample(range(0, neural_num - 1), process_num)
    weights_shape = layer_weights[0].shape
    for neural_index in neural_select:
        layer_weights[neural_index] = np.full(weights_shape, 0)
        bias[neural_index] = 0
    weights[0] = layer_weights.T
    weights[1] = bias
    return weights


def neuron_switch(weights, process_num):
    """

    :param weights:
    :param process_num:
    :return:
    """
    weights = weights.copy()
    layer_weights = weights[0].T
    bias = weights[1]
    neural_num = len(layer_weights)
    select_num = process_num
    for i in range(select_num):
        neuron_pair = random.sample(range(0, neural_num - 1), 2)
        flag = layer_weights[neuron_pair[0]]
        layer_weights[neuron_pair[0]] = layer_weights[neuron_pair[1]]
        layer_weights[neuron_pair[1]] = flag
        flag = bias[neuron_pair[0]]
        bias[neuron_pair[0]] = bias[neuron_pair[1]]
        bias[neuron_pair[1]] = flag
    weights[0] = layer_weights.T
    weights[1] = bias
    return weights


def cnn_operator_name(int_operator):
    """

    :param int_operator:
    :return:
    """
    if int_operator == 0:
        return 'GF'
    elif int_operator == 1:
        return 'WS'
    elif int_operator == 2:
        return 'NEB'
    elif int_operator == 3:
        return 'NAI'
    else:
        return 'NS'
