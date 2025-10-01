import sys
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1]

import numpy as np # noqa

from mutation_consumer import ArchivingMutationConsumer # noqa
from mutation_source import MutationGenerator # noqa

import tensorflow as tf
physical_devices = tf.config.list_physical_devices('GPU')
tf.config.experimental.set_memory_growth(physical_devices[0], enable=True)


if __name__ == '__main__':
    is_lstm = sys.argv[2] == 'l'
    model_filename = sys.argv[3]
    test_inputs_filename = sys.argv[4]
    test_outputs_filename = sys.argv[5]
    test_inputs = np.load(test_inputs_filename)
    test_outputs = np.load(test_outputs_filename)
    gen = MutationGenerator(model_filename, is_lstm, test_inputs, test_outputs)
    ar = ArchivingMutationConsumer()
    gen.get_mutations([ar])
    ar.close()
