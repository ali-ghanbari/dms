import sys
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1]

from os import path
import statistics
import numpy as np
import gc
import tensorflow as tf

from bss_mutation_tester import BSSMutationTester
from random_selection_tester import RandomMutationTester
from mutation_source import HistoryMutationSource

from keras.models import load_model

# csv_file.write('Fraction,Time(Min),Time(Max),Time(Avg),MS(Min),MS(Max),MS(Avg)\n')


if __name__ == '__main__':
    model_filename = sys.argv[2]
    selection_fraction = float(sys.argv[3])
    
    base_dir = path.dirname(model_filename)
    mutants_archive_filename = path.join(base_dir, 'mutants.tar.gz')
    test_inputs_filename = path.join(base_dir, 'test_inputs.npy')
    test_outputs_filename = path.join(base_dir, 'test_outputs.npy')
    ms = HistoryMutationSource(mutants_archive_filename)
    test_inputs = np.load(test_inputs_filename)
    test_outputs = np.load(test_outputs_filename)

    original_model = load_model(model_filename)
    rmt = RandomMutationTester(original_model, test_inputs, test_outputs, selection_fraction)
    rmt.do_mutation_testing(ms)
    
    with open(path.join(base_dir, 'random.csv'), 'a') as csv_file:
        csv_file.write('%.4f,%.4f,%.4f\n' % (selection_fraction,
                                             rmt.get_mutation_testing_time(),
                                             rmt.get_mutation_score()))
    
    
    # with open(path.join(base_dir, 'bss-default.csv'), 'w') as csv_file:
    #     csv_file.write('Threshold,Time(Min),Time(Max),Time(Avg),Mutation Score\n')
    #     bss_times = []
    #     score = 0
    #     is_failed = False
    #     for i in range(5):
    #         print('Iteration #%d...' % i)
    #         ms = HistoryMutationSource(mutants_archive_filename)
    #         test_inputs = np.load(test_inputs_filename)
    #         test_outputs = np.load(test_outputs_filename)
    #         original_model = load_model(model_filename)
    #         rmt = BSSMutationTester(original_model, test_inputs, test_outputs)
    #         is_failed = is_failed or rmt.is_failed()
    #         rmt.do_mutation_testing(ms)
    #         bss_times.append(rmt.get_mutation_testing_time())
    #         score = rmt.get_mutation_score()
    #         del rmt
    #         del original_model
    #         del test_inputs
    #         del test_outputs
    #         del ms
    #         gc.collect()
    #         tf.keras.backend.clear_session()
    #     csv_file.write('%.4f,%.4f,%.4f,%.4f,%.4f%s\n' % (10,
    #                                                      min(bss_times),
    #                                                      max(bss_times),
    #                                                      statistics.mean(bss_times),
    #                                                      score,
    #                                                      '*' if is_failed else ''))
