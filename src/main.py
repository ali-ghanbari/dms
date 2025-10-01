import os
import sys
import gc

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1]

import numpy as np  # noqa
from keras.models import load_model  # noqa
from keras.backend import clear_session # noqa

from mutation_source import HistoryMutationSource  # noqa
from mutation_tester import FourierMutationTester, VanillaMutationTester  # noqa

if __name__ == '__main__':
    command = sys.argv[2]
    model_filename = sys.argv[3]
    ti_filename = sys.argv[4]
    to_filename = sys.argv[5]
    mutants_filename = sys.argv[6]
    if command == 'vanilla':
        basedir = sys.argv[7]
        print('=======[Vanilla]=======')
        print('Loading test dataset...')
        test_inputs = np.load(ti_filename)
        test_outputs = np.load(to_filename)
        print('Loading model...')
        model = load_model(model_filename)
        generator = HistoryMutationSource(basedir, mutants_filename)
        mt = VanillaMutationTester(model, test_inputs, test_outputs)
        generator.get_mutations([mt])
        with open('vanilla.csv', 'w') as f:
            f.write('Mutation Score,Time(s)\n')
            f.write('%f,%f\n' % (mt.get_mutation_score(), mt.get_mutation_testing_time()))
    elif command == 'fourier':
        red_low = float(sys.argv[7])
        red_high = float(sys.argv[8])
        threshold_low = float(sys.argv[9])
        threshold_hi = float(sys.argv[10])
        basedir = sys.argv[11]
        total_time = 0
        for samples_per_class in [1, 3, 5, 10, 20, 30, 40, 50, 100, 200, 300]:
            fourier_csv_filename = 'fourier-%d.csv' % samples_per_class
            print('=======[Reduction Constraint: %.3f ~ %.3f]=======' % (red_low, red_high))
            print('Loading test dataset...')
            test_inputs = np.load(ti_filename)
            test_outputs = np.load(to_filename)
            print('Loading model...')
            model = load_model(model_filename)
            generator = HistoryMutationSource(basedir, mutants_filename)
            mt = FourierMutationTester(model,
                                       test_inputs,
                                       test_outputs,
                                       basedir,
                                       samples_per_class=samples_per_class,
                                       reduction_constraint=(red_low, red_high),
                                       threshold_search_range=(threshold_low, threshold_hi))
            generator.get_mutations([mt])
            if not mt.test_representatives():
                total_time += mt.get_mutation_testing_time()
                del model
                del generator
                del mt
                clear_session()
                gc.collect()
                continue
            with (open(fourier_csv_filename, 'w') as fourier_csv):
                fourier_csv.write('Mutants,Test Samples,Threshold,Clusters,Binary Search Tries,Mutation Score,Time(s)\n')
                fourier_csv.write('%d,%d,%f,%d,%d,%f,%f\n' % (mt.get_num_mutants(),
                                                              mt.get_sample_size(),
                                                              mt.get_threshold(),
                                                              mt.get_num_clusters(),
                                                              mt.get_bin_search_tries(),
                                                              mt.get_mutation_score(),
                                                              total_time))
    else:
        print('Error: Unknown flavor')
