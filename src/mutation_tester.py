import pickle
from time import time
import numpy as np
from numpy.fft import fft

from mutation_consumer import MutationConsumer
from clustering import do_clustering
from keras.models import model_from_json


class MutationTester(MutationConsumer):
    def __init__(self, model, test_inputs, test_outputs):
        print('Applying original model on test data...')
        start_time = time()
        model_predictions = model.predict(test_inputs, verbose=0)
        self._original_predictions = np.argmax(model_predictions, axis=1)
        self._num_classes = model_predictions.shape[-1]
        self._test_inputs = test_inputs
        self._test_outputs = test_outputs
        self._total_mutants = 0
        self._killed_mutants = 0
        self._killed_classes_sum = 0
        end_time = time()
        self._mutation_testing_time = end_time - start_time

    def _killed_classes(self, mutant_predictions):
        # Traditionally, a mutant is killed if original model and the mutated model differ in their output
        # But, as per Ma et al., this metric is not suitable for DL systems, so we adopt their definition
        mutant_predictions = np.argmax(mutant_predictions, axis=1)
        mask = (self._original_predictions == self._test_outputs) & (mutant_predictions != self._test_outputs)
        return len(np.unique(self._test_outputs[mask]))

    def get_mutation_score(self):
        return float(self._killed_classes_sum) / (self._total_mutants * self._num_classes)

    def get_mutation_testing_time(self):
        return self._mutation_testing_time


class VanillaMutationTester(MutationTester):
    def __init__(self, model, test_inputs, test_outputs):
        super().__init__(model, test_inputs, test_outputs)

    def consume(self, mutation):
        print('Testing mutation %s...' % mutation.get_uid())
        start_time = time()
        mutant = mutation.get_mutant()
        self._killed_classes_sum += self._killed_classes(mutant.predict(self._test_inputs, verbose=0))
        self._total_mutants += 1
        end_time = time()
        self._mutation_testing_time += end_time - start_time


class FourierMutationTester(MutationTester):
    def __init__(self,
                 model,
                 test_inputs,
                 test_outputs,
                 basedir,
                 samples_per_class=10,
                 reduction_constraint=(0.3, 0.7),
                 threshold_search_range=(0., 1.)):
        super().__init__(model, test_inputs, test_outputs)
        self._fft_list = []
        self._id_list = []
        self._red_lo = reduction_constraint[0]
        self._red_hi = reduction_constraint[1]
        self._th_lo = threshold_search_range[0]
        self._th_hi = threshold_search_range[1]
        start_time = time()
        d = {i: [] for i in range(self._num_classes)}
        n = len(test_inputs)
        for i in range(n):
            c = test_outputs[i]
            if len(d[c]) < samples_per_class:
                d[c].append(test_inputs[i])
        samples = []
        for i in range(self._num_classes):
            samples.extend(d[i])
        self._samples = np.array(samples)
        end_time = time()
        self._mutation_testing_time += end_time - start_time  # measuring data preparation time
        self._clusters = None
        self._killed_classes_sum = 0
        self._threshold = None
        self._bin_search_iters = None
        self._basedir = basedir
        s_sz = len(self._samples)
        self._sample_split = s_sz / float(n)
        print('Selected samples: %d (%.2f%% of the test dataset)' % (s_sz, 100 * self._sample_split))

    def consume(self, mutation):
        start_time = time()
        mutant = mutation.get_mutant()
        # mutant_sample_outputs = mutant(self._samples).numpy()
        mutant_sample_outputs = mutant.predict(self._samples, verbose=0)
        mutant_sample_outputs[np.isnan(mutant_sample_outputs) | np.isinf(mutant_sample_outputs)] = 0  # sanitize
        mutant_output_ffts = np.abs(fft(mutant_sample_outputs, axis=0))
        mutant_output_ffts = mutant_output_ffts[:int(mutant_output_ffts.shape[0] / 2 + 1), :]
        mutant_output_ffts *= 2
        mutant_output_ffts[0, :] /= 2
        self._fft_list.append(mutant_output_ffts)
        mutation_uid = mutation.get_uid()
        self._id_list.append(mutation_uid)
        self._total_mutants += 1
        end_time = time()
        self._mutation_testing_time += end_time - start_time

    def load_mutant(self, uid):
        with open('%s/%s/arch.json' % (self._basedir, uid), 'rb') as arch_file:
            with open('%s/%s/weights.h5' % (self._basedir, uid), 'rb') as weights_file:
                start_time = time()
                mutant = model_from_json(arch_file.read().decode('utf-8'))
                mutant.set_weights(pickle.load(weights_file))
                end_time = time()
                self._mutation_testing_time -= end_time - start_time
                return mutant

    def test_representatives(self):
        start_time = time()
        n = len(self._fft_list)
        print('Clustering %d mutants...' % n)
        nodes = []
        weights = []
        for i in range(n):
            a = self._fft_list[i]
            for j in range(i + 1, len(self._fft_list)):
                b = self._fft_list[j]
                min_dist = np.max(np.sqrt(np.sum(np.square(a - b), axis=0)))
                nodes.append(i)
                nodes.append(j)
                weights.append(np.exp(-min_dist))
        clusters = None
        self._bin_search_iters = 0
        while True:
            self._bin_search_iters += 1
            th_mid = self._th_lo + (self._th_hi - self._th_lo) / 2.
            if th_mid < 1e-5 or th_mid > 0.99999:  # failed
                self._bin_search_iters = -1
                break
            clusters = do_clustering(nodes, weights, th_mid)
            num_clusters = len(clusters)
            red = (n - num_clusters) / float(n)
            if red < self._red_lo:
                self._th_hi = th_mid
            elif red > self._red_hi:
                self._th_lo = th_mid
            else:
                self._threshold = th_mid
                break
        if self._bin_search_iters > 0:
            print('It took %d tries to find threshold' % self._bin_search_iters)
            self._clusters = clusters
            print('%d mutant cluster(s) are created.' % len(clusters))
            print('Testing...')
            for cluster in clusters:
                representative_mutant = self.load_mutant(self._id_list[cluster[0]])
                mutant_predictions = representative_mutant.predict(self._test_inputs, verbose=0)
                self._killed_classes_sum += self._killed_classes(mutant_predictions) * len(cluster)
            end_time = time()
            self._mutation_testing_time += end_time - start_time
            return True
        end_time = time()
        self._mutation_testing_time += end_time - start_time
        return False

    def get_num_clusters(self):
        return len(self._clusters)

    def get_sample_split(self):
        return self._sample_split

    def get_sample_size(self):
        return len(self._samples)

    def get_num_mutants(self):
        return len(self._fft_list)

    def get_threshold(self):
        return self._threshold

    def get_bin_search_tries(self):
        return self._bin_search_iters
