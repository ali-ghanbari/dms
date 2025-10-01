from time import time
import gc

import numpy as np

from mutation_tester import MutationTester


class RSSMutationTester(MutationTester):
    def __init__(self, model, test_inputs, test_outputs, samples_per_class=1):
        super().__init__(model, *RSSMutationTester._sample(test_inputs, test_outputs, samples_per_class))

    @staticmethod
    def _sample(test_inputs, test_outputs, samples_per_class):
        np.random.seed(None)
        unique_labels = np.unique(test_outputs)
        selected_indices = []

        for label in unique_labels:
            label_indices = np.where(test_outputs == label)[0]
            if len(label_indices) < samples_per_class:
                raise ValueError('Not enough samples in class')
            chosen = np.random.choice(label_indices, size=samples_per_class, replace=False)
            selected_indices.extend(chosen)

        final_indices = np.array(selected_indices)
        np.random.shuffle(final_indices)
        return test_inputs[final_indices], test_outputs[final_indices]

    def consume(self, mutation):
        uid = mutation.get_uid()
        print('Testing %s...' % uid)
        start_time = time()
        mutant = mutation.get_mutant()
        self._killed_classes_sum += self._killed_classes(mutant.predict(self._test_inputs, verbose=0))
        self._total_mutants += 1
        end_time = time()
        self._mutation_testing_time += end_time - start_time
        del mutant
        del mutation
        if self._total_mutants % 100 == 0:
            gc.collect()
