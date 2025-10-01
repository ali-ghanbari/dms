from time import time
import gc

import numpy as np

from mutation_tester import MutationTester


class BSSMutationTester(MutationTester):
    def __init__(self, model, test_inputs, test_outputs, bss_threshold=10):
        super().__init__(model, test_inputs, test_outputs)
        print('Calculating boundary samples...')
        start_time = time()
        # test_outputs is assumed not to be in one-hot encoding -- np.argmax has already been applied
        correct_indices = np.where(self._original_model_outputs == test_outputs)[0]
        correct_predictions = self._original_model_predictions[correct_indices]
        self._original_model_predictions = correct_predictions
        bss_indices = []
        counts = [0] * self._num_classes
        for i in range(len(correct_indices)):
            class1 = np.argmax(correct_predictions[i])
            t = correct_predictions[i][class1]
            correct_predictions[i][class1] = 0
            class2 = np.argmax(correct_predictions[i])
            correct_predictions[i][class1] = t
            if correct_predictions[i][class1] / correct_predictions[i][class2] < bss_threshold:
                bss_indices.append(correct_indices[i])
                counts[class1] += 1
        self.__failed = 0 in counts
        bss_indices = np.array(bss_indices)
        self._test_inputs = test_inputs[bss_indices]
        self._test_outputs = test_outputs[bss_indices]
        self._original_model_outputs = self._original_model_outputs[bss_indices]
        end_time = time()
        self._mutation_testing_time += end_time - start_time

    def consume(self, mutation):
        uid = mutation.get_uid()
        #if self.__failed:
        #    print('Skipping %s...' % uid)
        #else:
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

    def get_mutation_score(self):
        return super().get_mutation_score()

    def is_failed(self):
        return self.__failed
