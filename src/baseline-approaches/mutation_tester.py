from time import time

import numpy as np

from mutation_consumer import MutationConsumer


class MutationTester(MutationConsumer):
    def __init__(self, model, test_inputs, test_outputs):
        print('Applying original model on test data...')
        start_time = time()
        model_predictions = model.predict(test_inputs, verbose=0)
        self._original_model_predictions = model_predictions
        self._original_model_outputs = np.argmax(model_predictions, axis=1)
        # test_outputs is assumed not to be in one-hot encoding -- np.argmax has already been applied
        self._num_classes = model_predictions.shape[-1]
        self._test_inputs = test_inputs
        self._test_outputs = test_outputs
        self._total_mutants = 0
        self._killed_mutants = 0
        self._killed_classes_sum = 0
        end_time = time()
        self._mutation_testing_time = end_time - start_time

    def _killed_classes(self, mutant_predictions):
        mutant_predictions = np.argmax(mutant_predictions, axis=1)
        mask = (self._original_model_outputs == self._test_outputs) & (mutant_predictions != self._test_outputs)
        return len(np.unique(self._test_outputs[mask]))

    def do_mutation_testing(self, mutation_source):
        mutation_source.get_mutations([self])

    def get_mutation_score(self):
        return float(self._killed_classes_sum) / (self._total_mutants * self._num_classes)

    def get_mutation_testing_time(self):
        return self._mutation_testing_time
