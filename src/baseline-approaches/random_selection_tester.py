import random
from time import time
import gc

from mutation_tester import MutationTester


class RandomMutationTester(MutationTester):
    def __init__(self, model, test_inputs, test_outputs, selection_fraction):
        super().__init__(model, test_inputs, test_outputs)
        self.__mutant_ids = None
        self.__selected_mutant_ids = None
        self.__collection_mode = True
        self.__selection_fraction = selection_fraction

    def consume(self, mutation):
        uid = mutation.get_uid()
        if self.__collection_mode:
            self.__mutant_ids.add(uid)
        else:
            if uid in self.__selected_mutant_ids:
                print('Testing %s...' % uid)
                start_time = time()
                mutant = mutation.get_mutant()
                self._killed_classes_sum += self._killed_classes(mutant.predict(self._test_inputs, verbose=0))
                self._total_mutants += 1
                end_time = time()
                self._mutation_testing_time += end_time - start_time
                del mutant
                del mutation
                gc.collect()

    def do_mutation_testing(self, mutation_source):
        print('Selecting mutants...')
        self.__mutant_ids = set()
        self.__collection_mode = True
        mutation_source.get_mutations([self])
        count = round(len(self.__mutant_ids) * self.__selection_fraction)
        self.__selected_mutant_ids = set(random.sample(self.__mutant_ids, count))
        self.__collection_mode = False
        mutation_source.get_mutations([self])


