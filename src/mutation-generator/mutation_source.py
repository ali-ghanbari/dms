import keras.backend
from keras.layers import Dense, Conv2D, LSTM
from keras.models import model_from_json, load_model
from keras import Sequential, Model
from tqdm import tqdm

from cnn_operator import cnn_operator
from commons import model_accuracy, MutationUIDGenerator
from lstm_operator import lstm_operator
from mutation import Mutation

import gc
import json
import pickle
import tarfile


class MutationSource:
    def get_mutations(self, consumers):
        pass


class HistoryMutationSource(MutationSource):
    def __init__(self, mutants_archive_filename='mutants.tar.gz'):
        self._mutants_archive_filename = mutants_archive_filename

    def get_mutations(self, consumers):
        with tarfile.open(self._mutants_archive_filename, 'r:gz') as ar:
            filenames = [filename for filename in ar.getnames() if filename.endswith('.info.json')]
            for filename in filenames:
                md = json.loads(ar.extractfile(ar.getmember(filename)).read().decode('utf-8'))
                mutant_arch_filename = md['mutant_arch_filename']
                mutant = model_from_json(ar.extractfile(ar.getmember(mutant_arch_filename)).read().decode('utf-8'))
                mutant_weights_filename = md['mutant_weights_filename']
                mutant.set_weights(pickle.load(ar.extractfile(ar.getmember(mutant_weights_filename))))
                mutation = Mutation(md['uid'], mutant)
                for consumer in consumers:
                    consumer.consume(mutation)


class MutationGenerator(MutationSource):
    def __init__(self, model_filename, is_lstm, test_inputs, test_outputs, threshold=0.9):
        model = load_model(model_filename)
        if not isinstance(model, Sequential) and not isinstance(model, Model):
            raise ValueError('An instance of Sequential or Model is expected')
        self._model = model
        self._model_filename = model_filename
        self._is_lstm = is_lstm
        self._acc_threshold = threshold * model_accuracy(model, test_inputs, test_outputs)
        self._test_inputs = test_inputs
        self._test_outputs = test_outputs
        self._consumers = []
        self._mutants_count = 0

    def get_mutations(self, consumers):
        if not consumers:
            self._consumers = []
        else:
            self._consumers = consumers
        self._apply_mutators()

    def _submit_mutation(self, uid, model):
        mutation = Mutation(uid, model)
        for consumer in self._consumers:
            consumer.consume(mutation)

    def _reload_mode(self):
        del self._model
        keras.backend.clear_session()
        gc.collect()
        self._model = load_model(self._model_filename)

    def _get_neuron_count(self):
        neuron_count = 0
        for layer in self._model.layers:
            if isinstance(layer, Dense) or isinstance(layer, Conv2D) or isinstance(layer, LSTM):
                neuron_count += layer.get_weights()[0].shape[-1]
        return neuron_count

    def _apply_mutators(self):
        neuron_count = self._get_neuron_count()
        progress_bar = tqdm(total=neuron_count, position=0, leave=True, desc="Generating Mutants")
        generator = MutationUIDGenerator()
        while self._mutants_count < neuron_count:
            for op in range(0, 5):
                if self._is_lstm:
                    mutated_model = lstm_operator(self._model, op, 0.01, 0.5)
                else:
                    mutated_model = cnn_operator(self._model, op, 0.01, 0.5)
                mutated_model_accuracy = model_accuracy(mutated_model, self._test_inputs, self._test_outputs)
                if mutated_model_accuracy >= self._acc_threshold:
                    self._submit_mutation(str(generator.generate()), mutated_model)
                    self._mutants_count += 1
                    progress_bar.update(1)
                self._reload_mode()
