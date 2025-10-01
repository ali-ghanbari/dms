import json
import pickle
import tarfile
import os

from keras.models import model_from_json

from mutation import Mutation


class MutationSource:
    def get_mutations(self, consumers):
        pass


class HistoryMutationSource(MutationSource):
    def __init__(self, basedir, mutants_archive_filename='mutants.tar.gz'):
        self._basedir = basedir
        self._mutants_archive_filename = mutants_archive_filename

    def get_mutations(self, consumers):
        with tarfile.open(self._mutants_archive_filename, 'r:gz') as ar:
            filenames = [filename for filename in ar.getnames() if filename.endswith('.info.json')]
            for filename in filenames:
                md = json.loads(ar.extractfile(ar.getmember(filename)).read().decode('utf-8'))
                uid = md['uid']
                if not os.path.isdir('%s/%s' % (self._basedir, uid)):
                    os.makedirs('%s/%s' % (self._basedir, uid))
                mutant_arch_filename = md['mutant_arch_filename']
                arch = ar.extractfile(ar.getmember(mutant_arch_filename)).read()
                if not os.path.isfile('%s/%s/arch.json' % (self._basedir, uid)):
                    with open('%s/%s/arch.json' % (self._basedir, uid), 'wb') as output_file:
                        output_file.write(arch)
                mutant = model_from_json(arch.decode('utf-8'))
                mutant_weights_filename = md['mutant_weights_filename']
                weights = pickle.load(ar.extractfile(ar.getmember(mutant_weights_filename)))
                mutant.set_weights(weights)
                if not os.path.isfile('%s/%s/weights.h5' % (self._basedir, uid)):
                    with open('%s/%s/weights.h5' % (self._basedir, uid), 'wb') as output_file:
                        pickle.dump(weights, output_file)
                mutation = Mutation(md['uid'], mutant)
                for consumer in consumers:
                    consumer.consume(mutation)
                
