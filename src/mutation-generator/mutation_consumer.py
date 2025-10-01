import json
import os
import pickle
import tarfile
from io import BytesIO


class MutationConsumer:
    def consume(self, mutation):
        pass


class ArchivingMutationConsumer(MutationConsumer):
    def __init__(self, mutants_archive_filename='mutants.tar.gz'):
        if os.path.isfile(mutants_archive_filename):
            os.remove(mutants_archive_filename)
        self._archive = tarfile.open(mutants_archive_filename, 'w:gz')
        self._mutant_count = 0

    def consume(self, mutation):
        mutant_arch_filename = mutation.get_uid() + '.arch.json'
        mutant_weights_filename = mutation.get_uid() + '.h5'
        # writing mutation info
        md = dict()
        md['uid'] = mutation.get_uid()
        md['mutant_arch_filename'] = mutant_arch_filename
        md['mutant_weights_filename'] = mutant_weights_filename
        mutation_info = json.dumps(md).encode('utf-8')
        entry = tarfile.TarInfo(name=mutation.get_uid() + '.info.json')
        entry.size = len(mutation_info)
        bio = BytesIO(mutation_info)
        self._archive.addfile(entry, bio)
        # saving model
        mutant = mutation.get_mutant()
        bio = BytesIO()
        bio.write(mutant.to_json().encode('utf-8'))
        bio.seek(0)
        entry = tarfile.TarInfo(name=mutant_arch_filename)
        entry.size = len(bio.getvalue())
        self._archive.addfile(entry, bio)
        bio = BytesIO()
        pickle.dump(mutant.get_weights(), bio)
        bio.seek(0)
        entry = tarfile.TarInfo(name=mutant_weights_filename)
        entry.size = len(bio.getvalue())
        self._archive.addfile(entry, bio)
        self._mutant_count += 1

    def close(self):
        self._archive.close()

    def get_mutant_count(self):
        return self._mutant_count
