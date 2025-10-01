class Mutation:
    def __init__(self, uid, mutant):
        self._uid = uid
        self._mutant = mutant

    def get_uid(self):
        return self._uid

    def get_mutant(self):
        return self._mutant
