import numpy as np
import time
import random
import hashlib


def model_accuracy(model, test_inputs, test_outputs):
    model_predictions = np.argmax(model.predict(test_inputs, verbose=0), axis=1)
    correct = np.sum(test_outputs == model_predictions)
    return float(correct) / len(test_inputs)


class MutationUIDGenerator:
    def __init__(self):
        self.generated_uids = set()

    def generate(self):
        while True:
            current_time = time.time_ns()
            random_number = random.randint(0, 999999)
            unique_string = f"{current_time}{random_number}"
            unique_number = int(hashlib.sha256(unique_string.encode()).hexdigest(), 16)
            if unique_number not in self.generated_uids:
                self.generated_uids.add(unique_number)
                return unique_number
