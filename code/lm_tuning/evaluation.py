from functools import partial

import dspy
from dspy.evaluate import Evaluate 

import constants as consts
from metrics import (
    json_valid, json_metric_wrapper, consistency_metric_wrapper, key_values_equivalent,
    valid_key_names, contains_all_keys_required, valid_event_type, contains_expected_error_msg,
    consistent_event_type_value, consistent_area_value, consistent_date_value
)
from data_utils import load_examples


class GroundTruthEvaluation:

    def __init__(self, equivalency_threshold=0.8):
        self._eq_threshold = equivalency_threshold
        self._data_set = load_examples()
        self.evaluator = Evaluate(devset=self.data_set, num_threads=1, display_progress=True)
    
    @property
    def equivalency_threshold(self):
        return self._eq_threshold
    
    @equivalency_threshold.setter
    def equivalency_threshold(self, threshold : float):
        """
        The minimum similarity required for two string values to be considered equivalent (a float between 0 and 1).
        Primarily intended for evaluation of consts.ApiKeyNames.EVENT_TYPE and consts.ApiKeyNames.AREA between the
        ground truth data set and generated answers.
        """
        print(f"Changing equivalency threshold from {self._eq_threshold} to {threshold}.")
        self._eq_threshold = threshold
    
    @property
    def data_set(self):
        return self._data_set
    
    @data_set.setter
    def data_set(self, data):
        self._data_set = data

    @property
    def all_metrics(self):
        return [
                json_valid, 
                partial(json_metric_wrapper, metric=valid_key_names),
                partial(json_metric_wrapper, metric=contains_all_keys_required),
                partial(json_metric_wrapper, metric=valid_event_type),
                partial(json_metric_wrapper, metric=contains_expected_error_msg),
                partial(key_values_equivalent, key=consts.ApiKeyNames.AREA, threshold=self.equivalency_threshold),
                partial(key_values_equivalent, key=consts.ApiKeyNames.EVENT_TYPE, threshold=self.equivalency_threshold),
                ]

    def _evaluate(self, module, metric_func, nthreads, **kwargs):
        """
        Each value returned will be a tuple; example unpacking:

            prct_correct, all_outputs, all_scores = evaluator(...)
        
        """
        return self.evaluator(module, metric=metric_func, num_threads=nthreads, return_all_scores=True, return_outputs=True, **kwargs)
        #return ("stub",'stub','stub')

    def run(self, module, metric_funcs, nthreads=1, **kwargs):
        if not isinstance(metric_funcs, list):
            metric_funcs = [ metric_funcs ]
        for metric in metric_funcs:
            yield self._evaluate(module, metric_func=metric, nthreads=nthreads, **kwargs)

    def __call__(self, module, **kwargs): # Convenience
        """
        Returns a generator for running all metrics with the current equivalency_threshold.
        """
        return self.run(module, metric_funcs=self.all_metrics, **kwargs)


def demo():
    from demo import configure_lm, query_to_json
    configure_lm()
    test_module = dspy.ChainOfThought(query_to_json)

    evaluation = GroundTruthEvaluation(equivalency_threshold=0.7)
    evaluation.equivalency_threshold = 0.6
    for overall_score, results, scores in evaluation(test_module, nthreads=1, devset=load_examples()[:1]):
        print(overall_score, results, scores)


if __name__ == '__main__':
    demo()