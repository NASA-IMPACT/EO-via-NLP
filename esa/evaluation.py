from dataclasses import dataclass
from datetime import datetime
from functools import partial
from warnings import warn

import dspy
from dspy.evaluate import Evaluate

import esa.constants as consts
from esa.utils import write_dicts_to_csv
from esa.modules import ModuleUsageSummary, ModuleWithMetadata
from esa.metrics import (
    json_valid,
    metric_wrapper,
    json_metric_wrapper,
    consistency_metric_wrapper,
    key_values_equivalent,
    valid_key_names,
    contains_all_keys_required,
    valid_event_type,
    contains_expected_error_msg,
    value_matches,
    consistent_event_type_value,
    consistent_area_value,
    consistent_date_value,
)
from esa.data_utils import load_examples, load_hf_dataset


class Result:

    def __init__(self) -> None:
        self.program: ModuleWithMetadata = None

        self.usage_summary: ModuleUsageSummary = None

        """
        Dictionary of { metric name : overall score }
        """
        self.scores: dict = {}

        """
        Write-once dictionary of per metric and aggregate statistics.
        """
        self.summary: dict = {}

    def summarize(self):
        if not self.summary:
            self.summary["performance_avg"] = round(
                sum(self.scores.values()) / len(self.scores), 2
            )
            self.summary["token_budget_usg_avg"] = round(
                self.usage_summary.avg_token_budget_usg, 2
            )
            self.summary["num_models"] = self.usage_summary.num_models
            self.summary["history_length_total"] = self.usage_summary.sum_history_length
            self.summary |= self.scores
            self.summary["tokens_per_request_avg"] = round(
                (
                    self.usage_summary.total_tokens_in
                    + self.usage_summary.total_tokens_out
                )
                / self.usage_summary.sum_history_length,
                2,
            )
            self.summary["module_desc"] = f'"""{self.program.description}"""'
            self.summary["timestamp"] = datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
        return self.summary


class GroundTruthEvaluation:

    def __init__(self, equivalency_threshold=0.8):
        self._eq_threshold = equivalency_threshold
        self._data_set = load_hf_dataset(split="train")
        self.evaluator = Evaluate(
            devset=self.data_set, num_threads=1, display_progress=True
        )

    @property
    def equivalency_threshold(self):
        return self._eq_threshold

    @equivalency_threshold.setter
    def equivalency_threshold(self, threshold: float):
        """
        The minimum similarity required for two string values to be considered equivalent (a float between 0 and 1).
        Primarily intended for evaluation of consts.ApiKeyNames.EVENT_TYPE and consts.ApiKeyNames.AREA between the
        ground truth data set and generated answers.
        """
        print(
            f"Changing equivalency threshold from {self._eq_threshold} to {threshold}."
        )
        self._eq_threshold = threshold

    @property
    def data_set(self):
        return self._data_set

    @data_set.setter
    def data_set(self, data):
        self._data_set = data

    @property
    def all_metrics(self):
        return {
            "valid_json": json_valid,
            "key_names_all_valid": partial(json_metric_wrapper, metric=valid_key_names),
            "keys_required_present": partial(
                json_metric_wrapper, metric=contains_all_keys_required
            ),
            "valid_event_type": partial(json_metric_wrapper, metric=valid_event_type),
            "contains_expected_error_msg": partial(
                json_metric_wrapper, metric=contains_expected_error_msg
            ),
            "area_equivalent": partial(
                key_values_equivalent,
                key=consts.ApiKeyNames.AREA,
                threshold=self.equivalency_threshold,
            ),
            "event_type_equivalent": partial(
                key_values_equivalent,
                key=consts.ApiKeyNames.EVENT_TYPE,
                threshold=self.equivalency_threshold,
            ),
            "date_equivalent": partial(
                metric_wrapper,
                metric=partial(value_matches, k=str(consts.ApiKeyNames.DATE)),
            ),
            # Checks for consistency with user query are redundant iff (1) equivalency checks above pass and (2) we trust the ground truth answers.
            "consistent_area": partial(
                consistency_metric_wrapper, metric=consistent_area_value
            ),
            "consistent_event_type": partial(
                consistency_metric_wrapper, metric=consistent_event_type_value
            ),
            "consistent_date": consistent_date_value,
        }

    def _evaluate(self, module, metric_func, nthreads, **kwargs):
        """
        Each value returned will be a tuple; example unpacking:

            prct_correct, all_outputs, all_scores = evaluator(...)

        """
        return self.evaluator(
            module,
            devset=self.data_set,
            metric=metric_func,
            num_threads=nthreads,
            return_all_scores=True,
            return_outputs=True,
            **kwargs,
        )

    def run(self, module, metric_funcs, nthreads=1, **kwargs):
        all_results = {}
        for k, v in metric_funcs.items():
            print(f"Running: {k}")
            all_results[k] = self._evaluate(
                module, metric_func=v, nthreads=nthreads, **kwargs
            )
        return all_results

    def __call__(self, module, **kwargs):  # Convenience
        """
        Returns a generator for running all metrics with the current equivalency_threshold.
        """
        return self.run(module, metric_funcs=self.all_metrics, **kwargs)


def evaluate(
    programs: list[ModuleWithMetadata],
    evaluator: GroundTruthEvaluation,
    metrics: dict,
    nthreads=1,
):
    """
    Expects: fully configured programs (modules with initialized models), evaluator, and verifier model.

    WARNING: Assumes all programs have been initialized with model instances separate from one another and from any models used in metrics.
    """
    # Efficiency optimization is left for post-POC.
    all_results = []
    for program in programs:
        result = Result()
        result.program = program
        per_metric_results = evaluator.run(program, metrics, nthreads=nthreads)
        # Retain just the overall score per metric.
        #   In future, more data can be retained.
        for m in per_metric_results:
            result.scores[m] = per_metric_results[m][0]
        result.usage_summary = program.get_token_usage_summary()
        max_model_calls = len(evaluator.data_set) * result.usage_summary.num_models
        if result.usage_summary.sum_history_length > max_model_calls:
            warn(
                f"Results may be invalid! Program history length ({result.usage_summary.sum_history_length}) exceeds maximum expected number of model calls ({max_model_calls})."
                "Make sure indpendent model instances are initialized for each program and for evaluation (verification)."
            )
        all_results += [result]
    return all_results


def save_results(results: list[Result], filename):
    result_dicts = [r.summarize() for r in results]
    write_dicts_to_csv(result_dicts, filename)


def demo():
    from demo import configure_lm, query_to_json

    configure_lm()
    test_module = dspy.ChainOfThought(query_to_json)

    evaluation = GroundTruthEvaluation(equivalency_threshold=0.7)
    evaluation.equivalency_threshold = 0.6
    evaluation.data_set = load_hf_dataset(split="train")[:1]
    results = evaluation(test_module, nthreads=1)
    # for overall_score, results, scores in evaluation(test_module, nthreads=1):
    #     print(overall_score, results, scores)
    print(results)


if __name__ == "__main__":
    demo()
