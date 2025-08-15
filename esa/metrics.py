from abc import ABC, abstractmethod
import json
from rapidfuzz.fuzz import ratio as fuzz_ratio

import esa.constants as consts
import esa.parsing as parsing
from esa.verifiers import date_verifier_relaxed

# TODO document :  (consistency_metric_wrapper) consistent_event_type_value, consistent_area_value <-- for evaluation with ground truth, just run key_values_equivalent. These can be used for expanding/checking the ground truth, or for evaluation without ground truth e.g. improving solution.
# TODO date match : if not fall back to LM. i.e. try deterministic match before using LM verification on date


def load_json(pred_json_str: str):
    """
    Input: a string possibly containing a json (sub)string.
    Output: a tuple (True/False, a json object / None)
    """
    valid = True
    json_obj = None
    json_str = parsing.extract_json(pred_json_str)
    if json_str is not None:
        try:
            json_obj = json.loads(json_str)
        except json.JSONDecodeError:
            valid = False
    else:
        valid = False
    return (valid, json_obj)


def json_valid(example, prediction, trace=None) -> bool:
    """
    Returns whether prediction.json_mapping can be loaded as json.
    Wrapper for load_json that can be used with dspy.Evaluate.
    """
    return load_json(prediction.json_mapping)[0]  # Discard the obj, return the bool


def valid_key_names(loaded_json) -> bool:
    """
    Input:  json object loaded via e.g. json.loads.
    Output: True if all key names (case-sensitive) are in consts.ApiKeyNames.
            False otherwise.
    Assumes json is valid.
    """
    all_valid = all([k in consts.ALL_API_KEY_NAMES for k in loaded_json.keys()])
    return all_valid


def contains_all_keys_required(loaded_json) -> bool:
    """
    Input:  json object loaded via e.g. json.loads.
    Output: True if all consts.ApiKeyNames key names (case-sensitive) are in the input loaded json.
            False otherwise.
    Assumes json is valid.
    """
    return all([k in loaded_json.keys() for k in consts.API_KEYS_REQUIRED])


def valid_event_type(loaded_json) -> bool:
    """
    Input:  json object loaded via e.g. json.loads.
    Output: True if event_type value (case-sensitive) is in constants. or empty ("").
            False otherwise.
    Assumes json is valid.
    """
    if consts.ApiKeyNames.EVENT_TYPE not in loaded_json.keys():
        return False
    event_type_value = loaded_json[consts.ApiKeyNames.EVENT_TYPE]
    return event_type_value in consts.ALL_EVENT_TYPES or event_type_value == ""


def contains_error_msg(pred_loaded_json) -> bool:
    return (
        consts.ApiKeyNames.ERROR in pred_loaded_json.keys()
        and pred_loaded_json[consts.ApiKeyNames.ERROR] != ""
    )


def contains_expected_error_msg(pred_loaded_json) -> bool:
    for k in consts.API_KEYS_REQUIRED:
        if k in pred_loaded_json.keys():
            if pred_loaded_json[k] == "" and not contains_error_msg(pred_loaded_json):
                return False
    return True


def consistent_area_value(user_query: str, pred_loaded_json) -> bool:
    """
    Input: original user query string, prediction as loaded json from json.loads
    Output: whether the user query string contains the predicted value (case-insensitive)

    Can be used with or without ground truth, whereas key_values_equivalent is intended for use with ground truth.

    Notes:
    This implementation simply uses the in operator and does not handle e.g. nested data structures.
    Using another LM call, fuzzing, etc. would improve the implementation.
    See also key_values_equivalent for evaluation with known answers.

    """
    # TODO in future, re-check whether the user query contains an area that was not captured and return False if so
    if consts.ApiKeyNames.AREA not in pred_loaded_json.keys():
        return False
    area_value = pred_loaded_json[consts.ApiKeyNames.AREA]
    if area_value == "":
        return True  # TODO if the query contains an area, this would not be consistent
    elif isinstance(area_value, str):
        return area_value.upper() in user_query.upper()
    return False


def consistent_event_type_value(user_query: str, pred_loaded_json) -> bool:
    """
    Input: original user query string, and prediction as loaded json from json.loads
    Output: True if a variant of the prediction's event_type value is contained in the input user query.
            False if not or if the event_type key is not in pred_loaded_json.

    Notes:
    This implementation is very simplistic. Using another LM call, fuzzing, more synonyms, etc.
    would improve the implementation. See also key_values_equivalent for evaluation with known answers.

    Can be used with or without ground truth, whereas key_values_equivalent is intended for use with ground truth.
    """
    if str(consts.ApiKeyNames.EVENT_TYPE) not in pred_loaded_json.keys():
        return False
    uquery = user_query.lower()
    event_type_value = pred_loaded_json[str(consts.ApiKeyNames.EVENT_TYPE)]
    if event_type_value == "burn_scars":
        return any(e in uquery for e in ["burn", "fire"])
    if event_type_value == "crops":
        return "crop" in uquery
    return event_type_value in uquery  # includes "flood"


def consistent_date_value(example, prediction, trace=None) -> bool:
    """
    Input: original user query string, prediction as loaded json from json.loads
    Output: whether the predicted date is consistent with the user query
    """
    content = parsing.extract_json(
        prediction.json_mapping
    )  # parsing.truncate_json_mapping(prediction)
    consistency_result = date_verifier_relaxed(
        user_query=example.user_query, response=content
    )
    result_as_bool = parsing.string_is_true(
        parsing.truncate(consistency_result.consistent)
    )
    if not result_as_bool:  # TODO find a better way to surface rationale
        print(f"user query: {example.user_query}")
        print(f"original response:{prediction}")
        print(f"truncated (consistency-checked) response: {content}")
        print(f"consistency result: {consistency_result}")
    return result_as_bool


def key_values_equivalent(
    example, prediction, trace=None, threshold: float = 0.8, key: str = None
) -> bool:
    """
    Input:
            key ; one of consts.ApiKeyNames e.g. consts.ApiKeyNames.EVENT_TYPE, consts.ApiKeyNames.AREA
            threshold ; The minimum similarity required for equivalence, expressed as a float between 0 and 1.

    Output: True if the similarity between the example and prediction with respect to the key is >= threshold.
            For example, if the threshold is 1.0 (ie 100%), only a (case-insensitive) string match suffices for equivalence.

            True also if key is not included in the example nor in the prediction json.

            False otherwise, including if the prediction json is invalid (cannot be loaded as json).

    Assumptions:
            * Key values are strings. (Not intended for use with consts.ApiKeyNames.DATE).
    """
    valid_answer, exam_loaded_json = load_json(example.json_mapping)
    assert (
        valid_answer
    ), f"valid json expected in answer set. Instead got {example.json_mapping}"
    valid_json, pred_loaded_json = load_json(prediction.json_mapping)
    if not valid_json:
        return False

    # If the key is not in either the prediction or the example, it is equivalent
    if key not in exam_loaded_json.keys() and key not in pred_loaded_json.keys():
        return True
    if key in exam_loaded_json.keys() and key in pred_loaded_json.keys():
        answer = exam_loaded_json[key]
        guess = pred_loaded_json[key]
        assert isinstance(
            answer, str
        ), f"Evaluation '{key}' answer is {type(answer)}, not str. answer={answer}"
        if not isinstance(guess, str):
            return False
        if answer.lower() == guess.lower():  # short circuit fuzzing
            return True
        elif threshold == 1.0:
            return False
        return fuzz_ratio(answer, guess, score_cutoff=threshold) >= threshold
    return False


def value_matches(predicted_json, answer_json, k: str = "") -> bool:
    """
    Notes: equivalent to key_values_equivalent with threshold=1.0, except lists are handled as well as strings.
    """
    assert k != "", "called without key k"
    assert k in answer_json.keys(), f"called with key k={k} not in answer"
    if k not in predicted_json.keys():
        return False
    if isinstance(predicted_json[k], str) and isinstance(answer_json[k], str):
        return predicted_json[k].lower() == answer_json[k].lower()
    elif isinstance(predicted_json[k], list) and isinstance(answer_json[k], list):
        return set(predicted_json[k]) == set(answer_json[k])
    elif isinstance(predicted_json[k], list):  # answer is not a list
        if len(predicted_json[k]) == 1:
            if isinstance(predicted_json[k][0], str):
                return predicted_json[k][0] == answer_json[k]
            else:
                return False  # Quit early handling nested lists
        else:
            return False  # Quit early handling longer or empty lists
    elif isinstance(answer_json[k], list):
        return False  # The answer is a list but the prediction is not...
    else:
        return False  # TODO review coverage


def values_match(predicted_json, answer_json, keys=[]) -> bool:
    """
    Input: ... keys should not be empty. The default is for compatibility.
    Output: True if ALL the (case insensitive) values match between source_json and target_json for the given keys.
            False otherwise.

    Notes: equivalent to key_values_equivalent with threshold=1.0, except lists are handled as well as strings.
    """
    results = []
    for k in keys:
        results.append(value_matches(predicted_json, answer_json, k))
    return all(results)


def date_values_captured(predicted_json, answer_json) -> bool:
    """
    TODO: Relaxed deterministic version of values_match for processing dates individually or as lists.
    """
    # from prediction and answer, extract day, month, year
    # if either is a list, extract start and end day, month, year...
    # Replace the following with comparisons of above
    raise NotImplementedError


def syntactic_score(pred_json) -> tuple[int, int]:
    """
    Input: valid json from json.loads
    Output: (sum, max) The sum of all passing syntax checks and the number of checks as a tuple.
    """
    all_checks = [
        valid_key_names(pred_json),
        contains_all_keys_required(pred_json),
        valid_event_type(pred_json),
        contains_expected_error_msg(pred_json),
    ]
    return (sum(all_checks), len(all_checks))


def semantics_score(user_query, pred_json) -> tuple[int, int]:
    """
    Output: (sum, max) The sum of all passing syntax checks and the number of checks as a tuple.
    This should not be called if it's not parsable
    """
    # TODO consistent_date_value # Not yet implemented
    passes = [
        consistent_area_value(user_query, pred_json),
        consistent_event_type_value(user_query, pred_json),
    ]

    return (sum(passes), len(passes))


def rule_based_score(user_query, prediction):
    """
    Output: (0, 1, None) if prediction.json_mapping is not valid json.
            (<sum of passing checks>, <total number of checks>, <valid json object>) otherwise.
    Assumes: user_query and json_mapping are members of prediction.

    Note: Does not require labeled data or answers.
    """
    json_valid, pred_json = load_json(prediction.json_mapping)
    if not json_valid:
        return (0, 1, None)

    syntax_points, syntax_max = syntactic_score(pred_json)

    semantics_points, semantics_max = semantics_score(user_query, pred_json)

    return ((syntax_points + semantics_points), (syntax_max + semantics_max), pred_json)


def instructions_followed(example, prediction, trace=None):
    n_passing_checks, total_checks, pred_json = rule_based_score(
        example.user_query, prediction
    )
    return n_passing_checks > 0


def answer_match(example, prediction, trace=None) -> bool:
    """
    Output: True if example.json_mapping and prediction.json_mapping match.
            False otherwise.
    """
    user_query = example.user_query
    n_passing_checks, total_checks, pred_json = rule_based_score(user_query, prediction)
    if n_passing_checks <= 0:
        return False  # Can't analyze the json

    answer = json.loads(example.json_mapping)
    if pred_json == answer:
        return True

    # Do more detailed check
    if valid_key_names(pred_json) and contains_all_keys_required(pred_json):
        return values_match(pred_json, answer, consts.API_KEYS_REQUIRED)

    return False


def truncated_answer_match(example, prediction, trace=None) -> bool:
    from copy import deepcopy, copy

    # truncate prediction
    pred = copy(prediction)
    # TODO replace with import parsing; parsing.truncate_json_mapping
    pred.json_mapping = prediction.json_mapping.splitlines()[0]
    return answer_match(example, pred, trace=trace)


def json_metric_wrapper(example, prediction, trace=None, metric=None) -> bool:
    """
    Wrapper for metrics that require valid loaded json.
    Examples include: valid_key_names, contains_all_keys_required, valid_event_type, contains_expected_error_msg
    """
    assert (
        metric is not None
    ), "This method should be used with a specific metric. The default None is for dspy compatibility."
    valid, jsonobj = load_json(prediction.json_mapping)
    if not valid:
        return False
    return metric(jsonobj)


def metric_wrapper(example, prediction, trace=None, metric=None) -> bool:
    """
    Wrapper for metrics that require valid loaded json of the prediction and the answer.
    Examples include: value_matches
    """
    assert (
        metric is not None
    ), "This method should be used with a specific metric. The default None is for dspy compatibility."
    valid_answer, exam_loaded_json = load_json(example.json_mapping)
    assert (
        valid_answer
    ), f"valid json expected in answer set. Instead got {example.json_mapping}"
    valid, pred_loaded_json = load_json(prediction.json_mapping)
    if not valid:
        return False
    return metric(pred_loaded_json, exam_loaded_json)


def consistency_metric_wrapper(example, prediction, trace=None, metric=None) -> bool:
    """
    Wrapper for metrics that require the user query as well as valid loaded json.
    Examples include: consistent_event_type, consistent_area_value
    """
    assert (
        metric is not None
    ), "This method should be used with a specific metric. The default None is for dspy compatibility."
    valid, jsonobj = load_json(prediction.json_mapping)
    if not valid:
        return False
    return metric(example.user_query, jsonobj)


if __name__ == "__main__":
    from data_utils import load_hf_dataset

    examples = load_hf_dataset(split="train")
    all_answers_match = [answer_match(e, e) for e in examples]
    print(
        f"All answers match: {all(all_answers_match)}"
    )  # if False, something is very wrong...

# [
# json_valid,
# partial(json_metric_wrapper, metric=valid_key_names),
# partial(json_metric_wrapper, metric=contains_all_keys_required),
# partial(json_metric_wrapper, metric=valid_event_type),
# partial(json_metric_wrapper, metric=contains_expected_error_msg),
# partial(key_values_equivalent, key=consts.ApiKeyNames.AREA, threshold=self.equivalency_threshold),
# partial(key_values_equivalent, key=consts.ApiKeyNames.EVENT_TYPE, threshold=self.equivalency_threshold),
# partial(metric_wrapper, metric=partial(values_match, k=consts.ApiKeyNames.DATE)),
# # Checks for consistency with user query are redundant iff (1) equivalency checks above pass and (2) we trust the ground truth answers.
# partial(consistency_metric_wrapper, metric=consistent_area_value),
# partial(consistency_metric_wrapper, metric=consistent_event_type_value),
# consistent_date_value,
# ]

# TODO finish bundling metrics with name, description, and potentially the latest or all previous results


class Metric(ABC):
    name = "abstract_metric"
    desc = "Abstract Base Class for all Metrics"

    @abstractmethod
    def metric(self):
        return None


class DateConsistency(Metric):
    name = "date_consistency"
    desc = "Measures whether a generated date (response) is semantically consistent with a given user query."
    metric = consistent_date_value

    @property
    def metric(self):
        return consistent_date_value
