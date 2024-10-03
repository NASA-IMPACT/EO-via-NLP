import json 
from rapidfuzz.fuzz import ratio as fuzz_ratio

import constants as consts
import parsing
from verifiers import date_verifier_relaxed

# TODO document :  (consistency_metric_wrapper) consistent_event_type_value, consistent_area_value <-- for evaluation with ground truth, just run key_values_equivalent. These can be used for expanding/checking the ground truth, or for evaluation without ground truth e.g. improving solution.
# TODO date match : if not fall back to LM. i.e. try deterministic match before using LM verification on date
# TODO accept /n in json. perhaps operate on \n\n since that's what dspy uses.
# TODO refactor the code to define and reference each string from one location. See constants.py
JSON_API_KEYS_REQUIRED=['area', 'date', 'event_type']
JSON_API_KEY_NAMES=['area', 'date', 'event_type', 'error']
EVENT_TYPE_VALUES=['flood', 'burn_scars'] #'crops', # processing crop images is not yet supported. Queries should result in errors.


def load_json(pred_json_str : str):
    valid = True
    json_obj = None
    try: 
        json_obj = json.loads(pred_json_str)
    except json.JSONDecodeError:
        valid = False
    return (valid, json_obj)


def json_valid(example, prediction, trace=None) -> bool:
    """
    Returns whether prediction.json_mapping can be loaded as json.
    Wrapper for load_json that can be used with dspy.Evaluate.
    """
    return load_json(prediction.json_mapping)[0]


def valid_key_names(loaded_json) -> bool:
    """
    Input:  json object loaded via e.g. json.loads.
    Output: True if all key names (case-sensitive) are in JSON_API_KEY_NAMES.
            False otherwise.
    Assumes json is valid.
    """
    all_valid = all( [ k in JSON_API_KEY_NAMES for k in loaded_json.keys() ] )
    return all_valid


def contains_all_keys_required(loaded_json) -> bool:
    """
    Input:  json object loaded via e.g. json.loads.
    Output: True if all JSON_API_KEY_NAMES key names (case-sensitive) are in the input loaded json.
            False otherwise.
    Assumes json is valid.
    """
    return all( [ k in loaded_json.keys() for k in JSON_API_KEYS_REQUIRED ] )


def valid_event_type(loaded_json) -> bool:
    """
    Input:  json object loaded via e.g. json.loads.
    Output: True if event_type value (case-sensitive) is in EVENT_TYPE_VALUES or empty (""). 
            False otherwise.
    Assumes json is valid.
    """
    if 'event_type' not in loaded_json.keys(): return False
    event_type_value = loaded_json['event_type']
    return (event_type_value in EVENT_TYPE_VALUES or event_type_value == "")


def contains_error_msg(pred_loaded_json) -> bool:
    return ( 'error' in pred_loaded_json.keys() and pred_loaded_json['error'] != "")


def contains_expected_error_msg(pred_loaded_json) -> bool:
    for k in ['area', 'date', 'event_type']:
        if k in pred_loaded_json.keys():
            if pred_loaded_json[k] == "" and not contains_error_msg(pred_loaded_json): 
                return False
    return True


def consistent_area_value(user_query : str, pred_loaded_json) -> bool:
    """
    Input: original user query string, prediction as loaded json from json.loads
    Output: whether the user query string contains the predicted value (case-insensitive) 
    
    Notes: 
    This implementation simply uses the in operator. Using another LM call, fuzzing, etc. 
    would improve the implementation. See also key_values_equivalent for evaluation with known answers.

    Can be used with or without ground truth, whereas key_values_equivalent is intended for use with ground truth.
    """
    # TODO in future, re-check whether the user query contains an area that was not captured and return False if so
    if 'area' not in pred_loaded_json.keys() : return False
    area_value = pred_loaded_json['area']
    if area_value == "" : 
        return True #TODO if the query contains an area, this would not be consistent
    return ( area_value.upper() in user_query.upper() )


def consistent_event_type_value(user_query : str, pred_loaded_json) -> bool:
    """
    Input: original user query string, and prediction as loaded json from json.loads
    Output: True if a variant of the prediction's event_type value is contained in the input user query.
            False if not or if the event_type key is not in pred_loaded_json.
    
    Notes: 
    This implementation is very simplistic. Using another LM call, fuzzing, more synonyms, etc.
    would improve the implementation. See also key_values_equivalent for evaluation with known answers.

    Can be used with or without ground truth, whereas key_values_equivalent is intended for use with ground truth.
    """
    if 'event_type' not in pred_loaded_json.keys(): return False
    event_type_value = pred_loaded_json['event_type']
    if event_type_value == 'burn_scares' : return any (e in user_query for e in ['burn','fire'])
    if event_type_value == 'crops' : return 'crop' in user_query
    return event_type_value in user_query # includes "flood"


def consistent_date_value(example, prediction, trace=None) -> bool:
    """
    Input: original user query string, prediction as loaded json from json.loads
    Output: whether the predicted date is consistent with the user query 
    """
    content = parsing.truncate_json_mapping(prediction)
    consistency_result = date_verifier_relaxed(user_query=example.user_query, response=content)
    result_as_bool = parsing.string_is_true(parsing.truncate(consistency_result.consistent))
    if not result_as_bool: # TODO find a better way to surface rationale
        print(f'user query: {example.user_query}')
        print(f'original response:{prediction}')
        print(f'truncated (consistency-checked) response: {content}')
        print (f'consistency result: {consistency_result}')
    return result_as_bool


def key_values_equivalent(example, prediction, trace = None, threshold : float = 0.8, key : str = None) -> bool:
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
    valid_json, pred_loaded_json = load_json(prediction)
    if not valid_json: 
        return False
    if key not in example.json_mapping.keys() and key not in pred_loaded_json.keys():
        return True
    if key in example.json_mapping.keys() and key in pred_loaded_json.keys():
        answer = example.json_mapping[key]
        guess = pred_loaded_json[key]
        assert isinstance(answer, str), f"Evaluation '{key}' answer is {type(answer)}, not str. answer={answer}"
        if not isinstance(guess, str): return False
        if answer.lower() == guess.lower(): # short circuit fuzzing
            return True
        elif threshold == 1.0:
            return False
        return fuzz_ratio(answer, guess, score_cutoff=threshold) >= threshold
    return False


def value_matches(predicted_json, answer_json, k) -> bool:
    if isinstance(predicted_json[k], str) and isinstance(answer_json[k], str):
        return ( predicted_json[k].lower() == answer_json[k].lower() )
    elif isinstance(predicted_json[k], list) and isinstance(answer_json[k], list):
        return ( set( predicted_json[k] ) == set( answer_json[k] ) )
    elif isinstance(predicted_json[k], list): # answer is not a list
        if len(predicted_json[k]) == 1:
            if isinstance(predicted_json[k][0], str):
                return ( (predicted_json[k][0] == answer_json[k]) )
            else: return False # Quit early handling nested lists
        else: return False  # Quit early handling longer or empty lists
    elif isinstance(answer_json[k], list): 
        return False # The answer is a list but the prediction is not...


def values_match(predicted_json, answer_json, keys) -> bool:
    """
    Output: True if ALL the (case insensitive) values match between source_json and target_json for the given keys.
            False otherwise.
    """
    results = []
    for k in keys:
        results.append(value_matches(k))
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
    all_checks = [ valid_key_names(pred_json), 
                  contains_all_keys_required(pred_json),
                  valid_event_type(pred_json),
                  contains_expected_error_msg(pred_json)
                ]
    return (sum(all_checks), len(all_checks))


def semantics_score(user_query, pred_json) -> tuple[int, int]:
    """
    Output: (sum, max) The sum of all passing syntax checks and the number of checks as a tuple.
    This should not be called if it's not parsable 
    """
    # consistent_date_value # Not yet implemented
    passes = [consistent_area_value(user_query, pred_json),
              consistent_event_type_value(user_query, pred_json)]
    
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

    return ((syntax_points + semantics_points), (syntax_max+semantics_max), pred_json)


def instructions_followed(example, prediction, trace=None):
    n_passing_checks, total_checks, pred_json = rule_based_score(example.user_query, prediction)
    return (n_passing_checks > 0)


def answer_match(example, prediction, trace=None) -> bool:
    """
    Output: True if example.json_mapping and prediction.json_mapping match.
            False otherwise. 
    """
    user_query = example.user_query
    n_passing_checks, total_checks, pred_json = rule_based_score(user_query, prediction)
    if n_passing_checks <= 0: return False # Can't analyze the json

    answer = json.loads(example.json_mapping)
    if pred_json == answer: return True

    # Do more detailed check 
    if valid_key_names(pred_json) and contains_all_keys_required(pred_json):
        return values_match(pred_json, answer, JSON_API_KEYS_REQUIRED)
    
    return False


def truncated_answer_match(example, prediction, trace=None) -> bool:
    from copy import deepcopy, copy
    # truncate prediction
    pred = copy(prediction)
    #TODO replace with import parsing; parsing.truncate_json_mapping 
    pred.json_mapping = prediction.json_mapping.splitlines()[0]
    return answer_match(example, pred, trace=trace)


def json_metric_wrapper(example, prediction, trace=None, metric=None) -> bool:
    """
    Wrapper for metrics that require valid loaded json.
    Examples include: valid_key_names, contains_all_keys_required, valid_event_type, contains_expected_error_msg
    """
    assert (metric is not None), "This method should be used with a specific metric. The default None is for dspy compatibility."
    valid, jsonobj = load_json(prediction.json_mapping)
    if not valid: return False  
    return metric(prediction.json_mapping)


def consistency_metric_wrapper(example, prediction, trace=None, metric=None) -> bool:
    """
    Wrapper for metrics that require the user query as well as valid loaded json.
    Examples include: consistent_event_type, consistent_area_value
    """
    assert (metric is not None), "This method should be used with a specific metric. The default None is for dspy compatibility."
    valid, jsonobj = load_json(prediction.json_mapping)
    if not valid: return False  
    return metric(example.user_query, jsonobj)


if __name__ == "__main__":
    from data_utils import load_examples
    examples = load_examples()
    all_answers_match = [answer_match(e, e) for e in examples]
    print(f"All answers match: {all(all_answers_match)}") # if False, something is very wrong...

