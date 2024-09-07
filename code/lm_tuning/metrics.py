import json 


# TODO move to a better location for constants
# TODO refactor the code to define and reference each string from one location
JSON_API_KEYS_REQUIRED=['area', 'date', 'event_type']
JSON_API_KEY_NAMES=['area', 'date', 'event_type', 'error']
EVENT_TYPE_VALUES=['crops', 'flood', 'burn_scars']


def valid_json(pred_json_str : str):
    valid = True
    json_obj = None
    try: 
        json_obj = json.loads(pred_json_str)
    except json.JSONDecodeError:
        valid = False
    return (valid, json_obj)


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
    
    Note: this implementation simply uses the in operator. More sophisticated methods may be necesary.
    """
    # TODO in future, re-check whether the user query contains an area that was not captured and return False if so
    if 'area' not in pred_loaded_json.keys() : return False
    area_value = pred_loaded_json['area']
    if area_value == "" : 
        return True
    return ( area_value.upper() in user_query.upper() )


def consistent_event_type_value(user_query : str, pred_loaded_json) -> bool:
    """
    Input: original user query string, and prediction as loaded json from json.loads
    Output: True if a variant of the prediction's event_type value is contained in the input user query.
            False if not or if the event_type key is not in pred_loaded_json.
    
    Note: this implementation is very simplistic. Using another LM call, fuzzing, more synonyms, etc.
    would improve the implementation.
    """
    if 'event_type' not in pred_loaded_json.keys(): return False
    event_type_value = pred_loaded_json['event_type']
    if event_type_value == 'burn_scares' : return any (e in user_query for e in ['burn','fire'])
    if event_type_value == 'crops' : return 'crop' in user_query
    return event_type_value in user_query # includes "flood"


def consistent_date_value(user_query : str, pred_loaded_json) -> bool:
    """
    Input: original user query string, prediction as loaded json from json.loads
    Output: whether the predicted date is in the user query
    
    This could be done with another LM, simpler NER, ...
    """
    raise NotImplementedError


def values_match(source_json, target_json, keys) -> bool:
    """
    Output: True if ALL the (case insensitive) values match between source_json and target_json for the given keys.
            False otherwise.
    """
    for k in keys:
        if isinstance(source_json[k], list) and isinstance(target_json[k], list):
            print(f"answer and prediction values for key {k} are lists. answer={target_json[k]}, prediction={source_json[k]}")
            return set( source_json[k] ) == set( target_json[k] )
        elif isinstance(source_json[k], list):
            print(f"found list in prediction for key {k}: {source_json[k]}")
            if len(source_json[k]) == 1 and isinstance(source_json[k], str):
                return (source_json[k] == target_json[k])
            else: return False
        elif isinstance(target_json[k], list): 
            print(f"found list in answer for key {k}: {target_json[k]}") 
            return False
    # Otherwise, hopefully everything is a string...
    return all ( [ source_json[k].lower() == target_json[k].lower() for k in keys ] )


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
    json_valid, pred_json = valid_json(prediction.json_mapping)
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
    pred.json_mapping = prediction.json_mapping.splitlines()[0]
    return answer_match(example, pred, trace=trace)


if __name__ == "__main__":
    from data_utils import load_examples
    examples = load_examples()
    all_answers_match = [answer_match(e, e) for e in examples]
    print(f"All answers match: {all(all_answers_match)}") # if False, something is very wrong...

