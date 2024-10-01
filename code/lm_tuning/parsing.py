from string import punctuation

import dspy


def truncate(predicted_output):
    return predicted_output.splitlines()[0]


def truncate_json_mapping(prediction):
    """
    Example usage of truncate for a dspy.Signature in which an output field is named json_mapping.
    """
    return truncate(prediction.json_mapping)


def string_is_true(s):
    s = s.strip(punctuation).lower()
    return s in ('true', '1', 'yes')