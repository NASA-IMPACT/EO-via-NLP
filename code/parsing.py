"""
Utilities for parsing and extracting generated text.
"""
import re
from string import punctuation

import dspy


# def truncate(predicted_output):
#     return predicted_output.splitlines()[0]


def truncate(predicted_output, sep='\n\n'):
    return predicted_output.split(sep, maxsplit=1)[0]


def remove_newlines(s):
    return s.replace('\n', '')


def extract_json(string, sep='\n\n', pattern=r'{.*}'):
    """
    Attempts to extract a json substring from the first line of the input string.
    """
    # TODO: lots's of room for robustness improvements...
    json_str_pattern = re.compile(pattern)
    ss = truncate(string, sep)
    ss = remove_newlines(ss)
    rslt = json_str_pattern.search(ss)
    if rslt: 
        return rslt[0]
    return None


def truncate_json_mapping(prediction):
    """
    Example usage of truncate for a dspy.Signature in which an output field is named json_mapping.
    """
    return truncate(prediction.json_mapping)


def string_is_true(s):
    s = s.strip(punctuation).lower()
    return s in ('true', '1', 'yes')
