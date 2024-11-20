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


def ext_tokens_out(response):
    """
    DSPy 2.5 compatible utility that returns the number of generated completion tokens from the response dictionary.
    """
    return response['usage']['completion_tokens']


def ext_tokens_in(response):
    """
    DSPy 2.5 compatible utility that returns the number of prompt tokens from the response dictionary.
    """
    return response['usage']['prompt_tokens']


def ext_tokens_total(response):
    """
    DSPy 2.5 compatible utility that returns the total number of tokens (input and output) from the response dictionary.
    """
    return response['usage']['total_tokens']


def token_usage(history : list) -> tuple:
    """
    Output: A tuple containing 3 lists, input token counts, output token counts, and total token counts
    Example unpacking: 
        
        tks_in, tks_out, tks_tot = token_usage(history)
    """
    tin = [ext_tokens_in(r) for r in history]
    tout = [ext_tokens_out(r) for r in history]
    ttot = [ext_tokens_total(r) for r in history]
    return (tin, tout, ttot)