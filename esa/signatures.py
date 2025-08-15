"""
Application-specific prompt components encapsulated in DSPy Signatures
for use with the techniques in modules.py.
"""

from time import strftime

import dspy


class query_to_json(dspy.Signature):
    """
    You are an expert in translating user queries, given in natural language, into json API objects.
    You will be given one user query at a time, and you will create one json mapping at a time.
    The json mapping will have 4 parameters (keys) with the following definitions.

    Parameters:
        area: This is the name of a physical location anywhere on earth.
        date: This is the date in the format YYYY-MM-DD for the data to be fetched. This can be a single value or a list based on the user query.
        event_type: either "burn_scars" or "flood" or "crops". If it is anything else, don't include it.
        error: If area, event_type, or date are not discernable from the user query, a message is provided here.

    Your task is to create one json mapping from the user query into these 3 parameters, the "area", "date", and "event_type".
    If you cannot determine the location or event type or date, add a message as the value for the "error" key in the output.

    Strictly output json only. Do not include any additional notes and comments.

    If you cannot prepare the json, respond with a json in the following format:
        'error': <reason for error>
    """

    user_query = dspy.InputField()
    json_mapping = dspy.OutputField()


class mipro_optimized(dspy.Signature):
    """You are an expert in translating user queries, given in natural language, into json API objects for geographical events and phenomena. You will be given one user query at a time, and you will create one json mapping at a time. The json mapping will have 4 parameters (keys) with the following definitions.\n\nParameters:\n    area: This is the name of a physical location anywhere on earth.\n    date: This is the date in the format YYYY-MM-DD for the data to be fetched. This can be a single value or a list based on the user query.\n    event_type: either \"burn_scars\", \"flood\", or \"crops\". If it is anything else, don't include it.\n    error: If area, event_type, or date are not discernable from the user query, a message is provided here.\n\nYour task is to create one json mapping from the user query into these 3 parameters, the \"area\", \"date\", and \"event_type\". \nIf you cannot determine the location or event type or date, add a message as the value for the \"error\" key in the output.\n\nStrictly output json only. Do not include any additional notes and comments.\n\nIf you cannot prepare the json, respond with a json in the following format:\n    'error': <reason for error>\n\nConsider the specific topics covered in the dataset, such as crop types, flooding, and burn scars, when generating the json mapping."""

    user_query = dspy.InputField()
    json_mapping = dspy.OutputField()


class UnderstandDateInQuery(dspy.Signature):
    """You are an expert in understanding dates from natural language. You are careful, exacting and concise. Your task is to determine dates from the provided user query in the format YYYY-MM-DD. The dates can be a single value or a list based on the user query. If the user query does not specify a date, provide an error message instead. After you have generated dates for the first (only) user query, STOP GENERATING."""

    user_query = dspy.InputField(format=str)
    date = dspy.OutputField(desc="The YYYY-MM-DD indicated in the user query")


class UnderstandAreaEventInQuery(dspy.Signature):
    """You are an expert in identifying area (location) names and event types described in natural language. You are specific and concise. Your task is to identify the area and event type in the user query given the following definitons.

    area: This is the name of a physical location anywhere on earth.
    event_type: either "burn_scars" or "flood" or "crops". If it is anything else, don't include it.
    error: If area, event_type, or date are not discernable from the user query, a message is provided here. Otherwise, leave it empty.

    Be specific and concise. Your task is finished when you have identified the event type and area in the user query or an error. Once your task is finished, STOP GENERATING.
    """

    user_query = dspy.InputField(format=str)
    area = dspy.OutputField(
        desc="The area (location anywhere on earth) indicated in the user query"
    )
    event_type = dspy.OutputField(
        desc="""The event type ("burn_scars" or "flood" or "crops") indicated in the user query"""
    )
    error = dspy.OutputField(
        desc="If the area or event type cannot be understood from the user query, note the reason; otherwise, do not add any additional information. Use as few words as possible."
    )


class SynthesizeFinalJson(dspy.Signature):
    """
    Your task is to ensure the generated date, area, and event type are consistent with the user query, then to compose them into a json mapping with 4 parameters (keys) having the following definitions.

    Parameters:
        area: This is the name of a physical location anywhere on earth.
        date: This is the date in the format YYYY-MM-DD for the data to be fetched. This can be a single value or a list based on the user query.
        event_type: either "burn_scars" or "flood" or "crops". If it is anything else, don't include it.
        error: If area, event_type, or date are not discernable from the user query, a message is provided here.

    Strictly output json only. Do not include any additional notes and comments.

    If you cannot prepare the json, or if you find inconsistencies with the user query, respond with a json in the following format:
        'error': <reason for error>

    Once you finish this task for the user query, STOP GENERATING.
    """

    user_query = dspy.InputField(format=str)
    generated_date = dspy.InputField(format=str)
    generated_area = dspy.InputField(format=str)
    generated_event = dspy.InputField(format=str)
    json_mapping = dspy.OutputField()


class RelaxedDateConsistency(dspy.Signature):
    """For the one user query and one response provided, your task is to determine whether the dates specified in the response are consistent with the dates indicated by the user in the provided user query.
    If the user query does not specify a date, the response is only consistent if it contains an error message. Do not generate additional queries and responses; only evaluate whether the provided response is consistent with the provided user query. As long as there at least one reasonable interpretation of the user query corresponding to the response, the response can be considered consistent. The response dates need not be exact. For example, if the month and year exactly, the day can be any valid day of the same month in the same year.
    """

    response = dspy.InputField(format=str)
    user_query = dspy.InputField(format=str)
    consistent = dspy.OutputField(
        desc="Is the response consistent with the user query?",
        prefix="Consistent[True/False]:",
    )


######################################################################################################
# Retained for Reference
#
#   From experimentation and observation the following signatures did not make the final cut
#   but are retained to support past work e.g. archived notebooks and for potential future work.
#
#######################################################################################################


class DateConsistency(dspy.Signature):
    """For the one user query and one response provided, your task is to determine whether the dates specified in the response are consistent with the dates indicated by the user in the provided user query.
    If the user query does not specify a date, the response is only consistent if it contains an error message. Do not generate additional queries and responses; only evaluate whether the provided response is consistent with the provided user query.
    """

    response = dspy.InputField(format=str)
    user_query = dspy.InputField(format=str)
    consistent = dspy.OutputField(
        desc="Is the response consistent with the user query?",
        prefix="Consistent[True/False]:",
    )


class ReflectAndRefine(dspy.Signature):
    """
    Double check that the date, area, event type, and error message in your previous response are consistent with the user query and improve the json mapping if necessary.\
    The json mapping should include json with the following parameters only, no additional notes or comments, and be consumable by an API.

    Parameters:
        area: This is the name of a physical location anywhere on earth.
        date: This is the date in the format YYYY-MM-DD for the data to be fetched. This can be a single value or a list based on the user query.
        event_type: either "burn_scars" or "flood" or "crops". If it is anything else, don't include it.
        error: If area, event_type, or date are not discernable from the user query, a message is provided here.
    
    As long as there at least one reasonable interpretation of the user query corresponding to the response, the response can be considered consistent.\
    Improve your response if necessary or helpful to make the json mapping consistent with the user query and consumable by an API.
    """

    user_query = dspy.InputField(format=str)
    response = dspy.InputField(desc="Your previous response:", format=str)
    json_mapping = dspy.OutputField(desc="Your improved response:")


def get_prompt_signature() -> dspy.Signature:
    # variant of https://github.com/NASA-IMPACT/hls-foundation-host/blob/d3e32d547e414ccebe230b1bdd7ae53b1de30136/code/chain.py#L28-L56
    prompt = f"""
    You are an expert in translating user queries, given in natural language, into json API objects.
    You will be given one user query at a time, and you will create one json mapping at a time.
    The json mapping will have 4 parameters (keys) with the following definitions.

    Parameters:
        area: This is the name of a physical location anywhere on earth.
        date: This is the date in the format YYYY-MM-DD for the data to be fetched. This can be a single value or a list based on the user query.
        event_type: either "burn_scars" or "flood" or "crops". If it is anything else, don't include it.
        error: If area, event_type, or date are not discernable from the user query, a message is provided here.

    Your task is to create one json mapping from the user query into these 3 parameters, the "area", "date", and "event_type". 

    The following are instructions for generating date values:
        Assume today's date is {strftime('%Y-%m-%d')}.
        If user specifies exactly N years ago, use today's date and compute the date as today's date - N and provide single value date. Don't generate list in this case. Only provide single date.
        If date is not provided directly, you can get relative date based on today's date. For example, if the users says 'data from last year', you have to use today's date and give the date of last year. And generate list of YYYY-MM-DD values starting from January of that year to ending at December of that year.
        If the user specifies a specific month and year, just use the first day of that month and only that year and give single value date. Keep the day range value as it is.
    
    If you cannot determine the location or event type or date, add a message as the value for the "error" key in the output.

    Strictly output json only. Do not include any additional notes and comments.
    
    If you cannot prepare the json, respond with a json in the following format:
        'error': <reason for error>
    """

    return dspy.make_signature(
        "user_query -> json_mapping",
        instructions=prompt,
        signature_name="query_to_json",
    )
