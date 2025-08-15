"""
Retained for notebooks/dspy-getting-started.py
"""

from time import strftime

import dspy

from esa.data_utils import load_hf_dataset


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


def configure_lm(max_tokens=150):
    # TODO try catch
    from local_config import get_lm

    lm_config = {
        "model": "meta-llama/Meta-Llama-3.1-405B-Instruct-FP8",
        "model_type": "text",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "top_p": 1,
        "frequency_penalty": 0,
        "presence_penalty": 0,
        "n": 1,
    }

    # passes config above and local secrets to dspy.OpenAI()
    lm_host = get_lm(**lm_config)
    dspy.settings.configure(lm=lm_host)


if __name__ == "__main__":
    configure_lm()
    examples = load_hf_dataset(split="train")
    program = dspy.Predict(query_to_json)
    print(program(user_query=examples[0].user_query))
    print(f"Golden answer: {examples[0].json_mapping}")
