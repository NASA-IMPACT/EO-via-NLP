"""
Deployment-time utilities for translating user queries into API objects in json.

Assumes API keys for the selected model(s) have been set in the runtime environment per https://docs.litellm.ai/docs/set_keys#environment-variables.

Usage example:
>>> from online import OnlineTranslator
>>> translator = OnlineTranslator("watsonx/meta-llama/llama-3-1-8b-instruct")
>>> translator.translate("On January 15, 2023, display the flooding events in Jakarta.")
('{"area": "Jakarta", "date": "2023-01-15", "event_type": "flood", "error": ""}', 'The user query is looking for flooding events in Jakarta on a specific date. The area is clearly Jakarta, a physical location. The event type is "floods" as per the query. The date is also explicitly mentioned as January 15, 2023, which is a single date.')
"""
import dspy

from esa.modules import Map as BestProgram
from esa.parsing import extract_json
from esa.metrics import load_json

class OnlineTranslator():
    def __init__(self, lm_name):
        self.model = dspy.LM(lm_name)
        # Best prompt is loaded by the program logic
        self.program = BestProgram(self.model)
    
    def translate(self, query : str):
        """
        Input: a natural language user query string.
        Output: A tuple (a, b).
                a) a nice clean json translation of the input, or {"error":"...", "raw_response":"..."} if the translation failed.
                b) the generated rationale for the translation.

        Assumptions:
        * The query has passed external filters for safety etc.

        Invariants:
        * The emitted json is valid.
        """
        raw_answer = self.program(query)
        extracted_answer = extract_json(raw_answer.json_mapping)
        if extracted_answer is None:
            extracted_answer = f"""{{"error":"Failure at answer extraction.","raw_response":"{raw_answer}"}}"""
        assert load_json(extracted_answer)[0], "Translate produced invalid json!"
        return (extracted_answer, raw_answer.rationale)