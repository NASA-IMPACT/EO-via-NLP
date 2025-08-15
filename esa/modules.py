"""
Multiple alternative approaches for mapping user queries to json,
from single-step 0-shot chain of thought (Map) to self-reflection (MapReflectFormat)
to multi-step task decomposition (SplitGenerateSynthesize), as well as
generally tracking statistics of interest (usage)
encapsulated in DSPy Module subclasses and auxilliary data structures.
"""

from dataclasses import dataclass
from warnings import warn
import dspy

import esa.signatures as signatures
from esa.parsing import extract_json, truncate
from esa.constants import LOADABLE_PROMPTS_DIR, MAP_PROMPT
from esa.utils import (
    set_max_tokens,
    get_max_tokens,
    ext_tokens_in,
    ext_tokens_out,
    ext_tokens_total,
)


@dataclass
class ModuleUsageSummary:
    num_models = 0
    token_limits_per_model = []
    sum_history_length = 0
    total_tokens_in = 0
    total_tokens_out = 0

    """
    Per-request token usage normalized by the model configuration's max token limit.
    """
    token_budget_usage = []

    """
    Token budget usage averaged over the number of requests (history length).
    """
    avg_token_budget_usg = 0


class ModuleWithMetadata(dspy.Module):

    def __init__(self, models: list[dspy.LM], desc: str = ""):
        self.models = models
        self.description = desc

    def get_token_usage_summary(self):
        summary = ModuleUsageSummary()
        summary.num_models = len(self.models)
        for model in self.models:
            max_tokens = get_max_tokens(model)
            summary.token_limits_per_model += [max_tokens]
            summary.sum_history_length += len(model.history)
            for r in model.history:
                summary.total_tokens_in += ext_tokens_in(r)
                summary.total_tokens_out += ext_tokens_out(r)
                summary.token_budget_usage += [ext_tokens_total(r) / max_tokens]
        summary.avg_token_budget_usg = (
            sum(summary.token_budget_usage) / summary.sum_history_length
        )
        return summary


class Map(ModuleWithMetadata):

    def __init__(
        self,
        model: dspy.LM,
        desc="",
        dspy_module=dspy.ChainOfThought,
        signature=signatures.query_to_json,
        load_prompt=False,
    ):
        super().__init__(models=[model])
        map = dspy_module(signature)
        prompt_loaded = False
        if load_prompt:
            try:
                map.load(MAP_PROMPT)
                prompt_loaded = True
            except Exception as e:
                warn(
                    f"Could not load pre-optimized prompt at {MAP_PROMPT}. Exception: {e}"
                )
        self.map = map
        if not desc:
            self.description = f"{type(self).__name__} using zero-shot {type(self.map).__name__} with model {self.models[0].model}"
            self.description += (
                f" and pre-loaded prompt {MAP_PROMPT}." if prompt_loaded else "."
            )

    def forward(self, user_query):
        with dspy.context(lm=self.models[0]):
            return self.map(user_query=user_query)


# TODO generalize 1 -> n step reflection
class MapReflectFormat(ModuleWithMetadata):

    def __init__(self, model: dspy.LM, desc=""):
        super().__init__(models=[model])
        self.map = dspy.ChainOfThought(signatures.query_to_json)
        self.reflect = dspy.ChainOfThought(signatures.ReflectAndRefine)
        if not desc:
            self.description = f"{type(self).__name__} using zero-shot {type(self.map).__name__} with model {self.models[0].model}"

    def forward(self, user_query):
        with dspy.context(lm=self.models[0]):
            initial_response = self.map(user_query=user_query)
            initial_json = extract_json(initial_response.json_mapping)
            refined_response = self.reflect(
                user_query=user_query, response=initial_json
            )
            return refined_response


class SplitGenerateSynthesize(ModuleWithMetadata):

    def __init__(self, lms=[], desc=""):
        # lm = "meta-llama/Meta-Llama-3.1-405B-Instruct-FP8"
        # lm = "meta-llama/Meta-Llama-3.1-8B-Instruct"
        if not lms:
            # Keep histories and usage separate for each LM
            for _ in range(3):
                lms += [dspy.LM("watsonx/meta-llama/llama-3-1-8b-instruct")]
        else:
            assert (
                len(lms) >= 3
            ), "The current implementation requires a list of at least three LM references"

        self.date_technique = dspy.ChainOfThought
        # self.understand_date = self.date_technique(signatures.UnderstandDateInQuery)

        self.area_event_technique = dspy.ChainOfThought
        # self.understand_remaining = self.area_event_technique(signatures.UnderstandAreaEventInQuery)

        self.synthesize_technique = dspy.ChainOfThought
        # self.synthesize = self.synthesize_technique(signatures.SynthesizeFinalJson)

        if not desc:
            desc = f"{type(self).__name__} initialized with {type(self.date_technique).__name__}({lms[0].model}) for date recognition, {type(self.area_event_technique).__name__}({lms[1].model}) for area and event type recognition, and {type(self.synthesize_technique).__name__}({lms[2].model}) for synthesis."

        super().__init__(models=lms, desc=desc)

    @property
    def understand_date(self):
        return self.date_technique(signatures.UnderstandDateInQuery)

    # @understand_date.setter
    # def understand_date(self, technique : dspy.Module):
    #     self.understand_date = technique(signatures.UnderstandDateInQuery)

    @property
    def understand_remaining(self):
        return self.area_event_technique(signatures.UnderstandAreaEventInQuery)

    @property
    def synthesize(self):
        return self.synthesize_technique(signatures.SynthesizeFinalJson)

    def _update_token_budget(self, index: int, lms: list, budgets: list):
        """
        Has no effect if the index is out of range of the LM list or budget list.
        """
        if budgets:
            if len(budgets) > index and len(lms) > index:
                set_max_tokens(lms[index], budgets[index])

    def forward(self, user_query, lms=None, max_tokens=None):
        if not lms:
            lms = self.models
        assert (
            len(lms) >= 3
        ), "The current implementation requires a list of at least three LM references"

        with dspy.context(lm=lms[0]):  # could be done in parallel with the next step
            self._update_token_budget(0, lms, max_tokens)
            date = self.understand_date(user_query=user_query)
        with dspy.context(lm=lms[1]):  # could be done in parallel with the above step
            self._update_token_budget(1, lms, max_tokens)
            remaining = self.understand_remaining(user_query=user_query)
        with dspy.context(lm=lms[2]):
            self._update_token_budget(2, lms, max_tokens)
            synthesis = self.synthesize(
                user_query=user_query,
                generated_date=truncate(date.date),
                generated_area=truncate(remaining.area),
                generated_event=truncate(remaining.event_type),
            )
        return synthesis
