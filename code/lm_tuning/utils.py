from dspy import Prediction


def wrap_prediction(raw_prediction : str) -> Prediction:
    return Prediction.from_completions({'json_mapping':[raw_prediction]})
