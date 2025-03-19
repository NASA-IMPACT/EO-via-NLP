# Overview
Artifacts complementing the report, "Toward Open Earth Science as Fast and Accessible as Natural Language" (M.Ellis et al. 2025).

<!--Inference time techniques implemented with DSPy [2], including not limited to prompts and optmizers.-->

## Code
An **extensible** corpora of, 
* Sample [**API key names and event types**](esa/constants.py) for LLM-based extraction from natural language queries.
* **Prompts** implemented as DSPy [**signatures**](esa/signatures.py) as well as the initial ad hoc prompt in [langchain](adhoc.py) with a DSPy evaluation wrapper.
* **Inference-time architectures** implemented using DSPy [**modules**](esa/modules.py).
* **Evaluation [metrics](esa/metrics.py)**, **[code](esa/evaluation.py)**, and HugginFace-hosted **evaluation [data](esa/data_utils/README.md)**.

Additionally, usage and development examples below.

## Installation and Usage

### Prerequisites
Use of __many__ model providers is supported via LiteLLM. See the complete list of [supported providers here](https://docs.litellm.ai/docs/providers).

Ensure your model provider API keys and required information is specified in the environment according to [LiteLLM's specification](https://docs.litellm.ai/docs/set_keys#environment-variables). Examples are available for [WatsonX](https://docs.litellm.ai/docs/providers/watsonx), [OpenAI](https://docs.litellm.ai/docs/providers/openai), [Google AI Studio](https://docs.litellm.ai/docs/providers/gemini), [Azure](https://docs.litellm.ai/docs/providers/azure) and many others.

```
# Optionally, you can load necessary environment variables from a .env file at runtime. Example:
from dotenv import load_dotenv
load_dotenv(".env")
```
With that done, you can specigy the model(s) you want to use as a simple string.
```
# Specify the model name e.g. for WatsonX
model_name = "watsonx/meta-llama/llama-3-1-8b-instruct"

# e.g. for OpenAI (WARN needs testing)
# model_name = "meta-llama/llama-3-1-8b-instruct"
```

Note, use of Llama models with or without this framework must respect Meta's Llama Acceptable Use Policy (available [here](https://ai.meta.com/llama/use-policy/), last checked Jan. 2025).

### Installation
```
git clone https://github.com/NASA-IMPACT/hls-foundation-agent
cd hls-foundation-agent/
pip install -e .
```

### Usage

In a few lines, you can start using the best-performing combination of instructions and prompting techniques discovered thus far.
```
from esa.online import OnlineTranslator

model_name : str = "watsonx/meta-llama/llama-3-1-8b-instruct" # See Setup
translator = OnlineTranslator(model_name) 

translator.translate("On January 15, 2023, display the flooding events in Jakarta.")
# ('{"area": "Jakarta", "date": "2023-01-15", "event_type": "flood", "error": ""}', 'The user query is looking for flooding events in Jakarta on a specific date. The area is clearly Jakarta, a physical location. The event type is "floods" as per the query. The date is also explicitly mentioned as January 15, 2023, which is a single date.')
```
`OnlineTranslator.translate` provides (a) the extracted query parameters as json as well as (b) the generated rationale in a tuple (a, b).


### Development-Time Usage

```
# TODO examples

```


## Maintenance and Contributions
The code will be maintained on-demand! Feel free to create an Issue/PR and email the authors [1].

## References
[1] "Toward Open Earth Science as Fast and Accessible as Natural Language" (M.Ellis et al. 2025) <!-- TODO add arxiv link -->
[2] [DSPy](https://dspy.ai)