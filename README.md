# Overview
Artifacts from the report, "Toward Open Earth Science as Fast and Accessible as Natural Language" (M.Ellis et al. 2025) including
* Sample [**API key names and event types**](esa/constants.py) for LLM-based extraction from natural language queries.
* **Prompts** implemented as DSPy (2.5) [2] [**signatures**](esa/signatures.py) as well as the initial [templated prompts](adhoc.py) with a DSPy evaluation wrapper.
* Basic **Inference-time scaling architectures** implemented using DSPy [**modules**](esa/modules.py).
* **Evaluation [metrics](esa/metrics.py)** and **[code](esa/evaluation.py)** (rubric), and HugginFace-hosted **evaluation [data](esa/data_utils/README.md)**.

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

#### Running Evaluation

```
# TODO examples

```


## Maintenance and Contributions
The code will be maintained on-demand! Feel free to create an Issue/PR and email the authors [1].

## Citation
If you use this work, please cite it using the CITATION.cff (click the GitHub cite button) or BibTex below.

```bibtex
@article{ellis2025oes,
  title={Toward Open Earth Science as Fast and Accessible as Natural Language},
  author={Ellis, Marquita and Gurung, Iksha and Ramasubramanian, Muthukumaran and Ramachandran, Rahul},
  journal={arXiv preprint arXiv:2505.15690},
  year={2025},
  month={May},
  doi={10.48550/arXiv.2505.15690},
  url={https://arxiv.org/abs/2505.15690}
}
```

## References
[1] Ellis, Marquita, et al. Toward Open Earth Science as Fast and Accessible as Natural Language. arXiv preprint arXiv:2505.15690, May 2025. https://arxiv.org/abs/2505.15690.

[2] [DSPy](https://dspy.ai).