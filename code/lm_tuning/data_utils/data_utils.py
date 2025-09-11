import dspy


def load_examples():
    from data_utils.gold_prompts import promptlist
    from data_utils.gold_answers import answerlist
    examples = []
    for prompt,answer in zip(promptlist, answerlist):
        e = dspy.Example(user_query=prompt, json_mapping=answer).with_inputs("user_query")
        examples.append(e)
    return examples


if __name__ == '__main__':
    examples = load_examples()
    print(examples[:10])