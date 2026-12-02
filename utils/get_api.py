import json
import os
from openai import OpenAI
import torch

def load_model(engine, model_path):
    llm = None
    from vllm import LLM
    if engine == "vllm":
        # tensor_parallel_size is the number of usable GPUs
        gpu_num = torch.cuda.device_count()
        print(f"GPU number: {gpu_num}")
        llm = LLM(model=model_path, task="generate", tensor_parallel_size=gpu_num, gpu_memory_utilization=0.9, trust_remote_code=True)
    elif engine == "transformers":
        import transformers
        llm = transformers.pipeline(
            "text-generation",
            model=model_path,
            model_kwargs={"torch_dtype": torch.bfloat16},
            device_map="auto",
        )
    return llm

def generate_answer_transformers(pipeline, messages, max_tokens=8196):

    outputs = pipeline(
        messages,
        max_new_tokens=max_tokens,
    )

    answer = outputs[0]["generated_text"][-1]['content']
    return answer

def generate_answer_vllm(llm, messages, max_tokens=8196):
    from vllm import SamplingParams
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=max_tokens)
    output = llm.chat(messages, sampling_params, use_tqdm=False)
    # output = llm.generate(input_text, sampling_params)
    # prompt = output[0].prompt
    answer = output[0].outputs[0].text
    answer = answer.strip()
    return answer

def generate_answer_local_api(
    messages,
    model_name,
    url,
    max_tokens=8196,
    api_key=None,
):
    """Call an OpenAI-compatible chat endpoint.

    ``api_key`` defaults to env ``OPENAI_API_KEY`` / ``LOCAL_LLM_API_KEY``, then
    a non-secret placeholder for keyless local servers.
    """
    if api_key is None:
        api_key = (
            os.environ.get("OPENAI_API_KEY")
            or os.environ.get("LOCAL_LLM_API_KEY")
            or "EMPTY"
        )
    client = OpenAI(
        api_key=api_key,
        base_url=url,
    )
    try:
        chat_completion = client.chat.completions.create(
            messages=messages,
            model=model_name,
            max_tokens=max_tokens,
            stream=False,
            extra_body={
                "top_k": 20, 
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        output = chat_completion.choices[0].message.content
    except Exception as e:
        output = None
        print("API error: " + str(e))
    return output
