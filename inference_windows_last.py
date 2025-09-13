## last 
import torch
import argparse
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline,
    AutoConfig,
)
from accelerate import init_empty_weights, infer_auto_device_map



def generate_prompt(question, prompt_file="prompt.md", metadata_file="metadata.sql"):
    with open(prompt_file, "r") as f:
        prompt = f.read()
    
    with open(metadata_file, "r") as f:
        table_metadata_string = f.read()

    prompt = prompt.format(
        user_question=question, table_metadata_string=table_metadata_string
    )
    return prompt

def get_tokenizer_model(model_name):
    
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
        load_in_8bit_fp32_cpu_offload=True,
        llm_int8_enable_fp32_cpu_offload= True
    )

    config = AutoConfig.from_pretrained(model_name)

    with init_empty_weights():
        empty_model = AutoModelForCausalLM.from_config(config)

    device_map = infer_auto_device_map(
        empty_model,
        max_memory={
            0: "3.5GB",   # GPU belleği
            "cpu": "6GB"  # CPU RAM
        },
        no_split_module_classes=["LlamaDecoderLayer"]
    )

    try:
    
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map=device_map,  # auto yerine bu device_map 
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )

        print("Model loaded successfully\n")
        print("Quantization Method:", model.quantization_method)
        print("Is quantized:", getattr(model, "is_quantized", "Not available"))
    except Exception as e:
        print("Model loading failed\n")
        print(e)
        model = None

    return tokenizer, model



#def run_inference(question, prompt_file="prompt.md", metadata_file="metadata.sql"):

    print("Loading tokenizer and model\n")

    tokenizer, model = get_tokenizer_model("defog/sqlcoder-7b-2")
    print("Tokenizer and model loaded")

    print("📏 Model max tokens:", model.config.max_position_embeddings)


    print("Generating prompt\n")
    prompt = generate_prompt(question, prompt_file, metadata_file)
    print("Prompt generated\n")

    eos_token_id = tokenizer.eos_token_id

    print("Starting pipeline")
    pipe = pipeline(
    "text-generation",  ############
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=10,
    do_sample=True,  # False yerine True
    num_beams=1,     # 5 yerine 1
    temperature=0.7  #     ########
)
    print("Pipeline ready. Generating model response\n")

    
    #####
    #print("Prompt content")
    #print("="*60)
    #print(prompt)
    #print("="*60)

    print("Generating output from model\n")

    outputs = pipe(
        prompt,
        num_return_sequences=1,
        eos_token_id=eos_token_id,
        pad_token_id=eos_token_id,
    )

    #print("\n Raw output (pipe'dan gelen):")
    #print("="*60)
    #print(outputs)
    #print("="*60)

    generated = outputs[0]["generated_text"]

    print("Model generated SQL query\n")
    print("-"*60)
    print(generated)
    print("-"*60)

    generated_query = (
        generated
        .split(";")[0]
        .split("```")[0]
        .strip()
        + ";"
    )

    print("final sql")
    print(generated_query)

    return generated_query

def run_inference(question, prompt_file="prompt.md", metadata_file="metadata.sql"):

    print("Loading tokenizer and model\n")
    tokenizer, model = get_tokenizer_model("defog/sqlcoder-7b-2")
    print("Tokenizer and model loaded")

    print("Model max tokens:", model.config.max_position_embeddings)

    print("Generating prompt\n")
    prompt = generate_prompt(question, prompt_file, metadata_file)
    print("Prompt generated\n")

    eos_token_id = tokenizer.eos_token_id

    print("Starting pipeline")
    try:
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=10,
            do_sample=True,
            num_beams=1,
            temperature=0
        )
        print("Pipeline ready. Generating model response\n")

        print("Generating output from model\n")
        outputs = pipe(
            prompt,
            num_return_sequences=1,
            eos_token_id=eos_token_id,
            pad_token_id=eos_token_id,
        )

        generated = outputs[0]["generated_text"]

        print("Model generated SQL query\n")
        print("-" * 60)
        print(generated)
        print("-" * 60)

        generated_query = (
            generated
            .split(";")[0]
            .split("```")[0]
            .strip()
            + ";"
        )

        print("Final SQL:")
        print(generated_query)
        return generated_query

    except Exception as e:
        print(" An error occurred during pipeline execution!")
        print(" Error message:")
        print(e)
        return "ERROR"


if __name__ == "__main__":
    #_default_question = "Do we get more sales from customers in New York compared to customers in San Francisco? Give me the total sales for each city, and the difference between the two."
    parser = argparse.ArgumentParser(description="Run inference on a question")
    #parser.add_argument("-q", "--question", type=str, default=_default_question, help="Question to run inference on")
    parser.add_argument("-q", "--question", type=str,help="Question to run inference on")
    args = parser.parse_args()
    question = args.question
    print("--*Loading a model and generating a SQL query for answering your question...--*\n")
    print(run_inference(question))
