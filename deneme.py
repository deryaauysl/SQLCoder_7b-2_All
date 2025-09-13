from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer

# HuggingFace GPTQ quantized model
model_id = "TheBloke/sqlcoder-7B-2-GPTQ"

# Tokenizer yükle
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

# Model yükle (GPTQ versiyonu otomatik olarak algılanır)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",  # GPU'yu otomatik kullan
    trust_remote_code=True
)

# Prompta bir örnek sorgu
prompt = "What is the SQL query to get all users older than 30 from a table named users?"

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
streamer = TextStreamer(tokenizer)

# Üretim
output = model.generate(
    **inputs,
    max_new_tokens=128,
    do_sample=False,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    num_beams=4,
    streamer=streamer
)
