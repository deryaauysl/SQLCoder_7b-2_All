# yeni.py  —  Windows / Transformers / 4-bit NF4 + CPU/SSD offload
import argparse
import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# opsiyonel: bitsandbytes varsa 4-bit kullanacağız
try:
    from transformers import BitsAndBytesConfig
    HAS_BNB = True
except Exception:
    HAS_BNB = False

PROMPT_FILE = "prompt.md"
METADATA_FILE = "metadata.sql"
MODEL_NAME = "defog/sqlcoder-7b-2"

def generate_prompt(question: str,
                    prompt_file: str = PROMPT_FILE,
                    metadata_file: str = METADATA_FILE) -> str:
    with open(prompt_file, "r", encoding="utf-8") as f:
        prompt_tpl = f.read()
    with open(metadata_file, "r", encoding="utf-8") as f:
        schema = f.read()
    return prompt_tpl.format(
        user_question=question,
        table_metadata_string=schema
    )

def load_model_and_tokenizer(model_name: str = MODEL_NAME, use_bnb4: bool = True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    kwargs = dict(
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    quant = None
    if use_bnb4 and device == "cuda":
        if not HAS_BNB:
            print("⚠️ bitsandbytes bulunamadı, 4-bit devre dışı (pip install -U bitsandbytes). CPU/FP32 veya CUDA/FP16 denenir.")
        else:
            # GTX 1650'de BF16 yok -> FP16 hesap tipi kullan
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            # 4 GB VRAM için otomatik yerleşim + CPU/SSD offload
            kwargs.update(
                dict(
                    quantization_config=quant,
                    device_map="auto",
                    max_memory={
                        0: "3600MiB",   # GPU için biraz boşluk bırak
                        "cpu": "6GiB"  # sistem RAM sınırı
                    },
                    offload_folder="offload"  # CPU/disk offload klasörü
                )
            )
            os.makedirs("offload", exist_ok=True)

    if quant is None:
        # CUDA yoksa ya da bnb yoksa normal yükle
        dtype = torch.float16 if device == "cuda" else torch.float32
        kwargs["torch_dtype"] = dtype

    mdl = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    mdl.eval()
    return tok, mdl

def postprocess_sql(text: str) -> str:
    # ```sql ... ``` varsa onu al; yoksa ilk ;'e kadar kırp
    m = re.search(r"```sql\s*(.*?)```", text, flags=re.S | re.I)
    sql = m.group(1).strip() if m else text.split("```")[0].split(";")[0].strip()
    if not sql.endswith(";"):
        sql += ";"
    return sql

def run_inference(question: str,
                  max_new_tokens: int = 160,
                  temperature: float = 0.0):
    print("Loading model & tokenizer…")
    tok, mdl = load_model_and_tokenizer(MODEL_NAME, use_bnb4=True)

    print("Building prompt…")
    prompt = generate_prompt(question)

    inputs = tok(prompt, return_tensors="pt")
    # device_map="auto" ile yüklenen modellerde .device her zaman tek bir cihazı göstermez
    # bu nedenle tensörleri doğrudan mdl.device'a taşımıyoruz; generate içinde dispatch edilecek.
    # ama güvenli olmak için eğer tek cihazsa taşıyalım:
    try:
        inputs = {k: v.to(mdl.device) for k, v in inputs.items()}  # bazı konfiglerde çalışır
    except Exception:
        pass  # device_map=auto + offload durumunda bırakmak daha güvenli

    print("Generating…")
    with torch.no_grad():
        out_ids = mdl.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else None,
            top_p=0.95,
            num_beams=1,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )

    full_text = tok.decode(out_ids[0], skip_special_tokens=True)
    print("\n" + "-" * 60)
    print(full_text)
    print("-" * 60)

    final_sql = postprocess_sql(full_text)
    print("Final SQL:\n" + final_sql)
    return final_sql

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Windows Transformers 4-bit SQLCoder inference")
    parser.add_argument("-q", "--question", required=True, help="User question")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    print("✅ CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        try:
            print("🖥️ CUDA device:", torch.cuda.get_device_name(0))
        except Exception:
            pass

    run_inference(
        question=args.question,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
