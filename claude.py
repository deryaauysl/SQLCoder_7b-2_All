import torch
import argparse
import gc
import os
import psutil
import time
import signal
import sys
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    AutoConfig,
)

class TimeoutHandler:
    def __init__(self, timeout_seconds):
        self.timeout_seconds = timeout_seconds
        self.timed_out = False
    
    def timeout_handler(self, signum, frame):
        self.timed_out = True
        print(f"\n❌ Loading timeout after {self.timeout_seconds} seconds!")
        raise TimeoutError(f"Model loading exceeded {self.timeout_seconds} seconds")
    
    def __enter__(self):
        signal.signal(signal.SIGALRM, self.timeout_handler)
        signal.alarm(self.timeout_seconds)
        return self
    
    def __exit__(self, type, value, traceback):
        signal.alarm(0)

class SQLCoderInference:
    def __init__(self, model_name="defog/sqlcoder-7b-2"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.loading_strategy = None
        
    def get_system_info(self):
        """Get system memory information"""
        ram_gb = psutil.virtual_memory().total / (1024**3)
        
        gpu_info = {}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # Clear any residual memory
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            gpu_memory_gb = gpu_memory / (1024**3)
            gpu_free = gpu_memory - torch.cuda.memory_allocated(0)
            gpu_free_gb = gpu_free / (1024**3)
            gpu_info = {
                'total': gpu_memory_gb,
                'free': gpu_free_gb,
                'name': torch.cuda.get_device_name(0)
            }
        
        return ram_gb, gpu_info
    
    def create_loading_strategies(self):
        """Create multiple SQLCoder-7B specific loading strategies"""
        ram_gb, gpu_info = self.get_system_info()
        
        strategies = []
        
        print(f"System RAM: {ram_gb:.1f}GB")
        if gpu_info:
            print(f"GPU: {gpu_info['name']}")
            print(f"GPU Memory: {gpu_info['total']:.1f}GB")
        
        # Strategy 1: Ultra-conservative GPU loading
        if gpu_info and gpu_info['total'] >= 3.5:
            strategies.append({
                'name': 'ultra_conservative_gpu',
                'desc': 'Ultra-conservative GPU loading with minimal memory usage',
                'config': {
                    'load_in_4bit': True,
                    'bnb_4bit_quant_type': 'nf4',
                    'bnb_4bit_use_double_quant': False,  # Disable to save memory
                    'bnb_4bit_compute_dtype': torch.float16,
                },
                'device_map': {0: "2GB", "cpu": "3GB"},
                'extra_kwargs': {
                    'low_cpu_mem_usage': True,
                    'torch_dtype': torch.float16,
                    'use_cache': False,
                }
            })
        
        # Strategy 2: Sequential loading (load to CPU first, then move)
        strategies.append({
            'name': 'sequential_loading',
            'desc': 'Load to CPU first, then move layers to GPU',
            'config': {
                'load_in_4bit': True,
                'bnb_4bit_quant_type': 'nf4',
                'bnb_4bit_use_double_quant': True,
                'bnb_4bit_compute_dtype': torch.float16,
            },
            'device_map': {"": "cpu"},  # Start with CPU
            'extra_kwargs': {
                'low_cpu_mem_usage': True,
                'torch_dtype': torch.float32,  # CPU works better with float32
                'use_cache': False,
            }
        })
        
        # Strategy 3: Layer-by-layer loading with minimal config
        if gpu_info:
            strategies.append({
                'name': 'minimal_hybrid',
                'desc': 'Minimal hybrid configuration',
                'config': {
                    'load_in_8bit': True,  # Sometimes 8bit works better than 4bit
                    'llm_int8_threshold': 6.0,
                },
                'device_map': {0: "3GB", "cpu": "2GB"},
                'extra_kwargs': {
                    'low_cpu_mem_usage': True,
                    'torch_dtype': torch.float16,
                }
            })
        
        # Strategy 4: Pure CPU with optimizations (last resort)
        strategies.append({
            'name': 'optimized_cpu',
            'desc': 'CPU-only with maximum optimizations',
            'config': {
                'load_in_4bit': True,
                'bnb_4bit_quant_type': 'nf4',
                'bnb_4bit_compute_dtype': torch.float32,  # CPU prefers float32
            },
            'device_map': {"": "cpu"},
            'extra_kwargs': {
                'low_cpu_mem_usage': True,
                'torch_dtype': torch.float32,
                'use_cache': False,
                'attn_implementation': "eager",  # More stable than flash
            }
        })
        
        return strategies
    
    def load_with_timeout(self, strategy, timeout_seconds=120):
        """Load model with timeout to prevent hanging"""
        print(f"\n🚀 Trying strategy: {strategy['name']}")
        print(f"📋 Description: {strategy['desc']}")
        print(f"⏰ Timeout: {timeout_seconds} seconds")
        
        try:
            # Clear memory
            self.cleanup()
            
            # Setup quantization config
            quant_config = BitsAndBytesConfig(**strategy['config'])
            device_map = strategy['device_map']
            extra_kwargs = strategy['extra_kwargs']
            
            print(f"🔧 Quantization: {strategy['config']}")
            print(f"🗺️  Device map: {device_map}")
            
            start_time = time.time()
            
            # For Windows, we can't use signal, so we'll try a different approach
            if os.name == 'nt':  # Windows
                return self.load_windows_safe(quant_config, device_map, extra_kwargs, timeout_seconds)
            else:  # Unix-like systems
                with TimeoutHandler(timeout_seconds):
                    return self.load_with_config(quant_config, device_map, extra_kwargs)
                    
        except TimeoutError:
            print(f"❌ Strategy {strategy['name']} timed out after {timeout_seconds}s")
            return False
        except Exception as e:
            print(f"❌ Strategy {strategy['name']} failed: {str(e)}")
            return False
    
    def load_windows_safe(self, quant_config, device_map, extra_kwargs, timeout_seconds):
        """Windows-safe loading without signal handling"""
        import threading
        import queue
        
        result_queue = queue.Queue()
        exception_queue = queue.Queue()
        
        def load_worker():
            try:
                model = self.load_with_config(quant_config, device_map, extra_kwargs)
                result_queue.put(model)
            except Exception as e:
                exception_queue.put(e)
        
        # Start loading in separate thread
        load_thread = threading.Thread(target=load_worker)
        load_thread.daemon = True
        load_thread.start()
        
        # Monitor progress with timeout
        start_time = time.time()
        while load_thread.is_alive():
            elapsed = time.time() - start_time
            
            if elapsed > timeout_seconds:
                print(f"❌ Loading timed out after {timeout_seconds} seconds")
                return False
            
            if elapsed % 10 == 0:  # Print every 10 seconds
                print(f"⏱️  Loading... {elapsed:.0f}s elapsed")
            
            time.sleep(1)
        
        # Check results
        if not exception_queue.empty():
            raise exception_queue.get()
        
        if not result_queue.empty():
            success = result_queue.get()
            return success
        
        return False
    
    def load_with_config(self, quant_config, device_map, extra_kwargs):
        """Load model with given configuration"""
        kwargs = {
            'quantization_config': quant_config,
            'device_map': device_map,
            'trust_remote_code': True,
            **extra_kwargs
        }
        
        print("📥 Starting model loading...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **kwargs
        )
        
        print("✅ Model loaded successfully!")
        
        # Verify model
        param = next(self.model.parameters())
        print(f"📍 Model device: {param.device}")
        print(f"🔢 Model dtype: {param.dtype}")
        
        # Try to optimize model after loading
        if hasattr(self.model, 'eval'):
            self.model.eval()
        
        return True
    
    def load_model(self):
        """Load model by trying different strategies with timeouts"""
        print("📚 Loading tokenizer...")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            print("✅ Tokenizer loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load tokenizer: {e}")
            return False
        
        # Get strategies
        strategies = self.create_loading_strategies()
        
        print(f"\n📋 Available strategies for SQLCoder-7B-2:")
        for i, strategy in enumerate(strategies, 1):
            print(f"{i}. {strategy['name']}: {strategy['desc']}")
        
        # Try each strategy with progressively longer timeouts
        timeouts = [60, 120, 240, 300]  # 1min, 2min, 4min, 5min
        
        for i, strategy in enumerate(strategies):
            timeout = timeouts[min(i, len(timeouts)-1)]
            
            print(f"\n🎯 Attempt {i+1}/{len(strategies)}")
            if self.load_with_timeout(strategy, timeout):
                self.loading_strategy = strategy['name']
                print(f"🎉 Success with strategy: {strategy['name']}")
                return True
            
            print(f"💔 Strategy {strategy['name']} failed, trying next...")
        
        print("❌ All strategies failed!")
        print("\n💡 Troubleshooting suggestions:")
        print("1. Close all other applications to free more RAM")
        print("2. Restart your computer to clear memory")
        print("3. Try running with administrator privileges")
        print("4. Check if antivirus is interfering with model loading")
        
        return False
    
    def generate_prompt(self, question, prompt_file="prompt.md", metadata_file="metadata.sql"):
        """Generate prompt from template files"""
        try:
            with open(prompt_file, "r", encoding='utf-8') as f:
                prompt = f.read()
            
            with open(metadata_file, "r", encoding='utf-8') as f:
                table_metadata_string = f.read()

            formatted_prompt = prompt.format(
                user_question=question, 
                table_metadata_string=table_metadata_string
            )
            return formatted_prompt
            
        except FileNotFoundError as e:
            print(f"❌ File not found: {e}")
            return None
        except Exception as e:
            print(f"❌ Error generating prompt: {e}")
            return None
    
    def generate_sql(self, question, prompt_file="prompt.md", metadata_file="metadata.sql"):
        """Generate SQL query from question"""
        if self.model is None or self.tokenizer is None:
            print("📱 Model not loaded. Loading now...")
            if not self.load_model():
                return "ERROR: Failed to load SQLCoder-7B-2 model"
        
        # Generate prompt
        prompt = self.generate_prompt(question, prompt_file, metadata_file)
        if prompt is None:
            return "ERROR: Could not generate prompt"
        
        print(f"\n🤖 Generating SQL using SQLCoder-7B-2 with strategy: {self.loading_strategy}")
        
        try:
            # Conservative generation parameters
            max_length = 1024 if "cpu" not in self.loading_strategy else 512
            max_new_tokens = 150 if "cpu" not in self.loading_strategy else 75
            
            inputs = self.tokenizer(
                prompt, 
                return_tensors="pt", 
                truncation=True, 
                max_length=max_length,
                padding=True
            )
            
            # Move to model device
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            print("⚡ Generating SQL query...")
            start_time = time.time()
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    length_penalty=1.0,
                    use_cache=True,
                )
            
            generation_time = time.time() - start_time
            print(f"⏱️  Generation completed in {generation_time:.2f} seconds")
            
            # Decode response
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            sql_query = self.extract_sql_from_response(generated_text, prompt)
            
            print("✅ Generated SQL:")
            print("-" * 60)
            print(sql_query)
            print("-" * 60)
            
            return sql_query
            
        except torch.cuda.OutOfMemoryError:
            print("❌ GPU OOM! Trying fallback generation...")
            return self.generate_with_fallback(question, prompt_file, metadata_file)
            
        except Exception as e:
            print(f"❌ Generation error: {e}")
            return f"ERROR: {str(e)}"
    
    def generate_with_fallback(self, question, prompt_file, metadata_file):
        """Fallback generation with minimal parameters"""
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            prompt = self.generate_prompt(question, prompt_file, metadata_file)
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            print("🔄 Generating with fallback parameters...")
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, 
                    max_new_tokens=50, 
                    do_sample=False,
                    use_cache=False
                )
            
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return self.extract_sql_from_response(generated_text, prompt)
            
        except Exception as e:
            return f"ERROR: Fallback generation failed - {str(e)}"
    
    def extract_sql_from_response(self, generated_text, prompt):
        """Extract SQL query from model response"""
        try:
            # Remove input prompt
            response_only = generated_text[len(prompt):].strip()
            
            # Look for SQL in response
            if "[SQL]" in response_only:
                sql_part = response_only.split("[SQL]")[1]
            else:
                sql_part = response_only
            
            # Clean up
            sql_query = sql_part.strip()
            
            # Remove code blocks
            if "```" in sql_query:
                parts = sql_query.split("```")
                for part in parts:
                    if any(keyword in part.upper() for keyword in ["SELECT", "INSERT", "UPDATE", "DELETE"]):
                        sql_query = part.strip()
                        break
            
            # Clean lines
            lines = sql_query.split('\n')
            clean_lines = []
            for line in lines:
                line = line.strip()
                if line and not line.startswith(('--', '#')):
                    clean_lines.append(line)
            
            sql_query = ' '.join(clean_lines).strip()
            
            # Ensure semicolon
            if sql_query and not sql_query.endswith(';'):
                sql_query += ';'
            
            # Handle "I do not know" responses
            if not sql_query or any(phrase in sql_query.lower() for phrase in 
                                  ["i do not know", "cannot", "unable to", "not possible"]):
                return "I do not know"
            
            return sql_query
            
        except Exception as e:
            print(f"❌ SQL extraction error: {e}")
            return "ERROR: Could not extract SQL"
    
    def cleanup(self):
        """Clean up memory thoroughly"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer  
            self.tokenizer = None
        
        # Aggressive cleanup
        gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description="SQLCoder-7B-2 with timeout-based loading")
    parser.add_argument("-q", "--question", type=str, required=True, help="Question to generate SQL for")
    parser.add_argument("--prompt", type=str, default="prompt.md", help="Prompt template file")
    parser.add_argument("--metadata", type=str, default="metadata.sql", help="Database metadata file")
    
    args = parser.parse_args()
    
    print("🚀 Starting SQLCoder-7B-2 inference with timeout protection...")
    print("📌 Model: defog/sqlcoder-7b-2")
    
    sql_coder = SQLCoderInference()
    
    try:
        result = sql_coder.generate_sql(args.question, args.prompt, args.metadata)
        
        print("\n🎯 Final SQL Query:")
        print("=" * 60)
        print(result)
        print("=" * 60)
        
        # Show performance info
        if sql_coder.loading_strategy:
            print(f"\n📊 Used strategy: {sql_coder.loading_strategy}")
            print("💡 For better performance, consider:")
            print("   - Upgrading to RTX 3060 (8GB VRAM) or better")
            print("   - Increasing system RAM to 16GB+")
        
    except KeyboardInterrupt:
        print("\n⏹️  Interrupted by user")
        print("🧹 Cleaning up...")
        sql_coder.cleanup()
    except Exception as e:
        print(f"💥 Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        sql_coder.cleanup()
        print("✅ Cleanup completed")


if __name__ == "__main__":
    main()