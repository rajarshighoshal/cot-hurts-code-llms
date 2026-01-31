import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from models.basemodel import BaseModel
from transformer_lens import HookedTransformer


class CodeLlamaModel(BaseModel):
    def __init__(self, device):
        super().__init__(device, 'codellama')
        self.model_name = "codellama/CodeLlama-7b-hf"
        self.model = None
        self.tokenizer = None

    def load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        # For analysis and testing
        self.model.eval()

    # Run with single prompt to avoid OOM issue
    def generate_response(self, prompt):
        tokenized_prompt = self.tokenizer(prompt, **self.config.tokenizer.__dict__).to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **tokenized_prompt,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **self.config.generate.__dict__
            )

        return output, tokenized_prompt


class CodeLlamaWithTransformerLens():
    def __init__(self, device):
        self.model_name = "codellama/CodeLlama-7b-hf"
        self.model = None
        self.device = device

    def load_model(self):
        self.model = HookedTransformer.from_pretrained(self.model_name, device=self.device)

    def generate_response_with_transformer(self, decoded_seq):
        tokenized_seq = self.model.to_tokens(decoded_seq)
        logits, caches = self.model.run_with_cache(tokenized_seq)
        return logits, caches
