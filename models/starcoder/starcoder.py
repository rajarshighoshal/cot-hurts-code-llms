import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from models.basemodel import BaseModel

class StarCoderModel(BaseModel):
    def __init__(self, device):
        super().__init__(device, 'starcoder')
        self.model_name = "bigcode/santacoder"
        self.model = None
        self.tokenizer = None

    def load_model(self):
        print(f"Loading {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        
        # StarCoder doesn't always have a default pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        self.model.eval()

    def generate_response(self, prompt):
        # Access config parameters safely
        tokenizer_args = self.config.tokenizer.__dict__
        generate_args = self.config.generate.__dict__

        tokenized_prompt = self.tokenizer(prompt, **tokenizer_args).to(self.device)
        
        with torch.no_grad():
            outputs_tokens = self.model.generate(**tokenized_prompt, **generate_args)

        output = self.tokenizer.batch_decode(outputs_tokens, skip_special_tokens=True)
        return output