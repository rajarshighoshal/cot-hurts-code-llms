import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration
from models.basemodel import BaseModel


class CodeT5Model(BaseModel):
    def __init__(self, device):
        super().__init__(device, 'codet5')
        self.model_name = "Salesforce/codet5-base"
        self.model = None
        self.tokenizer = None

    def load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )

        # for analysis and testing
        self.model.eval()

    def generate_response(self, prompts):
        
        tokenized_prompts = self.tokenizer(prompts, **self.config['tokenizer'])

        with torch.no_grad():
            generated_ids = self.model.generate(
                **tokenized_prompts,
                **self.config['generate']
            )

        outputs = self.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )

        return outputs
