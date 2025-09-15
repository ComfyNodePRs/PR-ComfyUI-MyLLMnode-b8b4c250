from .base_llm_node import BaseLLMNode

class MistralLLMNode(BaseLLMNode):
    """Mistral 系列模型節點 (Mistral 7B, Mixtral)"""
    
    @classmethod
    def INPUT_TYPES(cls):
        base_inputs = BaseLLMNode._common_input_types(
            "/workspace/ComfyUI/models/mistral-7b-instruct",
            "Explain quantum computing and its potential applications."
        )
        # Mistral 7B 特定優化: 32K context, 建議最大輸出 4K
        base_inputs["required"]["max_new_tokens"] = ("INT", {"default": 512, "min": 1, "max": 4096})
        # 添加 Mistral 特有的模板選項
        base_inputs["required"]["template_style"] = (
            ["mistral_instruct", "mistral_simple"], 
            {"default": "mistral_instruct"}
        )
        return base_inputs

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("generated_text",)
    FUNCTION = "infer"
    CATEGORY = "MyNodes/LLM/Mistral"

    def _build_prompt(self, system_prompt: str, user_prompt: str, template_style: str) -> str:
        """構建 Mistral 系列的 prompt"""
        templates = {
            "mistral_instruct": f"<s>[INST] {system_prompt}\n\n{user_prompt} [/INST]",
            "mistral_simple": f"{system_prompt}\n\n{user_prompt}\n\nResponse:"
        }
        
        prompt = templates.get(template_style, templates["mistral_instruct"])
        print(f"Using Mistral template: {template_style}")
        return prompt

    def infer(self, prompt, system_prompt, model_id, template_style, max_new_tokens, temperature, seed,
              top_k=50, top_p=0.9, repetition_penalty=1.1, length_penalty=1.0, 
              no_repeat_ngram_size=3, num_beams=1, early_stopping=False, do_sample=True):
        try:
            # 載入模型
            model, tokenizer = self._load_model(model_id)
            
            # 構建 prompt
            full_prompt = self._build_prompt(system_prompt, prompt, template_style)
            print(f"Mistral prompt preview: {full_prompt[:100]}...")
            
            # 生成文本
            result = self._generate(model, tokenizer, full_prompt, max_new_tokens, temperature, seed,
                                  top_k, top_p, repetition_penalty, length_penalty, 
                                  no_repeat_ngram_size, 0.0, num_beams, do_sample, early_stopping)
            
            return (result,)
            
        except Exception as e:
            return self._handle_error(e)