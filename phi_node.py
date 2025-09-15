from .base_llm_node import BaseLLMNode

class PhiLLMNode(BaseLLMNode):
    """Phi 系列模型節點 (Phi-3, Phi-4)"""
    
    @classmethod
    def INPUT_TYPES(cls):
        base_inputs = BaseLLMNode._common_input_types(
            "/workspace/ComfyUI/models/phi-3.5-mini",
            "What is the meaning of life? Provide a thoughtful response."
        )
        # Phi 3.5 Mini 特定優化: 128K context, 建議最大輸出 8K
        base_inputs["required"]["max_new_tokens"] = ("INT", {"default": 1024, "min": 1, "max": 8192})
        # 添加 Phi 特有的模板選項
        base_inputs["required"]["template_style"] = (
            ["phi_instruct", "phi_simple"], 
            {"default": "phi_instruct"}
        )
        return base_inputs

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("generated_text",)
    FUNCTION = "infer"
    CATEGORY = "MyNodes/LLM/Phi"

    def _build_prompt(self, system_prompt: str, user_prompt: str, template_style: str) -> str:
        """構建 Phi 系列的 prompt"""
        templates = {
            "phi_instruct": f"<|user|>\n{system_prompt}\n\n{user_prompt}<|end|>\n<|assistant|>",
            "phi_simple": f"{system_prompt}\n\n{user_prompt}\n\nAnswer:"
        }
        
        prompt = templates.get(template_style, templates["phi_instruct"])
        print(f"Using Phi template: {template_style}")
        return prompt

    def infer(self, prompt, system_prompt, model_id, template_style, max_new_tokens, temperature, seed,
              top_k=50, top_p=0.9, repetition_penalty=1.1, length_penalty=1.0, 
              no_repeat_ngram_size=3, num_beams=1, early_stopping=False, do_sample=True):
        try:
            # 載入模型
            model, tokenizer = self._load_model(model_id)
            
            # 構建 prompt
            full_prompt = self._build_prompt(system_prompt, prompt, template_style)
            print(f"Phi prompt preview: {full_prompt[:100]}...")
            
            # 生成文本
            result = self._generate(model, tokenizer, full_prompt, max_new_tokens, temperature, seed,
                                  top_k, top_p, repetition_penalty, length_penalty, 
                                  no_repeat_ngram_size, 0.0, num_beams, do_sample, early_stopping)
            
            return (result,)
            
        except Exception as e:
            return self._handle_error(e)