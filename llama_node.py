from .base_llm_node import BaseLLMNode

class LlamaLLMNode(BaseLLMNode):
    """Llama 系列模型節點 (Llama 2/3, Code Llama, Alpaca, Vicuna)"""
    
    @classmethod
    def INPUT_TYPES(cls):
        base_inputs = BaseLLMNode._common_input_types(
            "/workspace/ComfyUI/models/llama-2-7b-chat",
            "Tell me about machine learning and its applications."
        )
        # Llama 3.1 特定優化: 128K context, 建議最大輸出 8K
        base_inputs["required"]["max_new_tokens"] = ("INT", {"default": 1024, "min": 1, "max": 8192})
        # 添加 Llama 特有的模板選項
        base_inputs["required"]["template_style"] = (
            ["llama_instruct", "alpaca", "vicuna"], 
            {"default": "llama_instruct"}
        )
        return base_inputs

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("generated_text",)
    FUNCTION = "infer"
    CATEGORY = "MyNodes/LLM/Llama"

    def _build_prompt(self, system_prompt: str, user_prompt: str, template_style: str) -> str:
        """構建 Llama 系列的 prompt"""
        templates = {
            "llama_instruct": f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST]",
            "alpaca": f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{system_prompt}\n\n{user_prompt}\n\n### Response:\n",
            "vicuna": f"A chat between a curious user and an artificial assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.\n\n{system_prompt}\n\nUSER: {user_prompt}\nASSISTANT:"
        }
        
        prompt = templates.get(template_style, templates["llama_instruct"])
        print(f"Using Llama template: {template_style}")
        return prompt

    def infer(self, prompt, system_prompt, model_id, template_style, max_new_tokens, temperature, seed,
              top_k=50, top_p=0.9, repetition_penalty=1.1, length_penalty=1.0, 
              no_repeat_ngram_size=3, num_beams=1, early_stopping=False, do_sample=True):
        try:
            # 載入模型
            model, tokenizer = self._load_model(model_id)
            
            # 構建 prompt
            full_prompt = self._build_prompt(system_prompt, prompt, template_style)
            print(f"Llama prompt preview: {full_prompt[:100]}...")
            
            # 生成文本
            result = self._generate(model, tokenizer, full_prompt, max_new_tokens, temperature, seed,
                                  top_k, top_p, repetition_penalty, length_penalty, 
                                  no_repeat_ngram_size, 0.0, num_beams, do_sample, early_stopping)
            
            return (result,)
            
        except Exception as e:
            return self._handle_error(e)