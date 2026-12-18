import sys, torch
from transformers import WhisperForConditionalGeneration
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
m = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small", revision="973afd24965f72e36ca33b3055d56a652f456b4d")
m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]))
set_peft_model_state_dict(m, torch.load(sys.argv[1])); m.save_pretrained(sys.argv[2]); print("saved", sys.argv[2])
