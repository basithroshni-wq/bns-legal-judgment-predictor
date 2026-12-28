import importlib.util
import json
import re
from typing import Any, Callable, Dict, Optional, Tuple


class LLMProvider:
    """
    Factory helper providing strictly 100% local and open-weight LLM extractors.
    Zero commercial cloud APIs. Supports error-proof in-process HuggingFace models
    (Kaggle GPU / local CPU) and air-gapped localhost Ollama.
    """

    SYSTEM_PROMPT = """You are an expert Indian criminal law analyst. Extract structured crime ingredients from the FIR narrative.
Return ONLY a single valid JSON object with these exact keys:
- "weapon_type": one of ["sharp_axe", "sharp_sword_dagger", "knife", "firearm_pistol", "blunt_heavy", "iron_rod", "wooden_lathi", "motor_vehicle", "acid", "kerosene_fire", "poison_toxic", "ligature", "other", "none"]
- "weapon_category": one of ["sharp", "firearm", "blunt", "vehicle", "chemical", "fire", "ligature", "other", "none"]
- "weapon_raw": exact weapon phrase from FIR or null
- "injury_severity": one of ["fatal_brain_damage", "fatal_burns", "fatal_gunshot", "fatal_asphyxia", "fatal_poisoning", "fatal_trauma", "bone_fracture_grievous", "critical_penetrating", "burn_nonfatal", "minor_superficial", "none"]
- "injury_raw": exact injury phrase from FIR or null
- "death_caused": boolean (true ONLY if victim died; false if victim survived or only received a death threat)
- "victim_age": integer or null
- "victim_gender": one of ["male", "female", "other", "unknown"] (infer from name if clear, e.g. Ajay->male, Ananya->female)
- "intent_premeditated": boolean (true or false; false for sudden quarrel, drunk/rash driving, or street brawl)
- "num_accused": integer (at least 1; mob=6, gang=5)
- "prior_convictions": integer (0 if unknown)
- "plea_entered": one of ["guilty", "not_guilty"]
- "delay_days": integer (0 if unknown)
- "property_value": number in INR (1 lakh = 100000, 1 crore = 10000000; 0.0 if none)
- "intoxicated": boolean (true or false)
- "offence_tags": array of applicable tags from ["fraud_deception", "forgery", "theft_snatching", "robbery_extortion", "trespass", "abduction_kidnapping", "dowry_cruelty", "sexual_assault", "criminal_intimidation", "defamation", "negligent_driving", "intoxication", "cyber_offence", "arson_fire"]
- "evidence_spans": object mapping field names to SHORT VERBATIM QUOTES copied word-for-word from the FIR (NEVER put "True", "False", "none", or enum names in evidence_spans!)

Indian legal terms: farsa/kulhari=sharp_axe, katta/tamancha=firearm_pistol, sariya=iron_rod, danda/lathi=wooden_lathi, chhaku=knife, tezaab=acid, celphos=poison_toxic, dupatta=ligature.

Example FIR: "Two men waited in ambush and shot Ramesh (35) with a desi katta; he survived surgery."
Example JSON:
{"weapon_type":"firearm_pistol","weapon_category":"firearm","weapon_raw":"desi katta","injury_severity":"critical_penetrating","injury_raw":null,"death_caused":false,"victim_age":35,"victim_gender":"male","intent_premeditated":true,"num_accused":2,"prior_convictions":0,"plea_entered":"not_guilty","delay_days":0,"property_value":0.0,"intoxicated":false,"offence_tags":[],"evidence_spans":{"weapon_type":"shot Ramesh (35) with a desi katta","death_caused":"he survived surgery","intent_premeditated":"waited in ambush"}}

Output ONLY valid JSON, with no extra explanation."""

    @staticmethod
    def extract_json_from_text(text: str) -> Dict[str, Any]:
        """
        Robustly parses the first or last valid JSON dictionary from generated LLM text,
        handling markdown fences and trailing commentary cleanly.
        """
        if not text:
            return {}

        cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
        decoder = json.JSONDecoder()

        # Scan for valid JSON dicts; prefer the most complete/last valid JSON object
        candidates = []
        idx = 0
        while idx < len(cleaned):
            brace_pos = cleaned.find("{", idx)
            if brace_pos == -1:
                break
            try:
                obj, end_idx = decoder.raw_decode(cleaned, brace_pos)
                if isinstance(obj, dict):
                    candidates.append(obj)
                idx = end_idx
            except json.JSONDecodeError:
                idx = brace_pos + 1

        if candidates:
            return candidates[-1]
        return {}

    @staticmethod
    def load_huggingface_safe(
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: Optional[str] = None,
        load_in_4bit: bool = True,
        max_new_tokens: int = 450,
    ) -> Tuple[Optional[Callable[[str], Dict[str, Any]]], Dict[str, Any]]:
        """
        Safely loads an open-weight HuggingFace model directly in-process.
        Auto-detects Kaggle/local CUDA GPUs, handles optional 4-bit quantization
        with automatic FP16/CPU fallbacks, and never crashes on missing packages
        or offline network errors.

        Returns:
            (extractor_callable_or_None, status_dict)
        """
        status: Dict[str, Any] = {
            "loaded": False,
            "model_id": model_id,
            "device": "cpu",
            "quantized_4bit": False,
            "error": None,
        }

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            status["error"] = f"Missing required library (torch/transformers): {exc}"
            return None, status

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        status["device"] = device

        has_accelerate = importlib.util.find_spec("accelerate") is not None
        has_bnb = importlib.util.find_spec("bitsandbytes") is not None

        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
        except Exception as exc:
            status["error"] = (
                f"Failed to download/load tokenizer for '{model_id}': {exc}. "
                "If on Kaggle, verify 'Internet' is enabled in Notebook Settings."
            )
            return None, status

        model = None
        last_err = None

        # Strategy 1: 4-bit quantization on CUDA (for 3B/7B/8B models on Kaggle T4)
        if device == "cuda" and load_in_4bit and has_bnb and has_accelerate:
            try:
                from transformers import BitsAndBytesConfig

                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    quantization_config=bnb_config,
                    device_map="auto",
                )
                status["quantized_4bit"] = True
            except Exception as exc:
                last_err = exc
                model = None

        # Strategy 2: FP16 on CUDA (standard T4/P100 GPU)
        if model is None and device == "cuda":
            try:
                kwargs: Dict[str, Any] = {"torch_dtype": torch.float16}
                if has_accelerate:
                    kwargs["device_map"] = "auto"
                model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
                if not has_accelerate:
                    model = model.to("cuda")
            except Exception as exc:
                last_err = exc
                model = None

        # Strategy 3: CPU fallback (or explicit CPU execution)
        if model is None:
            try:
                cpu_kwargs: Dict[str, Any] = {"torch_dtype": torch.float32}
                if has_accelerate:
                    cpu_kwargs["low_cpu_mem_usage"] = True
                model = AutoModelForCausalLM.from_pretrained(model_id, **cpu_kwargs).to("cpu")
                status["device"] = "cpu"
                status["quantized_4bit"] = False
            except Exception as exc:
                status["error"] = f"Failed to load model weights for '{model_id}': {exc} (prior attempt: {last_err})"
                return None, status

        model.eval()
        status["loaded"] = True

        def hf_extractor(fir_text: str) -> Dict[str, Any]:
            # Truncate overly long FIR texts safely to stay within context window
            trimmed_fir = fir_text[:3500]
            messages = [
                {"role": "system", "content": LLMProvider.SYSTEM_PROMPT},
                {"role": "user", "content": f"Extract crime ingredients JSON from this FIR:\n{trimmed_fir}"},
            ]

            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                prompt_text = (
                    f"{LLMProvider.SYSTEM_PROMPT}\n\n"
                    f"FIR:\n{trimmed_fir}\n\nJSON Output:\n"
                )

            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            )

            target_device = next(model.parameters()).device
            inputs = {k: v.to(target_device) for k, v in inputs.items()}
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )

            # Decode strictly newly generated tokens (never re-reading the prompt schema)
            new_tokens = output_ids[0][input_len:]
            gen_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            return LLMProvider.extract_json_from_text(gen_text)

        return hf_extractor, status

    @staticmethod
    def get_huggingface_pipeline(
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: Optional[str] = None,
        load_in_4bit: bool = True,
    ) -> Callable[[str], Dict[str, Any]]:
        """
        Loads an open-weight HuggingFace model directly in-process.
        Raises RuntimeError with an actionable message if loading fails.
        """
        extractor, status = LLMProvider.load_huggingface_safe(
            model_id=model_id, device=device, load_in_4bit=load_in_4bit
        )
        if extractor is None:
            raise RuntimeError(status.get("error") or f"Failed to load HuggingFace model {model_id}")
        return extractor

    @staticmethod
    def get_ollama_client(
        model: str = "llama3:8b",
        host: str = "http://localhost:11434"
    ) -> Callable[[str], Dict[str, Any]]:
        """Connects strictly to a local, air-gapped Ollama server on localhost."""
        import requests

        def ollama_extractor(fir_text: str) -> Dict[str, Any]:
            resp = requests.post(
                f"{host.rstrip('/')}/api/generate",
                json={
                    "model": model,
                    "system": LLMProvider.SYSTEM_PROMPT,
                    "prompt": f"FIR Narrative:\n{fir_text[:3500]}",
                    "format": "json",
                    "stream": False,
                },
                timeout=30,
            )
            resp.raise_for_status()
            raw_text = resp.json().get("response", "{}")
            return LLMProvider.extract_json_from_text(raw_text)

        return ollama_extractor

    @staticmethod
    def get_ollama_text_client(
        model: str = "llama3:8b",
        host: str = "http://localhost:11434",
    ) -> Callable[[str], str]:
        """Free-form local Ollama text client for grounded narrative legal summarisation."""
        import requests

        def ollama_text(prompt: str) -> str:
            resp = requests.post(
                f"{host.rstrip('/')}/api/generate",
                json={"model": model, "prompt": prompt[:4000], "stream": False},
                timeout=45,
            )
            resp.raise_for_status()
            return str(resp.json().get("response", "")).strip()

        return ollama_text
