import torch
import torchaudio
import os
import json
import folder_paths
from huggingface_hub import hf_hub_download
from vocos import Vocos

# Import from vendored core
from .zipvoice_core.models.zipvoice import ZipVoice
from .zipvoice_core.models.zipvoice_distill import ZipVoiceDistill
from .zipvoice_core.tokenizer.tokenizer import EmiliaTokenizer, EspeakTokenizer, SimpleTokenizer
from .zipvoice_core.utils.feature import VocosFbank
from .zipvoice_core.utils.infer import (
    add_punctuation,
    rms_norm,
    remove_silence,
)
from .zipvoice_core.utils.checkpoint import load_checkpoint

class ZipVoiceLoader:
    _model_paths = {}  # Class variable to store model paths
    
    @classmethod
    def INPUT_TYPES(s):
        # Define models directories - check multiple possible locations
        possible_dirs = [
            os.path.join(folder_paths.models_dir, "zipvoice"),
            "/home/juhoa/ComfyModels/models/zipvoice",  # User's custom models location
        ]
        
        # Create the default directory if it doesn't exist
        default_dir = os.path.join(folder_paths.models_dir, "zipvoice")
        if not os.path.exists(default_dir):
            try:
                os.makedirs(default_dir, exist_ok=True)
            except Exception:
                pass

        # Scan for existing model folders in all directories
        available_models = []
        model_paths = {}  # Store full paths for resolving later
        
        for models_dir in possible_dirs:
            if os.path.exists(models_dir):
                try:
                    for d in os.listdir(models_dir):
                        path = os.path.join(models_dir, d)
                        if os.path.isdir(path):
                             # Look for model.json and tokens.txt as strict requirements
                             if os.path.exists(os.path.join(path, "model.json")) and os.path.exists(os.path.join(path, "tokens.txt")):
                                 # Check for any .pt file
                                 pt_files = [f for f in os.listdir(path) if f.endswith(".pt")]
                                 if pt_files:
                                     # Use display name with source hint
                                     display_name = d
                                     if d not in [m.split(" ")[0] for m in available_models]:
                                         available_models.append(display_name)
                                         model_paths[display_name] = path
                except Exception as e:
                    print(f"Warning: Could not scan {models_dir}: {e}")
        
        # Store model_paths for later lookup
        ZipVoiceLoader._model_paths = model_paths
        
        # Add download options
        model_options = ["zipvoice (auto-download)", "zipvoice_distill (auto-download)"] + sorted(available_models)
        
        # Common espeak language codes
        languages = [
            "en-us",  # English (US)
            "en-gb",  # English (UK)
            "fi",     # Finnish
            "de",     # German
            "fr",     # French
            "es",     # Spanish
            "it",     # Italian
            "pt",     # Portuguese
            "nl",     # Dutch
            "pl",     # Polish
            "ru",     # Russian
            "sv",     # Swedish
            "no",     # Norwegian
            "da",     # Danish
            "zh",     # Chinese (Mandarin)
            "ja",     # Japanese
            "ko",     # Korean
        ]
        
        return {
            "required": {
                "model_name": (model_options,),
                "tokenizer_type": (["emilia", "espeak", "simple"],),
                "language": (languages,),
            }
        }

    RETURN_TYPES = ("ZIPVOICE_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "ZipVoice"

    def load_model(self, model_name, tokenizer_type, language):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        models_base_dir = os.path.join(folder_paths.models_dir, "zipvoice")
        
        # Handle Auto-Download Options
        if model_name.endswith("(auto-download)"):
            repo_id = "k2-fsa/ZipVoice"
            clean_name = model_name.split(" ")[0] # "zipvoice" or "zipvoice_distill"
            
            # For download, we use the cache standardly provided by HF
            model_dir_map = {
                "zipvoice": "zipvoice",
                "zipvoice_distill": "zipvoice_distill"
            }
            sub_dir = model_dir_map[clean_name]
            
            print(f"Downloading/Loading {clean_name} from HuggingFace...")
            try:
                model_ckpt = hf_hub_download(repo_id, filename=f"{sub_dir}/model.pt")
                model_config = hf_hub_download(repo_id, filename=f"{sub_dir}/model.json")
                token_file = hf_hub_download(repo_id, filename=f"{sub_dir}/tokens.txt")
            except Exception as e:
                raise RuntimeError(f"Failed to download models: {e}")
                
            model_type = clean_name
            
        else:
            # Handle Local Loading - use stored path from INPUT_TYPES
            if model_name in ZipVoiceLoader._model_paths:
                model_path = ZipVoiceLoader._model_paths[model_name]
            else:
                # Fallback to default location
                model_path = os.path.join(folder_paths.models_dir, "zipvoice", model_name)
            
            print(f"Loading local model from {model_path}...")
            
            # Find the checkpoint file
            if os.path.exists(os.path.join(model_path, "model.pt")):
                 model_ckpt = os.path.join(model_path, "model.pt")
            else:
                 # Find any .pt file
                 pt_files = [f for f in os.listdir(model_path) if f.endswith(".pt")]
                 if not pt_files:
                     raise RuntimeError(f"No .pt checkpoint found in {model_path}")
                 # Pick the largest file, usually the weights
                 pt_files.sort(key=lambda x: os.path.getsize(os.path.join(model_path, x)), reverse=True)
                 model_ckpt = os.path.join(model_path, pt_files[0])
                 print(f"Selected checkpoint: {model_ckpt}")

            model_config = os.path.join(model_path, "model.json")
            token_file = os.path.join(model_path, "tokens.txt")
            
            if not (os.path.exists(model_config) and os.path.exists(token_file)):
                raise RuntimeError(f"Model folder '{model_name}' is missing model.json or tokens.txt")
            
            model_type = "zipvoice" # Default fallback
            if "distill" in model_name.lower():
                 model_type = "zipvoice_distill"
        
        # Initialize Tokenizer based on type and language
        if tokenizer_type == "emilia":
            tokenizer = EmiliaTokenizer(token_file=token_file)
        elif tokenizer_type == "espeak":
            tokenizer = EspeakTokenizer(token_file=token_file, lang=language)
        else:  # simple
            tokenizer = SimpleTokenizer(token_file=token_file)
        
        print(f"Using tokenizer: {tokenizer_type}, language: {language}")

        # Load Model
        with open(model_config, "r") as f:
            config = json.load(f)
            
        # Filter out unknown keys from config
        valid_keys = {
            "fm_decoder_downsampling_factor", "fm_decoder_num_layers", "fm_decoder_cnn_module_kernel",
            "fm_decoder_feedforward_dim", "fm_decoder_num_heads", "fm_decoder_dim",
            "text_encoder_num_layers", "text_encoder_feedforward_dim", "text_encoder_cnn_module_kernel",
            "text_encoder_num_heads", "text_encoder_dim", "time_embed_dim", "text_embed_dim",
            "query_head_dim", "value_head_dim", "pos_head_dim", "pos_dim", "feat_dim",
            "vocab_size", "pad_id"
        }
        
        filtered_config = {k: v for k, v in config.items() if k in valid_keys}
            
        # Ensure all keys in config are preserved if they are valid, but also check if we missed any that Distill needs.
        # Actually, let's just make sure we are not filtering out keys that are actually present.
        # The error suggests they are MISSING from filtered_config.
        
        # Peek at checkpoint to correct vocab_size mismatch
        print(f"Peeking at checkpoint: {model_ckpt}")
        try:
             # Load checkpoint to check shapes and get config from checkpoint if needed
             ckpt_state = torch.load(model_ckpt, map_location="cpu", weights_only=False)
             
             # Some checkpoints store config values at top level (finetuned models)
             # Check if vocab_size is in checkpoint top-level and not in filtered_config
             if "vocab_size" in ckpt_state and "vocab_size" not in filtered_config:
                 print(f"Found vocab_size in checkpoint top-level: {ckpt_state['vocab_size']}")
                 filtered_config["vocab_size"] = ckpt_state["vocab_size"]
             
             # Also check for other missing config keys from checkpoint
             for key in ["feat_dim", "pad_id", "text_embed_dim", "time_embed_dim", 
                         "fm_decoder_dim", "fm_decoder_num_layers", "fm_decoder_downsampling_factor",
                         "fm_decoder_cnn_module_kernel", "fm_decoder_feedforward_dim", "fm_decoder_num_heads",
                         "text_encoder_dim", "text_encoder_num_layers", "text_encoder_feedforward_dim",
                         "text_encoder_cnn_module_kernel", "text_encoder_num_heads",
                         "query_head_dim", "value_head_dim", "pos_head_dim", "pos_dim"]:
                 if key in ckpt_state and key not in filtered_config:
                     print(f"Found {key} in checkpoint top-level: {ckpt_state[key]}")
                     filtered_config[key] = ckpt_state[key]
             
             # Also check embed.weight shape as a fallback
             state_dict = ckpt_state.get("model", ckpt_state)
             if isinstance(state_dict, dict):
                 embed_key = "embed.weight" if "embed.weight" in state_dict else "module.embed.weight"
                 if embed_key in state_dict:
                     embed_weight = state_dict[embed_key]
                     actual_vocab_size = embed_weight.shape[0]
                     config_vocab_size = filtered_config.get("vocab_size", 26)
                     
                     print(f"Checkpoint vocab_size from embed.weight: {actual_vocab_size}, Config vocab_size: {config_vocab_size}")
                     
                     if actual_vocab_size != config_vocab_size:
                         print(f"UPDATING vocab_size from {config_vocab_size} to {actual_vocab_size}")
                         filtered_config["vocab_size"] = actual_vocab_size
                         
             # Clean up
             del ckpt_state
        except Exception as e:
             print(f"Warning: Could not peek checkpoint for config adjustment: {e}")
             import traceback
             traceback.print_exc()

        if model_type == "zipvoice":
            model = ZipVoice(**filtered_config)
        else:
            model = ZipVoiceDistill(**filtered_config)
            
        # load_checkpoint handles key matching
        load_checkpoint(model_ckpt, model)
        model.to(device)
        model.eval()

        return ({
            "model": model,
            "tokenizer": tokenizer,
            "device": device,
            "model_name": model_name
        },)

class ZipVoiceSampler:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("ZIPVOICE_MODEL",),
                "text": ("STRING", {"multiline": True, "default": "Hello, this is a test of ZipVoice."}),
                "speaker_audio": ("AUDIO",),
                "speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0}),
                "guidance_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0}),
                "t_shift": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.1}),
                "num_step": ("INT", {"default": 16, "min": 1, "max": 64}),
                "seed": ("INT", {"default": 666, "min": 0, "max": 0xffffffffffffffff}),
            },
            "optional": {
                "prompt_text": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "ZipVoice"

    def generate(self, model, text, speaker_audio, speed, guidance_scale, t_shift, num_step, seed, prompt_text=""):
        zip_model = model["model"]
        tokenizer = model["tokenizer"]
        device = model["device"]
        model_name = model["model_name"]
        
        # Vocoder
        vocoder = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device)
        
        # Feature Extractor
        feature_extractor = VocosFbank(device=device).to(device)
        
        # Process prompt audio
        prompt_waveform = speaker_audio["waveform"]
        prompt_sr = speaker_audio["sample_rate"]
        
        target_sr = 24000
        if prompt_sr != target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=prompt_sr, new_freq=target_sr).to(prompt_waveform.device)
            prompt_waveform = resampler(prompt_waveform)
            
        if prompt_waveform.shape[1] > 1:
            prompt_waveform = torch.mean(prompt_waveform, dim=1, keepdim=True)
            
        # Iterate over batch if needed, but ComfyUI usually processes one at a time for simple nodes, 
        # or we return a batch. Let's handle single item for now as ZipVoice is typically single-sequence.
        # But speaker_audio could have batch > 1? Usually Load Audio returns batch=1.
        
        prompt_wav = prompt_waveform[0].to(device) # [1, samples]
        
        # Remove silences from prompt audio (critical for quality)
        # This matches the original infer_zipvoice.py behavior
        prompt_wav = remove_silence(prompt_wav, target_sr, only_edge=False, trail_sil=200)
        prompt_wav = prompt_wav.to(device)
        
        target_rms = 0.1
        prompt_wav, prompt_rms = rms_norm(prompt_wav, target_rms)
        
        # Extract features
        # extract expects (C, T) or (T)
        prompt_features = feature_extractor.extract(prompt_wav, sampling_rate=target_sr) 
        # Output is (Time, 100) or similar.
        # ZipVoice expects (Batch, Time, FeatDim)
        
        prompt_features = prompt_features.to(device)
        prompt_features = prompt_features.unsqueeze(0) * 0.1 # feat_scale defaults to 0.1
        prompt_features_lens = torch.tensor([prompt_features.size(1)], device=device)

        # Tokenize text and prompt text
        text = add_punctuation(text)
        
        # Handle optional prompt_text (zero-shot mode if empty)
        if prompt_text and prompt_text.strip():
            prompt_text = add_punctuation(prompt_text)
            prompt_tokens_str = tokenizer.texts_to_tokens([prompt_text])[0]
            prompt_tokens = tokenizer.tokens_to_token_ids([prompt_tokens_str])[0]
        else:
            # Zero-shot: use empty prompt tokens
            print("Zero-shot mode: No prompt text provided")
            prompt_tokens = []
        
        tokens_str = tokenizer.texts_to_tokens([text])[0]
        tokens = tokenizer.tokens_to_token_ids([tokens_str])[0]
        
        # Batch preparation
        # We process one item.
        batch_tokens = [tokens]
        batch_prompt_tokens = [prompt_tokens]
        
        batch_prompt_features = prompt_features # [1, T, F]
        batch_prompt_features_lens = prompt_features_lens
        
        torch.manual_seed(seed)
        
        # Inference - use parameters matching original infer_zipvoice.py
        with torch.no_grad():
            (
                pred_features,
                pred_features_lens,
                _, _
            ) = zip_model.sample(
                tokens=batch_tokens,
                prompt_tokens=batch_prompt_tokens,
                prompt_features=batch_prompt_features,
                prompt_features_lens=batch_prompt_features_lens,
                speed=speed,
                t_shift=t_shift,
                duration="predict",
                num_step=num_step,
                guidance_scale=guidance_scale,
            )
            
            # Postprocess
            pred_features = pred_features.permute(0, 2, 1) / 0.1 # [B, C, T]
            
            # Vocode
            wav = vocoder.decode(pred_features).squeeze(1).clamp(-1, 1)
            
            # Volume adjust
            if prompt_rms < target_rms:
                wav = wav * prompt_rms / target_rms
            
            # Add trailing silence to prevent cutoff (200ms)
            silence_samples = int(0.2 * target_sr)  # 200ms of silence
            silence = torch.zeros(wav.size(0), silence_samples, device=wav.device)
            wav = torch.cat([wav, silence], dim=-1)
                
        # Return audio
        # ComfyUI expects {"waveform": [B, C, T], "sample_rate": rate}
        # wav is [B, T]. We need [B, 1, T] if mono.
        wav = wav.unsqueeze(1)
        
        return ({"waveform": wav.cpu(), "sample_rate": target_sr},)

NODE_CLASS_MAPPINGS = {
    "ZipVoiceLoader": ZipVoiceLoader,
    "ZipVoiceSampler": ZipVoiceSampler
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZipVoiceLoader": "ZipVoice Loader",
    "ZipVoiceSampler": "ZipVoice Sampler"
}
