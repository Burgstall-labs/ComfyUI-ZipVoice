# ComfyUI-ZipVoice

Unofficial ComfyUI nodes for [ZipVoice](https://github.com/k2-fsa/ZipVoice) text-to-speech and voice cloning.

## Features

- **Native PyTorch Inference**: No `k2` or `lhotse` dependencies required
- **GPU Accelerated**: Runs on CUDA when available, falls back to CPU
- **Multi-Language Support**: Built-in language selection for 17+ languages via espeak
- **Support for Finetuned Models**: Load custom `.pt` checkpoints from local directories
- **Zero-Shot Voice Cloning**: Optional prompt text - clone voices without transcription
- **Auto-Download**: Automatically downloads official models from Hugging Face

## Installation

1. Clone this repo into `ComfyUI/custom_nodes/`:
   ```bash
   cd ComfyUI/custom_nodes/
   git clone https://github.com/Burgstall-labs/ComfyUI-ZipVoice.git
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Nodes

### ZipVoice Loader

Loads a ZipVoice model for inference.

| Parameter | Description |
|-----------|-------------|
| `model_name` | Select from auto-download options (`zipvoice`, `zipvoice_distill`) or local models in `ComfyUI/models/zipvoice/` |
| `tokenizer_type` | `emilia` (English/Chinese), `espeak` (multi-language), or `simple` (character-based) |
| `language` | Language code for espeak tokenizer (e.g., `fi` for Finnish, `en-us` for English) |

### ZipVoice Sampler

Generates speech from text using a loaded model.

| Parameter | Description |
|-----------|-------------|
| `model` | Connect from ZipVoice Loader |
| `text` | The text you want to synthesize |
| `speaker_audio` | Reference audio for voice cloning (AUDIO input) |
| `prompt_text` | *(Optional)* Transcription of the speaker audio. Leave empty for zero-shot mode |
| `speed` | Speech speed (default: 1.0, range: 0.5-2.0) |
| `guidance_scale` | Classifier-free guidance (default: 1.0, higher = more stable) |
| `t_shift` | Time shift for sampling quality (default: 0.5) |
| `num_step` | Number of diffusion steps (default: 16, more = higher quality) |
| `seed` | Random seed for reproducibility |

## Workflow Example

```
[Load Audio] ─────────────────────────────┐
                                          │
[ZipVoice Loader] ──► (model) ──► [ZipVoice Sampler] ──► (audio) ──► [Save Audio]
                                          │
                              [Text Input]─┘
```

## Local Model Setup

To use your own finetuned models:

1. Create a folder in `ComfyUI/models/zipvoice/YourModelName/`
2. Place these files in the folder:
   - `model.pt` or any `.pt` checkpoint file
   - `model.json` (model configuration)
   - `tokens.txt` (tokenizer vocabulary)

The loader will automatically detect and list your model in the dropdown.

## Supported Languages (espeak tokenizer)

| Code | Language |
|------|----------|
| `en-us` | English (US) |
| `en-gb` | English (UK) |
| `fi` | Finnish |
| `de` | German |
| `fr` | French |
| `es` | Spanish |
| `it` | Italian |
| `pt` | Portuguese |
| `nl` | Dutch |
| `pl` | Polish |
| `ru` | Russian |
| `sv` | Swedish |
| `no` | Norwegian |
| `da` | Danish |
| `zh` | Chinese |
| `ja` | Japanese |
| `ko` | Korean |

For more languages, see [espeak-ng language list](https://github.com/rhasspy/espeak-ng/blob/master/docs/languages.md).

## Credits

- [ZipVoice](https://github.com/k2-fsa/ZipVoice) by Xiaomi Corp / k2-fsa
- [Vocos](https://github.com/gemelo-ai/vocos) vocoder
