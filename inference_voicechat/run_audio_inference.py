"""AgentChat audio -> VoiceChat text, using local weights and the platform PPU.

The NVIDIA NeMo perception, fusion and decoding implementation is retained.
The platform's native Transformers Nemotron-H supplies the LLM implementation.
Only the auxiliary RNNT transcript decoder and the speech output branch are
omitted. No reference answers, reasoning or user text are supplied as inputs.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'inference_voicechat'
os.chdir(ROOT)
for key, folder in {
    'HF_HOME': 'hf', 'XDG_CACHE_HOME': 'xdg', 'TORCH_HOME': 'torch',
    'TRITON_CACHE_DIR': 'triton', 'TORCHINDUCTOR_CACHE_DIR': 'inductor',
    'TMPDIR': 'tmp', 'NLTK_DATA': 'nltk', 'MPLCONFIGDIR': 'matplotlib',
    'NUMBA_CACHE_DIR': 'numba',
}.items():
    directory = RUN / '.runtime-cache' / folder
    directory.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(directory)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, str(ROOT / 'Speech'))
from nemo_ppu_compat import install
install()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def load_model(device, report_path):
    import torch
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import NemotronHConfig, NemotronHForCausalLM
    import nemo.collections.speechlm2.models.duplex_stt_model as stt_module

    checkpoint = ROOT / 'models' / 'NVIDIA-NemotronLabs-VoiceChat-11B'
    cfg = json.loads((checkpoint / 'config.json').read_text())['model']['stt']
    config_path = RUN / 'runtime_assets' / 'VoiceChat-Nemotron-Native'
    cfg['exp_manager']['explicit_log_dir'] = str(RUN / 'model_logs')
    cfg['model'].update({
        'pretrained_llm': str(config_path), 'base_model_name': 'model',
        'embed_tokens_name': 'embeddings', 'cache_key': 'past_key_values',
        'pretrained_weights': False, 'pretrained_asr': '',
        'pretrained_s2s_model': '', 'pretrained_perception_from_s2s': None,
        'asr_branch_decode': False, 'rnnt_predict_user_text': False,
        'force_use_noise_augmentation': False, 'use_old_noise_aug': False,
        'use_nsynth_noise_aug': False, 'use_audio_aug': False,
        'use_room_ir_aug': False, 'use_mic_ir_aug': False, 'use_codec_aug': False,
        'use_nemo_text_norm': False, 'fc_log': False, 'debug_fc': False,
    })

    def build_native_meta(*args, **kwargs):
        config = NemotronHConfig.from_pretrained(config_path, local_files_only=True)
        config._attn_implementation = 'eager'
        with torch.device('meta'):
            return NemotronHForCausalLM(config)

    original_factory = stt_module.load_pretrained_hf
    stt_module.load_pretrained_hf = build_native_meta
    try:
        model = stt_module.DuplexSTTModel(cfg).eval()
    finally:
        stt_module.load_pretrained_hf = original_factory

    state = model.state_dict()
    started = time.monotonic()
    report = {'native_llm': True, 'source_prefix': 'stt_model.',
              'auxiliary_rnnt_loaded': False, 'tts_loaded': False,
              'function_head_loaded': True, 'device': str(device)}
    with safe_open(checkpoint / 'model.safetensors', framework='pt', device='cpu') as sf:
        keys = set(sf.keys())
        source_keys = {key[len('stt_model.'):] for key in keys if key.startswith('stt_model.')}
        missing = sorted(set(state) - source_keys)
        unused = sorted(source_keys - set(state))
        unexpected = [key for key in unused if not key.startswith(('rnnt_decoder.', 'rnnt_joint.'))]
        mismatches = [(key, list(t.shape), list(sf.get_slice('stt_model.' + key).get_shape()))
                      for key, t in state.items() if key in source_keys
                      and list(t.shape) != list(sf.get_slice('stt_model.' + key).get_shape())]
        report.update(missing=missing, unexpected=unexpected,
                      shape_mismatches=mismatches, omitted_auxiliary_keys=unused)
        write_json(report_path, report)
        if missing or unexpected or mismatches:
            raise RuntimeError('Strict STT checkpoint validation failed; see ' + str(report_path))
        del state
        for index, key in enumerate(sorted(model.state_dict())):
            tensor = sf.get_tensor('stt_model.' + key)
            # Float32 frontend remains on CPU, because the PPU FFT is not needed.
            frontend = key.startswith('perception.preprocessor.')
            target = 'cpu' if frontend else device
            dtype = torch.float32 if frontend else (torch.bfloat16 if tensor.is_floating_point() else tensor.dtype)
            set_module_tensor_to_device(model, key, target, value=tensor, dtype=dtype)
            del tensor
            if index % 100 == 0:
                print('LOAD_TENSOR', index, key, flush=True)
    pending = [key for key, value in list(model.named_parameters()) + list(model.named_buffers())
               if value.device.type == 'meta']
    if pending:
        raise RuntimeError('Uninitialized meta tensors: ' + repr(pending))
    # Move non-persistent buffers and update Lightning's cached device as well.
    # Keep the CPU frontend out of this move to retain its original float32 buffers.
    frontend = model.perception.preprocessor
    model.perception.preprocessor = torch.nn.Identity()
    model.to(device=device, dtype=torch.bfloat16)

    class CPUFrontend(torch.nn.Module):
        def __init__(self, frontend):
            super().__init__()
            self.frontend = frontend.cpu().float()
            self._sample_rate = frontend._sample_rate

        def forward(self, input_signal, length):
            with torch.autocast('cuda', enabled=False):
                features, lengths = self.frontend(input_signal=input_signal.cpu().float(), length=length.cpu())
            return features.to(device=device, dtype=torch.bfloat16), lengths.to(device)

    model.perception.preprocessor = CPUFrontend(frontend)
    model.requires_grad_(False)
    report.update(loaded=True, tensors_loaded=len(source_keys) - len(unused),
                  load_seconds=time.monotonic() - started,
                  gpu_allocated_bytes=torch.cuda.memory_allocated(device),
                  special_ids={'bos': model.text_bos_id, 'eos': model.text_eos_id, 'pad': model.text_pad_id})
    write_json(report_path, report)
    print('MODEL_READY', json.dumps(report), flush=True)
    gc.collect()
    return model


def infer_batch(model, rows, device, tail_seconds, max_steps, prompt):
    import soundfile as sf
    import torch
    import torchaudio
    from transformers import DynamicCache

    signals = []
    for row in rows:
        path = ROOT / row['audio_path']
        audio, sr = sf.read(path, dtype='float32', always_2d=True)
        waveform = torch.from_numpy(audio.mean(axis=1).copy())
        if sr != model.source_sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, model.source_sample_rate)
        signals.append(waveform)
    original_lengths = [len(x) for x in signals]
    pad = int(tail_seconds * model.source_sample_rate)
    lengths = torch.tensor([length + pad for length in original_lengths], device=device)
    audio = torch.zeros((len(rows), int(lengths.max().item())), dtype=torch.float32)
    for i, waveform in enumerate(signals):
        audio[i, :len(waveform)] = waveform
    prompt_ids = ([model.text_bos_id] + model.tokenizer.text_to_ids(prompt) + [model.text_eos_id]) if prompt else []
    prompt_tokens = torch.tensor([prompt_ids] * len(rows), device=device, dtype=torch.long) if prompt_ids else None
    prompt_lengths = torch.full((len(rows),), len(prompt_ids), device=device, dtype=torch.long) if prompt_ids else None
    started = time.monotonic()
    with torch.inference_mode():
        state = model._init_inference(audio, lengths, 0, None, prompt_tokens, prompt_lengths,
                                      sample_id=[row['id'] for row in rows])
        # Native HF Nemotron-H supports a recurrent state plus the attention KV cache.
        state['cache'] = DynamicCache(config=model.llm.config)
        state['use_cache'] = True
        state.update(temperature=0.0, top_p=1.0, repetition_penalty=1.0,
                     presence_penalty=0.0, _text_special_ids={model.text_pad_id, model.text_bos_id, model.text_eos_id})
        ans, state = model._step_zero(state)
        finished = [False] * len(rows)
        end_steps = [None] * len(rows)
        spoken = [False] * len(rows)
        audio_end = [len(prompt_ids) + math.ceil(length / model.source_sample_rate / model.lm_frame_duration_s)
                     for length in original_lengths]
        total_steps = min(state['T'], max_steps) if max_steps else state['T']
        special = {model.text_pad_id, model.text_bos_id, model.text_eos_id, state['sil_id']}
        for t in range(1, total_steps):
            ans = model._step_inference(t, state, ans, None)
            tokens = state['gen_text'][:, t].tolist()
            for i, token in enumerate(tokens):
                if token not in special:
                    spoken[i] = True
                if t >= audio_end[i] and spoken[i] and token == model.text_eos_id and not finished[i]:
                    finished[i] = True
                    end_steps[i] = t + 1
            if t % 100 == 0:
                print('DECODE_STEP', t, total_steps, 'seconds', round(time.monotonic() - started, 2), flush=True)
            if all(finished):
                break
        used_steps = t + 1
        outputs = []
        for i, row in enumerate(rows):
            end = end_steps[i] or min(int(state['lengths'][i]), used_steps)
            text_tokens = state['gen_text'][i, len(prompt_ids):end].tolist()
            clean_tokens = [token for token in text_tokens if token not in special]
            outputs.append({
                'id': row['id'], 'category': row['category'], 'audio_path': row['audio_path'],
                'input_modality': 'audio', 'prediction': model.tokenizer.ids_to_text(clean_tokens),
                'finish_reason': 'eos' if finished[i] else ('step_limit' if max_steps else 'audio_tail_limit'),
                'audio_seconds': original_lengths[i] / model.source_sample_rate,
                'tail_seconds': tail_seconds,
                'batch_seconds': time.monotonic() - started,
            })
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--manifest', default='data/AgentChat/audio_manifest.jsonl')
    parser.add_argument('--output', required=True)
    parser.add_argument('--ids', nargs='*')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--tail-seconds', type=float, default=30)
    parser.add_argument('--max-steps', type=int, default=0)
    parser.add_argument('--system-prompt', default='')
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT):
        parser.error('All outputs must be inside Full-Duplex')
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (ROOT / args.manifest).open()]
    selected_ids = set(args.ids) if args.ids else None
    rows = [row for index, row in enumerate(rows)
            if index % args.num_shards == args.shard_index and (selected_ids is None or row['id'] in selected_ids)]
    if args.limit:
        rows = rows[:args.limit]
    existing = {}
    if output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            existing[row['id']] = row
    rows = [row for row in rows if row['id'] not in existing]
    rows.sort(key=lambda row: row['duration_seconds'])
    if not rows:
        print('NO_PENDING_ROWS', flush=True)
        return
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(7)
    torch.cuda.set_device(args.device)
    model = load_model(args.device, output.with_suffix('.load.json'))
    completed = len(existing)
    started = time.monotonic()
    with output.open('a', buffering=1) as file:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            result = infer_batch(model, batch, args.device, args.tail_seconds, args.max_steps, args.system_prompt)
            for item in result:
                file.write(json.dumps(item, ensure_ascii=False) + '\n')
                completed += 1
                print('PREDICTION', item['id'], repr(item['prediction']), item['finish_reason'], flush=True)
            file.flush()
            write_json(output.with_suffix('.status.json'), {
                'completed': completed, 'remaining': len(rows) - start - len(batch),
                'elapsed_seconds': time.monotonic() - started, 'args': vars(args),
                'gpu_allocated_bytes': torch.cuda.memory_allocated(args.device),
                'gpu_peak_bytes': torch.cuda.max_memory_allocated(args.device),
            })


if __name__ == '__main__':
    main()
