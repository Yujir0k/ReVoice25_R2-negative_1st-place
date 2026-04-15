import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
import torchaudio
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Keep behavior stable for environments where torch.compile may cause issues.
os.environ.setdefault("PYTORCH_DISABLE_COMPILE", "1")
torch._dynamo.config.disable = True


def ensure_length(wav_np: np.ndarray, target_length: int) -> np.ndarray:
    if len(wav_np) < target_length:
        wav_np = np.pad(wav_np, (0, target_length - len(wav_np)))
    elif len(wav_np) > target_length:
        wav_np = wav_np[:target_length]
    return wav_np


def short_error(exc: Exception, max_len: int = 180) -> str:
    msg = str(exc).strip().replace("\r", " ").replace("\n", " ")
    if len(msg) > max_len:
        msg = msg[: max_len - 3] + "..."
    return msg


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        return "cpu"
    return device_arg


def make_flat_zip(source_dir: Path, zip_path: Path) -> None:
    wav_files = sorted(source_dir.glob("*.wav"))
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
        for wav_file in wav_files:
            zf.write(wav_file, arcname=wav_file.name)
    print(f"ZIP created: {zip_path} ({len(wav_files)} files)")


def process_dataset(
    input_dir: Path,
    output_dir: Path,
    device: str,
    limit: Optional[int] = None,
    overwrite: bool = False,
) -> None:
    print("SUBMIT PIPELINE: DeepFilterNet2 -> Resemble Denoise")
    print(f"Device: {device}")

    try:
        from df.enhance import enhance as dfn_enhance
        from df.enhance import init_df, load_audio
    except Exception as exc:
        raise RuntimeError(
            "Failed to import DeepFilterNet. Install dependency: pip install DeepFilterNet"
        ) from exc

    try:
        from resemble_enhance.enhancer.inference import denoise as resemble_denoise
    except Exception as exc:
        raise RuntimeError(
            "Failed to import resemble-enhance. Install dependency: pip install resemble-enhance"
        ) from exc

    dfn_model, df_state, _ = init_df(default_model="DeepFilterNet2")
    df_sr = df_state.sr()

    audio_files = sorted([f for f in input_dir.iterdir() if f.suffix.lower() == ".wav"])
    if not audio_files:
        raise FileNotFoundError(f"No .wav files found in: {input_dir}")
    if limit is not None:
        audio_files = audio_files[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)

    if overwrite:
        remaining = audio_files
    else:
        existing = {f.name for f in output_dir.glob("*.wav")}
        remaining = [f for f in audio_files if f.name not in existing]

    print(f"Input files: {len(audio_files)}")
    print(f"To process: {len(remaining)}")
    warned_resemble_cpu_fallback = False
    resemble_device = device
    errors: List[Tuple[str, str]] = []
    processed = 0

    for audio_file in tqdm(remaining, desc="Processing"):
        filename = audio_file.name
        try:
            orig_wav, orig_sr = torchaudio.load(str(audio_file))
            if orig_wav.shape[0] > 1:
                orig_wav = orig_wav.mean(dim=0, keepdim=True)
            orig_length = orig_wav.shape[1]

            audio, _ = load_audio(str(audio_file), sr=df_sr)
            dfn_wav = dfn_enhance(dfn_model, df_state, audio)

            dfn_np = dfn_wav.cpu().numpy() if isinstance(dfn_wav, torch.Tensor) else dfn_wav
            if dfn_np.ndim > 1:
                dfn_np = dfn_np.squeeze()

            dfn_44k = torchaudio.functional.resample(
                torch.tensor(dfn_np).unsqueeze(0), df_sr, 44100
            ).squeeze()

            # Resemble may fail on some CUDA setups (missing NVRTC builtins).
            # In that case, we gracefully fall back to CPU for denoising.
            try:
                result = resemble_denoise(dfn_44k, sr=44100, device=resemble_device)
            except Exception as denoise_exc:
                if resemble_device == "cuda":
                    if not warned_resemble_cpu_fallback:
                        tqdm.write(
                            "WARNING: Resemble CUDA failed, switching denoise to CPU "
                            f"for remaining files. Reason: {short_error(denoise_exc)}"
                        )
                        warned_resemble_cpu_fallback = True
                    resemble_device = "cpu"
                    result = resemble_denoise(dfn_44k, sr=44100, device="cpu")
                else:
                    raise
            if isinstance(result, tuple):
                denoised, out_sr = result
            else:
                denoised = result
                out_sr = 44100

            if isinstance(denoised, torch.Tensor):
                denoised = denoised.cpu()

            final = torchaudio.functional.resample(
                denoised.unsqueeze(0) if denoised.dim() == 1 else denoised, out_sr, orig_sr
            ).squeeze().numpy()
            final = ensure_length(final, orig_length)

            max_val = np.max(np.abs(final))
            if max_val > 0.99:
                final = final * 0.99 / max_val

            torchaudio.save(
                str(output_dir / filename),
                torch.tensor(final).unsqueeze(0).float(),
                orig_sr,
            )
            processed += 1
        except Exception as exc:
            errors.append((filename, short_error(exc)))
            tqdm.write(f"Error {filename}: {short_error(exc)}")

    print(f"Processed successfully: {processed}")
    if errors:
        print(f"Failed files: {len(errors)}")
        err_log = output_dir / "_errors.txt"
        with err_log.open("w", encoding="utf-8") as f:
            for name, err in errors:
                f.write(f"{name}\t{err}\n")
        print(f"Error log: {err_log}")
    else:
        print("No processing errors.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Speech enhancement pipeline: DeepFilterNet2 -> Resemble Denoise"
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("submission_final_denoise"))
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only first N files (useful for smoke tests).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess files even if output file already exists.",
    )
    parser.add_argument(
        "--zip-output",
        type=Path,
        default=None,
        help="If set, create flat ZIP archive from output directory.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    args = parse_args()
    resolved_device = resolve_device(args.device)
    process_dataset(
        args.input_dir,
        args.output_dir,
        resolved_device,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    if args.zip_output is not None:
        make_flat_zip(args.output_dir, args.zip_output)
