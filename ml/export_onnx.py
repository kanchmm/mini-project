"""Export and INT8-quantize fine-tuned DistilBERT for lightweight cloud deployment."""

from pathlib import Path

import numpy as np
import torch
from onnxruntime import InferenceSession
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import Config


def export_and_quantize_distilbert(
    src_dir: Path = Config.MODELS_DIR / "distilbert_finetuned",
    out_dir: Path = Config.MODELS_DIR / "distilbert_onnx",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model_fp32.onnx"
    int8_path = out_dir / "model_int8.onnx"

    print(f"Loading fine-tuned PyTorch DistilBERT from {src_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(src_dir)).cpu().eval()
    tokenizer.save_pretrained(str(out_dir))

    dummy = tokenizer(
        ["Great product quality and fast delivery!"],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )

    print("Exporting ONNX FP32 graph...", flush=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    print("Quantizing to INT8...", flush=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    # Remove intermediate FP32 weights + external data if created
    for tmp in out_dir.glob("model_fp32*"):
        tmp.unlink(missing_ok=True)

    size_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"Exported quantized INT8 model: {int8_path} ({size_mb:.2f} MB)", flush=True)

    # Quick parity check against PyTorch
    samples = [
        "Amazing sound quality and battery easily lasts two days!",
        "Terrible battery drain, broken plastic, and rude support.",
    ]
    tok = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    tok.enable_truncation(max_length=128)
    encoded = tok.encode_batch(samples)
    input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
    attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

    sess = InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    onnx_logits = sess.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]
    exp_logits = np.exp(onnx_logits - onnx_logits.max(axis=-1, keepdims=True))
    onnx_probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)

    pt_enc = tokenizer(samples, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        pt_probs = torch.softmax(model(**pt_enc).logits, dim=-1).numpy()

    for idx, text in enumerate(samples):
        print(
            f"  Sample {idx + 1}: PT={pt_probs[idx].round(4).tolist()} | "
            f"ONNX_INT8={onnx_probs[idx].round(4).tolist()}",
            flush=True,
        )

    return int8_path


if __name__ == "__main__":
    export_and_quantize_distilbert()
