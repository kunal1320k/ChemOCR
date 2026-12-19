"""Export the installed MolParser checkpoint into two CPU inference graphs."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".deps"))
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText

SNAPSHOTS = Path.home() / ".cache/huggingface/hub/models--UniParser--MolParser-Mobile-V2/snapshots"


def split_heads(x):
    return x.reshape(1, -1, 4, 48).transpose(1, 2)


def attention(q, k, v, projection):
    weights = torch.softmax((q @ k.transpose(-1, -2)) * (48 ** -0.5), dim=-1)
    values = (weights @ v).transpose(1, 2).reshape(1, 1, 192)
    return projection(values)


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.layers = model.decoder.model.decoder.layers

    def forward(self, pixels):
        hidden = self.encoder(pixels).last_hidden_state
        cross = []
        for layer in self.layers:
            attn = layer.encoder_attn
            cross.append(torch.stack((split_heads(attn.k_proj(hidden)),
                                      split_heads(attn.v_proj(hidden))), dim=0))
        return torch.stack(cross, dim=0)


class DecoderStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.decoder.model.decoder
        self.lm_head = model.decoder.lm_head

    def forward(self, token, position, past, cross):
        d = self.decoder
        x = d.embed_tokens(token) + F.embedding(position + 2, d.embed_positions.weight)
        x = d.layernorm_embedding(x)
        present = []
        for i, layer in enumerate(d.layers):
            a = layer.self_attn
            q = split_heads(a.q_proj(x))
            k = torch.cat((past[i, 0], split_heads(a.k_proj(x))), dim=2)
            v = torch.cat((past[i, 1], split_heads(a.v_proj(x))), dim=2)
            present.append(torch.stack((k, v), dim=0))
            x = layer.self_attn_layer_norm(x + attention(q, k, v, a.out_proj))
            a = layer.encoder_attn
            q = split_heads(a.q_proj(x))
            x = layer.encoder_attn_layer_norm(
                x + attention(q, cross[i, 0], cross[i, 1], a.out_proj))
            x = layer.final_layer_norm(x + layer.fc2(layer.activation_fn(layer.fc1(x))))
        return self.lm_head(x), torch.stack(present, dim=0)


def main():
    snapshot = Path(sys.argv[1]) if len(sys.argv) > 1 else next(SNAPSHOTS.iterdir())
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model = AutoModelForImageTextToText.from_pretrained(
        str(snapshot), trust_remote_code=True, dtype=torch.float32,
        attn_implementation="eager").eval()
    encoder, decoder = Encoder(model).eval(), DecoderStep(model).eval()
    pixels = torch.zeros(1, 3, 384, 384)
    token = torch.tensor([[2]], dtype=torch.long)
    position = torch.tensor([[0]], dtype=torch.long)
    past = torch.zeros(6, 2, 1, 4, 0, 48)
    with torch.inference_mode():
        cross = encoder(pixels)
        print("Cross attention shape", tuple(cross.shape), flush=True)
        logits, _ = decoder(token, position, past, cross)
        reference = model.decoder(input_ids=token,
            encoder_hidden_states=model.encoder(pixels).last_hidden_state,
            use_cache=False, return_dict=True).logits
        error = (logits - reference).abs().max().item()
        print("First-step reference max error", error, flush=True)
        if error > 0.002:
            raise RuntimeError("Decoder does not match reference")
        torch.onnx.export(encoder, (pixels,), str(out / "encoder.onnx"),
            input_names=["pixels"], output_names=["cross"],
            opset_version=17, dynamo=False)
        torch.onnx.export(decoder, (token, position, past, cross), str(out / "decoder.onnx"),
            input_names=["token", "position", "past", "cross"],
            output_names=["logits", "present"],
            dynamic_axes={"past": {4: "past_length"}, "present": {4: "present_length"}},
            opset_version=17, dynamo=False)
    config = json.loads((snapshot / "tokenizer_config.json").read_text(encoding="utf-8"))
    vocab = list(dict.fromkeys(list(config["special_tokens"].values()) +
                              config["vocab_list"] + config.get("additional_special_tokens", [])))
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print("Exported", out, flush=True)


if __name__ == "__main__":
    main()
