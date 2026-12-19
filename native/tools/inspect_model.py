from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText

root = Path.home() / ".cache/huggingface/hub/models--UniParser--MolParser-Mobile-V2/snapshots"
snapshot = next(root.iterdir())
model = AutoModelForImageTextToText.from_pretrained(
    str(snapshot), trust_remote_code=True, dtype=torch.float32, attn_implementation="eager"
).eval()
print("ENCODER", type(model.encoder), type(model.encoder.timm_model))
print("DECODER", type(model.decoder), type(model.decoder.model.decoder))
d = model.decoder.model.decoder
print("EMBED", d.embed_tokens, d.embed_positions, "SCALE", getattr(d, "embed_scale", None))
print("LAYER", d.layers[0])
print("LM HEAD", model.decoder.lm_head)
with torch.inference_mode():
    encoded = model.encoder(torch.zeros(1, 3, 384, 384)).last_hidden_state
    print("ENCODED", encoded.shape)
