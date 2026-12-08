# Gera clipes curtos (imagem -> video) com LTX-Video, para rodar no Kaggle ou no Google Colab (GPU T4).
# Entrada: pasta ENTRADA com subpastas <produto>/foto_*.jpg|png|webp e um prompts.txt opcional
#          (linha "produto|descricao do movimento").
# Saida:   pasta SAIDA/<produto>_<n>.mp4 (vertical 480x832, ~5 s)
import os, glob, sys, torch
from diffusers import LTXImageToVideoPipeline
from diffusers.utils import export_to_video, load_image

ENTRADA = os.environ.get("ENTRADA", "/kaggle/input/achadinhos-fotos")
SAIDA = os.environ.get("SAIDA", "/kaggle/working/clipes")
POR_FOTO = int(os.environ.get("POR_FOTO", "1"))
os.makedirs(SAIDA, exist_ok=True)

PROMPT_PADRAO = ("The exact product from the image, unchanged shape, color and logo, standing still on a "
                 "clean kitchen counter, slow smooth camera orbit around it, soft daylight, realistic "
                 "product video, sharp focus")
NEG = ("deformed product, changing shape, extra parts, text, watermark, hands passing through objects, "
       "blurry, low quality, morphing")

prompts = {}
p = os.path.join(ENTRADA, "prompts.txt")
if os.path.exists(p):
    for l in open(p, encoding="utf-8"):
        if "|" in l:
            k, v = l.split("|", 1)
            prompts[k.strip()] = v.strip()

pipe = LTXImageToVideoPipeline.from_pretrained("Lightricks/LTX-Video", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()

feitos = 0
for pasta in sorted(glob.glob(os.path.join(ENTRADA, "*"))):
    if not os.path.isdir(pasta):
        continue
    prod = os.path.basename(pasta)
    fotos = sorted(f for f in glob.glob(os.path.join(pasta, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    for i, f in enumerate(fotos[:4]):
        for r in range(POR_FOTO):
            out = os.path.join(SAIDA, f"{prod}_{i+1}_{r+1}.mp4")
            if os.path.exists(out):
                continue
            img = load_image(f).convert("RGB")
            frames = pipe(image=img, prompt=prompts.get(prod, PROMPT_PADRAO), negative_prompt=NEG,
                          width=480, height=832, num_frames=121, num_inference_steps=40,
                          generator=torch.Generator("cuda").manual_seed(r)).frames[0]
            export_to_video(frames, out, fps=24)
            feitos += 1
            print("ok", out, flush=True)
print("clipes gerados:", feitos)
