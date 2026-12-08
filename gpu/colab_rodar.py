# Roda no Google Colab (GPU T4): baixa fotos de refs/ do repositorio, gera clipes e zipa em /content/clipes.zip
import os, subprocess, urllib.request
BASE = "https://raw.githubusercontent.com/MBST3/achadinhos-midia/main/"
FOTOS = {"compressor": ["afil_compressor_1.jpg", "afil_compressor_2.jpg", "afil_compressor_3.jpg", "afil_compressor_4.jpg"],
         "ovos": ["afil_ovos_1.jpg", "afil_ovos_4.jpg"]}
for prod, lst in FOTOS.items():
    os.makedirs(f"/content/entrada/{prod}", exist_ok=True)
    for f in lst:
        urllib.request.urlretrieve(BASE + "refs/" + f, f"/content/entrada/{prod}/{f}")
urllib.request.urlretrieve(BASE + "gpu/gerar_clipes.py", "/content/gerar_clipes.py")
subprocess.run(["pip", "install", "-q", "-U", "diffusers", "transformers", "accelerate", "sentencepiece", "imageio", "imageio-ffmpeg", "protobuf>=7"])
env = dict(os.environ, ENTRADA="/content/entrada", SAIDA="/content/clipes", POR_FOTO="1")
subprocess.run(["python", "/content/gerar_clipes.py"], env=env)
subprocess.run(["bash", "-c", "cd /content && zip -qr clipes.zip clipes && ls -la clipes clipes.zip"])
