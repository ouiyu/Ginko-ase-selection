# Final model download and restoration

New-sequence inference requires only our final trained model and the official frozen encoder.

## Our trained model

Extract the supplied `LA_DF_V2_Final_Weights.zip` to the same parent directory as the source ZIP. Both use `LA-DF-V2/` as their root. This installs `checkpoints/best.pth`, its checksum and the 30-entry provenance record. The bundle holds the exact original bytes of 15 NP neural checkpoints and 15 LightGBM models; there is no averaging of parameters or additional training. The historical recipe uses a fixed 25th epoch, so the filename is not a claim of new best-epoch selection or full-data refitting.

Our model's public hosting is still pending the author's upload. Publish this small ZIP as a release asset or on Zenodo, Hugging Face or Figshare and then add the real download URL. The actual bytes are already supplied in this delivery; no 12 GB internal archive is necessary.

## Official ProtT5

Source: [Rostlab/prot_t5_xl_half_uniref50-enc](https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc).
Pinned revision: `94a6abc029ae13029317b140b7424e012bf8dfbf`.
The official encoder binary hash is `7f51ba885541c7dc569d46b796af57cc7a2ba7945107dced4f19d1b5ec091157`, matching the historical encoder exactly. The four tokenizer/config files have also been separately fetched and hash-verified.

```bash
python download_prott5.py
python predict.py --input examples/example_input.csv --output runs/predictions.csv
```

The downloader uses Python's standard library and verifies all five files. Existing differing files are rejected. It does not upgrade Transformers or require an additional downloader. Fixed URLs and hashes are recorded in `configs/prott5_source.json` and `checkpoints/ARTIFACTS.json`.

```bash
python download_prott5.py --verify-only
```

Prediction of unseen sequences does not require the training feature cache. Sequences missing from an optional cache are encoded automatically. The loader checks the bundle hash, all 30 member hashes and agreement with `configs/final_model.json`.

## Optional old archive route

`python restore_artifacts.py --archive-dir ../archive_packages` still restores the original branch layout from the earlier complete research archive. It is an optional compatibility route, not a prerequisite for the final bundle plus official encoder. Full historical experimental caches remain separate from this final inference distribution.
