# Final weights

`best.pth` is supplied in the separate `LA_DF_V2_Final_Weights.zip`. It contains all 15 neural and 15 LightGBM branch artifacts as original byte strings. `BUNDLE_INFO.json` gives its SHA256; `WEIGHT_PROVENANCE.json` records source archive members, fold, seed, branch, original hashes and fixed training epochs. `CV_WEIGHT_MAP.csv` maps scientific parameters.

This container preserves the full CV ensemble. It is not a single-fold export, a parameter average, a new best-epoch selection or a full-data refit. Use the matching source package's loader. ProtT5 is downloaded from its official Rostlab repository with `download_prott5.py` and is not duplicated in our final weight ZIP.
