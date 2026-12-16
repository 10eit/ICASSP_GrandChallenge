# DOSE-I Challenge · ICASSP 2027

Reproduce our Cand_A final submission with the 12 trained PLE-TabM models and their fitted preprocessors. Tested on Linux with Python 3.12 and four CPU threads.

```bash
python -m pip install -r requirements.txt
python reproduce_final.py --test-final-dir /path/to/test_final --output submission.csv --verify
```

Use the official, unmodified `test_final` directory. The script extracts features, runs the ensemble, and checks the SHA-256 of the 400-row CSV against the submitted file's digest in [the manifest](checkpoints/manifest.json). No challenge data or reference predictions are included.

## Optional retraining

Training used the official training split and public [DOSE-I v2](https://doi.org/10.5281/zenodo.22145442) archives (`data.zip`, `pEEG.zip`, `static.zip`). We reconstructed pharmacokinetic features using the Eleveld equations from [PyTCI](https://github.com/JMathiszig-Lee/PyTCI). We used no external pretrained weights.

```bash
python train_from_scratch.py --challenge-train-dir /path/to/train \
  --dose-raw-dir /path/to/DOSE-I-v2 --expanded-data-dir expanded_dose_v1 \
  --output-dir retrained_checkpoints --device cpu --threads 4
```

Retraining uses the recorded five-fold epoch counts and can change individual predictions. Use the supplied checkpoints for exact verification.
