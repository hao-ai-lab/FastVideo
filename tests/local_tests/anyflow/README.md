# AnyFlow numerical parity

Run from the repository root on one CUDA GPU. Download the original
checkpoint and use Diffusers 0.41.0 as an independent reference:

```bash
hf download nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers \
    --revision 4c2ec05c7fa4dbafbca131ad32430905c7ff2974 \
    --local-dir official_weights/anyflow-wan21-1.3b
python -m pytest tests/local_tests/anyflow/test_pipeline_parity.py -vs
```

Both pipelines use identical initial noise, FP32 UMT5 and Torch SDPA.
The FP32 cases check every latent update at 1, 4 and 8 steps. The BF16
case runs FastVideo with FSDP inference enabled and compares the saved
81-frame videos at 480×832 with MS-SSIM.
