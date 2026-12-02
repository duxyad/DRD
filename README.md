# DR.D (Data Repairing with Diffusion)
A self-supervised, diffusion-based framework for repairing dirty tabular data.

- The framework can be run with `CUDA_VISIBLE_DEVICES=0 python -m run.star_pipeline_char --config=configs/{dataset}_config.yaml`, for example:
  ```bash
  CUDA_VISIBLE_DEVICES=0 python -m run.star_pipeline_char --config=configs/hospital_config.yaml
  CUDA_VISIBLE_DEVICES=0 python -m run.star_pipeline_char --config=configs/soccer_config.yaml
  ```
- The results are written to the `out` directory, including the repaired data, the metrics, and the trained model.