source /Users/seliverstow/Desktop/cv5/.venv-kohya/bin/activate                               
cd /Users/seliverstow/Desktop/cv5/third_party/sd-scripts

OUT="/Users/seliverstow/Desktop/cv5/models/lora/checkpoints/run-$(date +%Y-%m-%d)"
mkdir -p "$OUT"


accelerate launch \
  --config_file /Users/seliverstow/.cache/huggingface/accelerate/default_config.yaml \
  --mixed_precision no \
  --num_cpu_threads_per_process 4 \
  train_network.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --train_data_dir="/Users/seliverstow/Desktop/cv5/data/reference" \
  --caption_extension=".txt" \
  --dataset_repeats=3 \
  --resolution=512 \
  --enable_bucket \
  --min_bucket_reso=256 \
  --max_bucket_reso=1024 \
  --train_batch_size=1 \
  --learning_rate=1e-4 \
  --max_train_steps=800 \
  --save_every_n_steps=150 \
  --network_module=networks.lora \
  --network_dim=32 \
  --network_alpha=32 \
  --mixed_precision=no \
  --optimizer_type=AdamW \
  --output_dir="$OUT" \
  --logging_dir="./logs"