FLASHINFER_DISABLE_VERSION_CHECK=1\nPYTHONPATH=$(pwd)/LPWP\ntorchrun --nproc_per_node=2 optgen/train_grpo.py --curriculum_from 0 --curriculum_to 6 --grpo_steps 250
