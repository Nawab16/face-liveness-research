for s in 0 1 2; do python train_oulu.py --model clip32_lora --recipe idiap --protocols 1 --seed $s; done
