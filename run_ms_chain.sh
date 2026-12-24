for s in 0 1 2; do python cs_train.py $s ms > logs/ms_train_seed$s.log 2>&1; done
PYTHONIOENCODING=utf8 python cs_eval_trained.py ms > logs/ms_eval.log 2>&1
echo FINISHED >> logs/ms_eval.log
