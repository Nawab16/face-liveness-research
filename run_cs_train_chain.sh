until grep -q "^DONE" logs/dl_cstrain.log; do sleep 30; done
python cs_train.py prep > logs/cs_train_prep.log 2>&1
until grep -q FINISHED logs/cs_analyze.log 2>/dev/null; do sleep 30; done
for s in 0 1 2; do python cs_train.py $s > logs/cs_train_seed$s.log 2>&1; done
PYTHONIOENCODING=utf8 python cs_eval_trained.py > logs/cs_eval_trained.log 2>&1
echo FINISHED >> logs/cs_eval_trained.log
